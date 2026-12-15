#!/usr/bin/env python3
"""Official JHumanEval (164 Japanese Python tasks, swallow-evaluation-instruct exact protocol)
evaluator for our mobile-optimized llm-jp-4.1-8b-thinking stack:
  - Target: artifacts/llm-jp-4.1-8b-thinking-v48k-e3-mlx-4bit-g128 (48K-e3, 4bit-g128)
  - KV Cache: 8-bit QuantizedKVCache (group_size=64)
  - Speculative: Bundled 4-bit EAGLE-3 (K=6, aux_after=[2, 16, 29])

Compares directly against LLM-jp's official published JHumanEval @1 score:
  - llm-jp-4-8b-thinking:   0.86 (86%)
  - llm-jp-4.1-8b-thinking: 0.89 (89%)  [swallow-evaluation-instruct, reasoning=high]
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import mlx.core as mx
from mlx_lm import load
from tokenizers import Tokenizer

import eval_suite as es
from eval_eagle3_combined import generate_eagle3_kv, load_bundled_eagle3

SWALLOW_JHUMANEVAL_QUERY_TEMPLATE = """\
以下に与えられる未完成のコードスニペットを、ドックストリングに書かれている仕様や例を満たすように続きを実装し、完全な実装を ``` と ``` で囲んで出力してください。
ただし、与えられている関数名や変数名はそのまま使ってください。

```
{code_snipet}
```

"""

JHUMANEVAL_PROMPT_FIXES = {
    "JHumanEval/64": (
        '\nFIX = """\nAdd more test cases.\n"""def vowels_count(s):',
        "def vowels_count(s):",
    ),
}


def fix_jhumaneval_prompt(task_id: str, prompt: str) -> str:
    if task_id in JHUMANEVAL_PROMPT_FIXES:
        wrong, fixed = JHUMANEVAL_PROMPT_FIXES[task_id]
        if wrong in prompt:
            return prompt.replace(wrong, fixed)
    return prompt


def extract_last_code_block(model_output: str, fn_name: str) -> str:
    """Matches swallow-evaluation-instruct's extract_last_code_block."""
    blocks = re.findall(r"```(?:[a-zA-Z0-9_+-]*)\s*\n(.*?)```", model_output, re.DOTALL)
    for code in reversed(blocks):
        if f"def {fn_name}" in code:
            return code
    if blocks:
        return blocks[-1]
    return ""


def run_unit_test(code: str, test_code: str, entry_point: str, timeout: float = 6.0) -> tuple[bool, str]:
    if not code.strip():
        return False, "empty_code_block"
    full_script = f"{code}\n\n{test_code}\n\ncheck({entry_point})\n"
    try:
        proc = subprocess.run(
            [sys.executable, "-c", full_script],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if proc.returncode == 0:
            return True, "passed"
        err = (proc.stderr or proc.stdout).strip().splitlines()
        return False, err[-1][:160] if err else f"returncode={proc.returncode}"
    except subprocess.TimeoutExpired:
        return False, f"timeout>{timeout}s"
    except Exception as e:
        return False, repr(e)[:160]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--dataset",
        type=Path,
        default=Path("/Users/akihiro/.gemini/antigravity/brain/6efbc806-65e2-44a2-9ae1-1238dc5b96fc/scratch/jhumaneval_test.json"),
    )
    ap.add_argument(
        "--model",
        type=Path,
        default=Path("artifacts/llm-jp-4.1-8b-thinking-v48k-e3-mlx-4bit-g128"),
    )
    ap.add_argument("--effort", type=str, default="high", choices=["off", "low", "medium", "high"])
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--kv-bits", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="0 = all 164 tasks")
    ap.add_argument("--out", type=Path, default=Path("experiments/jhumaneval_results.json"))
    args = ap.parse_args()

    rows = json.loads(args.dataset.read_text(encoding="utf-8"))
    if args.limit > 0:
        rows = rows[: args.limit]

    mx.reset_peak_memory()
    t_load0 = time.perf_counter()
    target_model, hf_tok = load(str(args.model), tokenizer_config={"trust_remote_code": True})
    draft_model, d2t, e3_cfg = load_bundled_eagle3(args.model)
    tok = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    load_s = time.perf_counter() - t_load0

    aux_layers = tuple(e3_cfg["aux_after_layers"])
    return_id = tok.token_to_id("<|return|>")
    eos_tok_id = tok.token_to_id("</s>")
    eos_ids = {i for i in (return_id, eos_tok_id) if i is not None}

    # Warmup
    warm_ids = tok.encode(es.format_harmony("def f(x): return x", "off"), add_special_tokens=False).ids
    _ = generate_eagle3_kv(target_model, draft_model, d2t, warm_ids, 16, args.k, aux_layers, args.kv_bits, eos_ids)
    mx.reset_peak_memory()

    print(
        f"=== JHumanEval ({len(rows)} tasks) | model={args.model.name} | effort={args.effort} | "
        f"KV={args.kv_bits}bit | EAGLE-3 K={args.k} | max_tokens={args.max_tokens} ===",
        flush=True,
    )

    t_all0 = time.perf_counter()
    passed = 0
    clean_stops = 0
    total_gen_tokens = 0
    total_think_tokens = 0
    total_decode_s = 0.0
    results = []

    for idx, row in enumerate(rows, 1):
        task_id = row["task_id"]
        fn_name = row["entry_point"]
        snippet = fix_jhumaneval_prompt(task_id, row["prompt"])
        query = SWALLOW_JHUMANEVAL_QUERY_TEMPLATE.format(code_snipet=snippet)
        prompt = es.format_harmony(query, args.effort)
        prompt_ids = tok.encode(prompt, add_special_tokens=False).ids

        res = generate_eagle3_kv(
            target_model,
            draft_model,
            d2t,
            prompt_ids,
            max_tokens=args.max_tokens,
            num_draft_tokens=args.k,
            aux_after_layers=aux_layers,
            kv_bits=args.kv_bits,
            eos_ids=eos_ids,
        )
        raw_text = hf_tok.decode(res["tokens"], skip_special_tokens=False)
        thinking, answer = es.split_harmony(raw_text, args.effort)
        code = extract_last_code_block(answer, fn_name)
        ok, reason = run_unit_test(code, row["test"], fn_name, timeout=6.0)
        clean = bool(res["tokens"] and res["tokens"][-1] in eos_ids)
        think_toks = len(tok.encode(thinking, add_special_tokens=False).ids) if thinking else 0

        if ok:
            passed += 1
        if clean:
            clean_stops += 1
        gen_n = len(res["tokens"])
        total_gen_tokens += max(0, gen_n - 1)
        total_think_tokens += think_toks
        if res["decode_tps"] > 0:
            total_decode_s += max(0, gen_n - 1) / res["decode_tps"]

        results.append({
            "task_id": task_id,
            "entry_point": fn_name,
            "passed": ok,
            "reason": reason,
            "clean_stop": clean,
            "gen_tokens": gen_n,
            "think_tokens": think_toks,
            "ttft_ms": round(res["ttft_ms"], 1),
            "decode_tps": round(res["decode_tps"], 1),
            "accept_rate": round(res["accept_rate"], 1),
            "avg_step": round(res["avg_step"], 2),
            "wall_s": round(res["wall_s"], 2),
            "code_preview": "" if ok else code[:400],
        })

        if idx % 10 == 0:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps({"completed": idx, "passed": passed, "tasks": results}, ensure_ascii=False, indent=2), encoding="utf-8")

        elapsed = time.perf_counter() - t_all0
        eta = elapsed / idx * (len(rows) - idx)
        mark = "PASS" if ok else "FAIL"
        print(
            f"[{idx:3d}/{len(rows)}] {mark} {task_id:14s} ({fn_name[:18]:18s}) | "
            f"pass@1={100.0*passed/idx:5.1f}% ({passed}/{idx}) | "
            f"gen={gen_n:4d} think={think_toks:4d} | {res['decode_tps']:5.1f} t/s ({res['avg_step']:.2f}/st) | "
            f"wall={res['wall_s']:5.1f}s | ETA={eta/60:.1f}m | {reason}",
            flush=True,
        )

    total_wall = time.perf_counter() - t_all0
    peak_gb = mx.get_peak_memory() / (1024**3)
    avg_decode_tps = total_gen_tokens / max(1e-4, total_decode_s)
    pass_at_1 = passed / len(rows)

    summary = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "benchmark": "JHumanEval (swallow-evaluation-instruct protocol)",
        "dataset": "kogi-jwu/jhumaneval (test)",
        "model": str(args.model),
        "reasoning_effort": args.effort,
        "kv_bits": args.kv_bits,
        "eagle3_k": args.k,
        "max_tokens": args.max_tokens,
        "total_tasks": len(rows),
        "passed": passed,
        "pass_at_1": round(pass_at_1, 4),
        "pass_at_1_pct": round(100.0 * pass_at_1, 2),
        "official_llmjp_4_1_8b_thinking": 0.89,
        "official_llmjp_4_8b_thinking": 0.86,
        "clean_stop_pct": round(100.0 * clean_stops / len(rows), 2),
        "avg_gen_tokens": round(sum(r["gen_tokens"] for r in results) / len(rows), 1),
        "avg_think_tokens": round(total_think_tokens / len(rows), 1),
        "avg_decode_tps": round(avg_decode_tps, 1),
        "avg_tokens_per_step": round(sum(r["avg_step"] for r in results) / len(rows), 2),
        "avg_wall_s": round(total_wall / len(rows), 2),
        "total_wall_s": round(total_wall, 1),
        "load_time_s": round(load_s, 2),
        "peak_ram_gb": round(peak_gb, 3),
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"summary": summary, "tasks": results}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== JHUMANEVAL FINAL SUMMARY ===", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Official JHumanEval (164 Japanese Python tasks, swallow-evaluation-instruct exact protocol)
evaluator for our mobile-optimized llm-jp-4.1-8b-thinking stack:
  - Target: artifacts/llm-jp-4.1-8b-thinking-v48k-e3-mlx-4bit-g128 (48K-e3, 4bit-g128)
  - KV Cache: 8-bit QuantizedKVCache (group_size=64)
  - Speculative: Bundled 4-bit EAGLE-3 (K=6, aux_after=[2, 16, 29])

Supports both:
  - Greedy (temp=0.0): exact argmax verification
  - Stochastic (temp>0, top_p): exact lossless Leviathan et al. speculative rejection sampling
    matching swallow-evaluation-instruct official settings (reasoning=high, T=0.6, top_p=0.9, max_new_tokens=8092).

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
import numpy as np
from mlx_lm import load
from mlx_lm.models.cache import KVCache
from tokenizers import Tokenizer

import eval_suite as es
from eval_eagle3_combined import generate_eagle3_kv, load_bundled_eagle3, make_kv_caches
from exp1_eagle3_mlx import Eagle3DraftModel, forward_target_with_aux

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


def top_p_probs_1d(logits_1d: mx.array, temperature: float, top_p: float) -> np.ndarray:
    """Exact nucleus (top-p) probability distribution in float32 NumPy."""
    probs = mx.softmax(logits_1d.astype(mx.float32) / temperature, axis=-1)
    mx.eval(probs)
    p = np.asarray(probs, dtype=np.float32)
    if 0.0 < top_p < 1.0:
        # Fast exact nucleus: find top-k candidates that cover top_p (typically <256 tokens at T=0.6)
        # Fallback to full sort only if top-256 doesn't reach top_p
        k_fast = min(256, p.shape[0])
        top_idx = np.argpartition(p, -k_fast)[-k_fast:]
        top_vals = p[top_idx]
        order = np.argsort(-top_vals)
        top_idx = top_idx[order]
        top_vals = top_vals[order]
        csum = np.cumsum(top_vals)
        if csum[-1] >= top_p:
            cutoff = int(np.searchsorted(csum, top_p)) + 1
            keep_idx = top_idx[:cutoff]
            out = np.zeros_like(p)
            kept = p[keep_idx]
            out[keep_idx] = kept / max(float(kept.sum()), 1e-12)
            return out
        # Full sort fallback (rare)
        order = np.argsort(-p)
        csum = np.cumsum(p[order])
        cutoff = int(np.searchsorted(csum, top_p)) + 1
        keep_idx = order[:cutoff]
        out = np.zeros_like(p)
        kept = p[keep_idx]
        out[keep_idx] = kept / max(float(kept.sum()), 1e-12)
        return out
    return p / max(float(p.sum()), 1e-12)


def sample_from_probs(p: np.ndarray, rng: np.random.Generator) -> int:
    total = float(p.sum())
    if total <= 0.0:
        return int(np.argmax(p))
    # CDF draw avoids numerical issues with rng.choice sum!=1.0
    u = float(rng.random()) * total
    idx = int(np.searchsorted(np.cumsum(p), u))
    return min(idx, p.shape[0] - 1)


def generate_eagle3_kv_stochastic(
    target_model,
    draft_model: Eagle3DraftModel,
    draft_to_target: list[int],
    d2t_np: np.ndarray,
    prompt_ids: list[int],
    max_tokens: int,
    num_draft_tokens: int,
    aux_after_layers: tuple[int, int, int],
    kv_bits: int | None,
    eos_ids: set[int],
    temperature: float,
    top_p: float,
    rng: np.random.Generator,
) -> dict:
    """Lossless stochastic EAGLE-3 speculative decoding (Leviathan et al. 2023)."""
    if temperature <= 1e-4:
        return generate_eagle3_kv(
            target_model,
            draft_model,
            draft_to_target,
            prompt_ids,
            max_tokens=max_tokens,
            num_draft_tokens=num_draft_tokens,
            aux_after_layers=aux_after_layers,
            kv_bits=kv_bits,
            eos_ids=eos_ids,
        )

    t_start = time.perf_counter()
    num_layers = len(target_model.model.layers)
    target_cache = make_kv_caches(num_layers, kv_bits)
    draft_cache = KVCache()

    p_arr = mx.array([prompt_ids], dtype=mx.int32)
    logits, aux_concat = forward_target_with_aux(target_model, p_arr, target_cache, aux_after_layers)
    mx.eval(logits, aux_concat)
    p0 = top_p_probs_1d(logits[0, -1, :], temperature, top_p)
    first_tok = sample_from_probs(p0, rng)
    t_first = time.perf_counter()

    generated = [first_tok]
    if first_tok in eos_ids:
        return {
            "tokens": generated,
            "ttft_ms": (t_first - t_start) * 1000.0,
            "wall_s": t_first - t_start,
            "decode_tps": 0.0,
            "accept_rate": 0.0,
            "avg_step": 1.0,
        }

    # Draft prefill
    draft_in_ids = mx.array([prompt_ids[1:] + [first_tok]], dtype=mx.int32)
    draft_embeds = target_model.model.embed_tokens(draft_in_ids)
    proj_aux = draft_model.project_aux(aux_concat)
    draft_h, draft_logits = draft_model.step(draft_embeds, proj_aux, draft_cache)
    last_draft_h = draft_h[:, -1:, :]
    mx.eval(last_draft_h, draft_logits)
    next_q = top_p_probs_1d(draft_logits[0, -1, :], temperature, top_p)
    next_draft_local = sample_from_probs(next_q, rng)

    total_drafted = 0
    total_accepted = 0
    verify_steps = 0
    t_decode_start = time.perf_counter()

    while len(generated) < max_tokens:
        k = min(num_draft_tokens, max_tokens - len(generated))
        proposed_locals = [next_draft_local]
        proposed_targets = [draft_to_target[next_draft_local]]
        proposed_qs = [next_q]
        cur_h = last_draft_h

        draft_base_offset = draft_cache.offset
        for _ in range(1, k):
            tok_arr = mx.array([[proposed_targets[-1]]], dtype=mx.int32)
            emb = target_model.model.embed_tokens(tok_arr)
            cur_h, d_logits = draft_model.step(emb, cur_h, draft_cache)
            q_vec = top_p_probs_1d(d_logits[0, -1, :], temperature, top_p)
            d_local = sample_from_probs(q_vec, rng)
            proposed_locals.append(d_local)
            proposed_targets.append(draft_to_target[d_local])
            proposed_qs.append(q_vec)

        # Target verifies [last_acc, d1..dk] in ONE pass
        last_acc = generated[-1]
        verify_ids = mx.array([[last_acc] + proposed_targets], dtype=mx.int32)
        v_logits, v_aux = forward_target_with_aux(target_model, verify_ids, target_cache, aux_after_layers)
        mx.eval(v_logits, v_aux)

        # Lossless rejection sampling
        n_acc = 0
        p_rows: list[np.ndarray] = []
        for i in range(k):
            p_i = top_p_probs_1d(v_logits[0, i, :], temperature, top_p)
            p_rows.append(p_i)
            p_val = float(p_i[proposed_targets[i]])
            q_val = float(proposed_qs[i][proposed_locals[i]])
            ratio = min(1.0, p_val / q_val) if q_val > 1e-12 else 1.0
            if float(rng.random()) < ratio:
                n_acc += 1
            else:
                break

        if n_acc == k:
            p_bonus = top_p_probs_1d(v_logits[0, k, :], temperature, top_p)
            bonus_tok = sample_from_probs(p_bonus, rng)
        else:
            p_rej = p_rows[n_acc]
            q_rej = proposed_qs[n_acc]
            residual = p_rej.copy()
            # Map 48K draft probs into 49K target vocab and compute max(0, p - q)
            residual[d2t_np] = np.maximum(0.0, residual[d2t_np] - q_rej)
            res_sum = float(residual.sum())
            if res_sum > 1e-7:
                bonus_tok = sample_from_probs(residual / res_sum, rng)
            else:
                bonus_tok = sample_from_probs(p_rej, rng)

        accepted_chunk = proposed_targets[:n_acc] + [bonus_tok]
        total_drafted += k
        total_accepted += n_acc
        verify_steps += 1

        reject_count = k - n_acc
        if reject_count > 0:
            for c in target_cache:
                c.trim(reject_count)

        stopped = False
        for tok in accepted_chunk:
            generated.append(tok)
            if tok in eos_ids or len(generated) >= max_tokens:
                stopped = True
                break
        if stopped:
            break

        trim_draft = draft_cache.offset - draft_base_offset
        if trim_draft > 0:
            draft_cache.trim(trim_draft)

        sync_ids = mx.array([accepted_chunk], dtype=mx.int32)
        sync_embeds = target_model.model.embed_tokens(sync_ids)
        sync_aux = draft_model.project_aux(v_aux[:, : n_acc + 1, :])
        draft_h, draft_logits = draft_model.step(sync_embeds, sync_aux, draft_cache)
        last_draft_h = draft_h[:, -1:, :]
        mx.eval(last_draft_h, draft_logits)
        next_q = top_p_probs_1d(draft_logits[0, -1, :], temperature, top_p)
        next_draft_local = sample_from_probs(next_q, rng)

    t_end = time.perf_counter()
    dec_s = max(1e-4, t_end - t_decode_start)
    return {
        "tokens": generated,
        "ttft_ms": (t_first - t_start) * 1000.0,
        "wall_s": t_end - t_start,
        "decode_tps": (len(generated) - 1) / dec_s,
        "accept_rate": 100.0 * total_accepted / max(1, total_drafted),
        "avg_step": (total_accepted + verify_steps) / max(1, verify_steps),
    }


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
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-tokens", type=int, default=8092)
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--kv-bits", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="0 = all 164 tasks")
    ap.add_argument("--out", type=Path, default=Path("experiments/jhumaneval_official_high_results.json"))
    ap.add_argument("--checkpoint", type=Path, default=Path("experiments/jhumaneval_official_high.jsonl"))
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    rows = json.loads(args.dataset.read_text(encoding="utf-8"))
    if args.limit > 0:
        rows = rows[: args.limit]

    # Resume support
    done_by_id: dict[str, dict] = {}
    if args.resume and args.checkpoint.exists():
        for line in args.checkpoint.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                done_by_id[rec["task_id"]] = rec
        print(f"Resuming from checkpoint: {len(done_by_id)} / {len(rows)} tasks already completed.", flush=True)
    elif not args.resume and args.checkpoint.exists():
        args.checkpoint.unlink()

    mx.reset_peak_memory()
    t_load0 = time.perf_counter()
    target_model, hf_tok = load(str(args.model), tokenizer_config={"trust_remote_code": True})
    draft_model, d2t, e3_cfg = load_bundled_eagle3(args.model)
    d2t_np = np.asarray(d2t, dtype=np.int32)
    tok = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    load_s = time.perf_counter() - t_load0

    aux_layers = tuple(e3_cfg["aux_after_layers"])
    return_id = tok.token_to_id("<|return|>")
    eos_tok_id = tok.token_to_id("</s>")
    eos_ids = {i for i in (return_id, eos_tok_id) if i is not None}

    rng = np.random.default_rng(args.seed)

    # Warmup
    warm_ids = tok.encode(es.format_harmony("def f(x): return x", "off"), add_special_tokens=False).ids
    _ = generate_eagle3_kv_stochastic(
        target_model, draft_model, d2t, d2t_np, warm_ids, 16, args.k, aux_layers,
        args.kv_bits, eos_ids, args.temperature, args.top_p, rng,
    )
    mx.reset_peak_memory()

    print(
        f"=== JHumanEval ({len(rows)} tasks) | model={args.model.name} | effort={args.effort} | "
        f"T={args.temperature} top_p={args.top_p} | KV={args.kv_bits}bit | EAGLE-3 K={args.k} | "
        f"max_tokens={args.max_tokens} ===",
        flush=True,
    )

    t_all0 = time.perf_counter()
    results: list[dict] = []
    passed = 0
    clean_stops = 0
    total_gen_tokens = 0
    total_think_tokens = 0
    total_decode_s = 0.0
    newly_run = 0

    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)

    for idx, row in enumerate(rows, 1):
        task_id = row["task_id"]
        fn_name = row["entry_point"]

        if task_id in done_by_id:
            rec = done_by_id[task_id]
        else:
            snippet = fix_jhumaneval_prompt(task_id, row["prompt"])
            query = SWALLOW_JHUMANEVAL_QUERY_TEMPLATE.format(code_snipet=snippet)
            prompt = es.format_harmony(query, args.effort)
            prompt_ids = tok.encode(prompt, add_special_tokens=False).ids

            task_rng = np.random.default_rng(args.seed + idx * 1009)
            res = generate_eagle3_kv_stochastic(
                target_model,
                draft_model,
                d2t,
                d2t_np,
                prompt_ids,
                max_tokens=args.max_tokens,
                num_draft_tokens=args.k,
                aux_after_layers=aux_layers,
                kv_bits=args.kv_bits,
                eos_ids=eos_ids,
                temperature=args.temperature,
                top_p=args.top_p,
                rng=task_rng,
            )
            raw_text = hf_tok.decode(res["tokens"], skip_special_tokens=False)
            thinking, answer = es.split_harmony(raw_text, args.effort)
            code = extract_last_code_block(answer, fn_name)
            ok, reason = run_unit_test(code, row["test"], fn_name, timeout=6.0)
            clean = bool(res["tokens"] and res["tokens"][-1] in eos_ids)
            think_toks = len(tok.encode(thinking, add_special_tokens=False).ids) if thinking else 0
            gen_n = len(res["tokens"])

            rec = {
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
            }
            with args.checkpoint.open("a", encoding="utf-8") as cf:
                cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            newly_run += 1

        results.append(rec)
        if rec["passed"]:
            passed += 1
        if rec["clean_stop"]:
            clean_stops += 1
        gen_n = rec["gen_tokens"]
        total_gen_tokens += max(0, gen_n - 1)
        total_think_tokens += rec["think_tokens"]
        if rec["decode_tps"] > 0:
            total_decode_s += max(0, gen_n - 1) / rec["decode_tps"]

        elapsed = time.perf_counter() - t_all0
        rem = len(rows) - idx
        eta = (elapsed / max(1, newly_run) * rem) if newly_run > 0 else 0.0
        mark = "PASS" if rec["passed"] else "FAIL"
        print(
            f"[{idx:3d}/{len(rows)}] {mark} {task_id:14s} ({fn_name[:18]:18s}) | "
            f"pass@1={100.0*passed/idx:5.1f}% ({passed}/{idx}) | "
            f"gen={gen_n:4d} think={rec['think_tokens']:4d} | {rec['decode_tps']:5.1f} t/s ({rec['avg_step']:.2f}/st) | "
            f"wall={rec['wall_s']:5.1f}s | ETA={eta/60:.1f}m | {rec['reason']}",
            flush=True,
        )

    total_wall = sum(r["wall_s"] for r in results)
    peak_gb = mx.get_peak_memory() / (1024**3)
    avg_decode_tps = total_gen_tokens / max(1e-4, total_decode_s)
    pass_at_1 = passed / len(rows)

    summary = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "benchmark": "JHumanEval (swallow-evaluation-instruct official protocol)",
        "dataset": "kogi-jwu/jhumaneval (test)",
        "model": str(args.model),
        "reasoning_effort": args.effort,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "seed": args.seed,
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

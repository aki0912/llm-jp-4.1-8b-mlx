#!/usr/bin/env python3
"""Standardized evaluation & performance benchmark suite for llm-jp-4.1-8b-thinking mobile experiments.

Measures:
  1. Task Accuracy (12 deterministic tasks across Math/STEM, Logic, JP Instruction/JSON, and live-executed Python Code)
  2. Bits-Per-Byte (BPB) across JP / STEM / Code corpus — mathematically fair across different vocab sizes (196K/64K/48K)
  3. Throughput & Memory: Load time, TTFT, Prompt tok/s, Decode tok/s, Wall time, Peak RAM (GB), Model size (GB)
  4. Optional Long-Context KV-cache benchmark (512 / 1024 tokens) and KV quantization (kv_bits = 8 or 4)
  5. Clean Stop Rate (<|return|> / <|end|> without repetition loops)

Appends structured summary rows to `experiments/results.jsonl` and saves full outputs to `experiments/details/<exp_id>.json`.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import mlx.core as mx
from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
EXP_DIR = ROOT / "experiments"
RESULTS_JSONL = EXP_DIR / "results.jsonl"
DETAILS_DIR = EXP_DIR / "details"

BPB_TEXTS = [
    (
        "国立情報学研究所が公開しているLLM-jpは、日本語に強いオープンソースの大規模言語モデルです。"
        "スマートフォン上でローカル推論を行う際には、語彙行列のサイズ削減、混合ビット量子化、"
        "KVキャッシュの省メモリ化、および思考トークンの最適化が重要になります。"
        "特にユニファイドメモリの帯域幅がデコード速度の上限を決めるため、モデル実効サイズを小さく保ちつつ"
        "推論精度を維持する設計が求められます。"
    ),
    (
        "二次方程式 ax^2 + bx + c = 0 (a ≠ 0) に対して、解の公式は x = (-b ± √(b^2 - 4ac)) / (2a) で与えられる。"
        "また、関数 f(x) = x^3 - 3x の極値を求めるには導関数 f'(x) = 3x^2 - 3 = 0 を解き、x = ±1 を得る。"
        "熱力学第一法則は dU = δQ - δW と表され、エネルギー保存則に対応する。"
    ),
    (
        "def merge_sort(arr: list[int]) -> list[int]:\n"
        "    if len(arr) <= 1:\n"
        "        return arr\n"
        "    mid = len(arr) // 2\n"
        "    left = merge_sort(arr[:mid])\n"
        "    right = merge_sort(arr[mid:])\n"
        "    res, i, j = [], 0, 0\n"
        "    while i < len(left) and j < len(right):\n"
        "        if left[i] <= right[j]:\n"
        "            res.append(left[i]); i += 1\n"
        "        else:\n"
        "            res.append(right[j]); j += 1\n"
        "    return res + left[i:] + right[j:]\n"
    ),
]


def format_harmony(user_text: str, reasoning_effort: str) -> str:
    effort_str = "low" if reasoning_effort == "off" else reasoning_effort
    prompt = (
        "<|start|>system<|message|>You are LLM-jp-4, a large language model trained by LLM-jp.\n"
        "Knowledge cutoff: 2025-12\nCurrent date: 2026-12-15\n\n"
        f"Reasoning: {effort_str}\n\n"
        "# Valid channels: analysis, commentary, final. Channel must be included for every message.<|end|>"
        f"<|start|>user<|message|>{user_text}<|end|>"
    )
    if reasoning_effort == "off":
        prompt += "<|start|>assistant<|channel|>analysis<|message|><|end|><|start|>assistant<|channel|>final<|message|>"
    else:
        prompt += "<|start|>assistant"
    return prompt


def split_harmony(raw: str, effort: str) -> tuple[str, str]:
    if effort == "off":
        ans = raw.split("<|return|>")[0].split("<|end|>")[0].strip()
        return "", ans
    thinking = ""
    answer = raw
    if "<|channel|>analysis<|message|>" in raw:
        after = raw.split("<|channel|>analysis<|message|>", 1)[1]
        if "<|end|>" in after:
            thinking, rest = after.split("<|end|>", 1)
            if "<|channel|>final<|message|>" in rest:
                answer = rest.split("<|channel|>final<|message|>", 1)[1]
            else:
                answer = rest
        else:
            thinking = after
            answer = ""
    elif "<|channel|>final<|message|>" in raw:
        answer = raw.split("<|channel|>final<|message|>", 1)[1]
    answer = answer.split("<|return|>")[0].split("<|end|>")[0].strip()
    return thinking.strip(), answer


def extract_python_code(text: str) -> str:
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1)
    return text


def check_code_bsearch(ans: str) -> tuple[bool, str]:
    code = extract_python_code(ans)
    ns: dict[str, Any] = {}
    try:
        exec(code, ns, ns)
        fn = ns.get("binary_search")
        if not callable(fn):
            return False, "binary_search not defined"
        cases = [
            ([], 5, -1),
            ([1], 1, 0),
            ([1], 2, -1),
            ([1, 3, 5, 7, 9], 1, 0),
            ([1, 3, 5, 7, 9], 7, 3),
            ([1, 3, 5, 7, 9], 9, 4),
            ([1, 3, 5, 7, 9], 4, -1),
        ]
        for arr, target, exp in cases:
            got = fn(arr, target)
            if got != exp:
                return False, f"binary_search({arr}, {target})={got}, expected {exp}"
        return True, "all 7 cases passed"
    except Exception as e:
        return False, f"exec error: {e!r}"


def check_code_palindrome(ans: str) -> tuple[bool, str]:
    code = extract_python_code(ans)
    ns: dict[str, Any] = {}
    try:
        exec(code, ns, ns)
        fn = ns.get("is_palindrome")
        if not callable(fn):
            return False, "is_palindrome not defined"
        cases = [
            ("racecar", True),
            ("Race Car", True),
            ("hello", False),
            ("A man a plan a canal Panama", True),
            ("", True),
        ]
        for s, exp in cases:
            got = fn(s)
            if bool(got) != exp:
                return False, f"is_palindrome({s!r})={got}, expected {exp}"
        return True, "all 5 cases passed"
    except Exception as e:
        return False, f"exec error: {e!r}"


def check_ja_json(ans: str) -> tuple[bool, str]:
    cleaned = ans.strip()
    m = re.search(r"```(?:json)?\s*\n(.*?)```", cleaned, re.DOTALL | re.IGNORECASE)
    if m:
        cleaned = m.group(1).strip()
    try:
        obj = json.loads(cleaned)
        cities = obj.get("cities") if isinstance(obj, dict) else None
        if not isinstance(cities, list) or len(cities) < 2:
            return False, "missing cities list"
        names = "".join(str(c.get("name", "")) for c in cities if isinstance(c, dict))
        ok = ("東京" in names) and ("大阪" in names)
        return ok, "valid JSON with Tokyo & Osaka" if ok else f"unexpected names: {names}"
    except Exception as e:
        return False, f"invalid JSON: {e!r}"


def check_ja_3lines(ans: str) -> tuple[bool, str]:
    lines = [ln.strip() for ln in ans.splitlines() if ln.strip()]
    bullets = [ln for ln in lines if ln.startswith("- ") or ln.startswith("・") or ln.startswith("* ")]
    has_seasons = sum(1 for k in ("春", "夏", "秋", "冬") if k in ans) >= 3
    ok = (len(bullets) == 3) and has_seasons
    return ok, f"bullets={len(bullets)}, has_seasons={has_seasons}"


def check_ja_keigo(ans: str) -> tuple[bool, str]:
    polite_markers = ("送付", "お送り", "いたします", "申し上げます", "ご案内", "差し上げ")
    ok = any(m in ans for m in polite_markers) and len(ans) <= 160 and len(ans) >= 8
    return ok, f"len={len(ans)}"


TASKS = [
    ("math_mul", "low", "17 × 23 を計算して、最終的な数値のみ答えてください。", lambda a: ("391" in a, "expect 391")),
    ("math_mul2", "low", "128 × 37 を計算して、答えを教えてください。", lambda a: ("4736" in a.replace(",", ""), "expect 4736")),
    ("math_pow", "low", "2の10乗から3の5乗を引いた値を求めてください。", lambda a: ("781" in a.replace(",", ""), "expect 781")),
    ("math_quad", "low", "二次方程式 x^2 - 7x + 12 = 0 の解をすべて求めてください。", lambda a: (("3" in a and "4" in a), "expect 3 and 4")),
    ("math_sys", "low", "連立方程式 2x + y = 11, x - y = 1 の解 (x, y) を求めてください。", lambda a: (("4" in a and "3" in a), "expect x=4, y=3")),
    ("stem_prob", "low", "サイコロを2個同時に振ったとき、出た目の和が7になる確率を既約分数で答えてください。", lambda a: (("1/6" in a or "\\frac{1}{6}" in a or "6分の1" in a or "６分の１" in a), "expect 1/6")),
    ("stem_ohm", "low", "抵抗 12 Ω に電圧 6 V をかけたときの電流(A)と消費電力(W)をそれぞれ求めてください。", lambda a: (("0.5" in a and "3" in a), "expect 0.5A and 3W")),
    ("ja_json", "off", '東京と大阪について {"cities": [{"name": "...", "region": "..."}, ...]} の形式のJSONのみを出力してください。余計な説明は不要です。', check_ja_json),
    ("ja_3lines", "off", "日本の四季の特徴を、各行「- 」で始まるちょうど3行の箇条書きで簡潔にまとめてください。", check_ja_3lines),
    ("ja_keigo", "off", "「明日、資料を送ります」を取引先向けの丁寧なビジネス敬語に言い換えて、1文だけで答えてください。", check_ja_keigo),
    ("code_py_bsearch", "low", "Pythonで昇順ソート済みリスト arr から target のインデックスを返す関数 binary_search(arr, target)（無ければ -1）を書いてください。説明や使用例は省き、Pythonコードブロックのみで簡潔に出力してください。", check_code_bsearch),
    ("code_py_palin", "low", "Pythonで文字列 s が回文なら True、そうでなければ False を返す関数 is_palindrome(s)（英字の大文字小文字と半角スペースを無視）を書いてください。説明や使用例は省き、Pythonコードブロックのみで簡潔に出力してください。", check_code_palindrome),
]


def compute_bpb(model, raw_tok: Tokenizer) -> dict[str, float]:
    """Compute Bits-Per-Byte (BPB) across standard JP/STEM/Code passages.
    BPB = total_nll_in_bits / total_utf8_bytes (directly comparable across different vocab sizes).
    """
    total_nll_nats = 0.0
    total_tokens = 0
    total_bytes = 0

    for text in BPB_TEXTS:
        ids = raw_tok.encode(text, add_special_tokens=False).ids
        if len(ids) < 2:
            continue
        x = mx.array([ids[:-1]], dtype=mx.int32)
        y = mx.array([ids[1:]], dtype=mx.int32)
        logits = model(x).astype(mx.float32)
        # Cross entropy sum in nats
        log_probs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        nll = -mx.take_along_axis(log_probs, y[..., None], axis=-1).squeeze(-1)
        nll_sum = float(mx.sum(nll).item())
        total_nll_nats += nll_sum
        total_tokens += len(ids) - 1
        total_bytes += len(text.encode("utf-8"))

    bpb = (total_nll_nats / math.log(2.0)) / max(1, total_bytes)
    ppl = math.exp(total_nll_nats / max(1, total_tokens))
    return {
        "bpb": round(bpb, 4),
        "token_ppl": round(ppl, 3),
        "eval_tokens": total_tokens,
        "eval_bytes": total_bytes,
    }


def dir_size_gb(path: Path) -> float:
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return round(total / (1024**3), 3)


def run_long_context_bench(model, tokenizer, kv_bits: int | None, kv_group_size: int) -> dict[str, float]:
    """Measure prefill & decode throughput at ~1024-token context (important for KV-cache evaluation)."""
    filler = "人工知能とモバイル端末上のローカル推論技術は日々進歩しており、プライバシー保護と低遅延を両立できます。"
    long_body = (filler * 28) + "\n上の文章の主題を1文で要約してください。"
    prompt = format_harmony(long_body, "off")
    sampler = make_sampler(temp=0.0)
    gen_kwargs: dict[str, Any] = {}
    if kv_bits is not None:
        gen_kwargs["kv_bits"] = kv_bits
        gen_kwargs["kv_group_size"] = kv_group_size

    mx.reset_peak_memory()
    t0 = time.perf_counter()
    first_t = None
    last_resp = None
    for resp in stream_generate(
        model,
        tokenizer,
        prompt=prompt,
        max_tokens=64,
        sampler=sampler,
        **gen_kwargs,
    ):
        if first_t is None:
            first_t = time.perf_counter()
        last_resp = resp
        if resp.token in (2, 11, 13):
            break

    ttft_ms = ((first_t or time.perf_counter()) - t0) * 1000.0
    return {
        "long_prompt_tokens": getattr(last_resp, "prompt_tokens", 0) if last_resp else 0,
        "long_ttft_ms": round(ttft_ms, 1),
        "long_prompt_tps": round(getattr(last_resp, "prompt_tps", 0.0) if last_resp else 0.0, 1),
        "long_decode_tps": round(getattr(last_resp, "generation_tps", 0.0) if last_resp else 0.0, 1),
        "long_peak_ram_gb": round(mx.get_peak_memory() / 1e9, 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Run standardized MLX evaluation & performance suite")
    ap.add_argument("--exp-id", required=True, help="Unique experiment ID (e.g. exp0_v64k_mixed36)")
    ap.add_argument("--model", type=Path, required=True, help="MLX model directory")
    ap.add_argument("--adapter-path", type=Path, default=None, help="Optional LoRA adapter path")
    ap.add_argument("--draft-model", type=Path, default=None, help="Optional speculative draft model path")
    ap.add_argument("--num-draft-tokens", type=int, default=3)
    ap.add_argument("--kv-bits", type=int, default=None, choices=[4, 8], help="Optional KV cache quantization bits")
    ap.add_argument("--kv-group-size", type=int, default=64)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--notes", type=str, default="")
    ap.add_argument("--skip-long-ctx", action="store_true")
    args = ap.parse_args()

    EXP_DIR.mkdir(parents=True, exist_ok=True)
    DETAILS_DIR.mkdir(parents=True, exist_ok=True)

    size_gb = dir_size_gb(args.model)
    mx.reset_peak_memory()
    t0 = time.perf_counter()
    model, tokenizer = load(
        str(args.model),
        adapter_path=str(args.adapter_path) if args.adapter_path else None,
        tokenizer_config={"trust_remote_code": True},
    )
    load_sec = time.perf_counter() - t0

    draft_model = None
    if args.draft_model:
        draft_model, _ = load(str(args.draft_model), tokenizer_config={"trust_remote_code": True})

    raw_tok = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    vocab_size = raw_tok.get_vocab_size()
    print(f"=== [{args.exp_id}] Loaded in {load_sec:.2f}s | size={size_gb:.3f} GB | vocab={vocab_size:,} ===", flush=True)

    # 1. Bits-Per-Byte (PPL)
    bpb_info = compute_bpb(model, raw_tok)
    print(f"BPB: {bpb_info['bpb']:.4f} (token PPL: {bpb_info['token_ppl']:.3f}, eval_tokens={bpb_info['eval_tokens']})", flush=True)

    # 2. 12-Task Automated Suite
    sampler = make_sampler(temp=0.0)
    gen_kwargs: dict[str, Any] = {}
    if args.kv_bits is not None:
        gen_kwargs["kv_bits"] = args.kv_bits
        gen_kwargs["kv_group_size"] = args.kv_group_size
    if draft_model is not None:
        gen_kwargs["draft_model"] = draft_model
        gen_kwargs["num_draft_tokens"] = args.num_draft_tokens

    task_records = []
    passed = 0
    clean_stops = 0
    ttfts, prompt_tpss, decode_tpss, wall_times = [], [], [], []
    think_tok_counts, total_tok_counts = [], []

    for name, effort, user_prompt, checker in TASKS:
        prompt = format_harmony(user_prompt, effort)
        t_s = time.perf_counter()
        first_t = None
        chunks = []
        last_resp = None
        stopped_clean = False
        in_final = (effort == "off")

        for resp in stream_generate(
            model,
            tokenizer,
            prompt=prompt,
            max_tokens=args.max_tokens,
            sampler=sampler,
            **gen_kwargs,
        ):
            if first_t is None:
                first_t = time.perf_counter()
            chunks.append(resp.text)
            last_resp = resp
            if "<|channel|>final<|message|>" in "".join(chunks[-4:]):
                in_final = True
            if resp.token in (2, 13) or (in_final and resp.token == 11):
                stopped_clean = True
                break

        wall_s = time.perf_counter() - t_s
        raw_out = "".join(chunks)
        thinking, answer = split_harmony(raw_out, effort)
        ok, reason = checker(answer)
        if ok:
            passed += 1
        if stopped_clean:
            clean_stops += 1

        ttft_ms = ((first_t or time.perf_counter()) - t_s) * 1000.0
        p_tps = getattr(last_resp, "prompt_tps", 0.0) if last_resp else 0.0
        d_tps = getattr(last_resp, "generation_tps", 0.0) if last_resp else 0.0
        g_toks = getattr(last_resp, "generation_tokens", len(chunks)) if last_resp else 0
        t_toks = len(raw_tok.encode(thinking, add_special_tokens=False).ids) if thinking else 0

        ttfts.append(ttft_ms)
        prompt_tpss.append(p_tps)
        decode_tpss.append(d_tps)
        wall_times.append(wall_s)
        total_tok_counts.append(g_toks)
        if effort != "off":
            think_tok_counts.append(t_toks)

        status = "PASS" if ok else "FAIL"
        print(
            f"  [{status}] {name:16s} ({effort:3s}) | {d_tps:5.1f} tok/s | {g_toks:3d} tok ({t_toks:3d} think) | "
            f"{wall_s:4.2f}s | clean={stopped_clean} | {reason}",
            flush=True,
        )
        task_records.append(
            {
                "name": name,
                "effort": effort,
                "passed": ok,
                "reason": reason,
                "stopped_clean": stopped_clean,
                "ttft_ms": round(ttft_ms, 1),
                "prompt_tps": round(p_tps, 1),
                "decode_tps": round(d_tps, 1),
                "gen_tokens": g_toks,
                "think_tokens": t_toks,
                "wall_s": round(wall_s, 3),
                "thinking": thinking,
                "answer": answer,
            }
        )

    peak_ram_gb = round(mx.get_peak_memory() / 1e9, 3)

    long_info = {}
    if not args.skip_long_ctx:
        long_info = run_long_context_bench(model, tokenizer, args.kv_bits, args.kv_group_size)
        print(
            f"  [LONG-CTX ~{long_info['long_prompt_tokens']} tok] TTFT={long_info['long_ttft_ms']}ms | "
            f"Prompt={long_info['long_prompt_tps']} tok/s | Decode={long_info['long_decode_tps']} tok/s | "
            f"PeakRAM={long_info['long_peak_ram_gb']} GB",
            flush=True,
        )

    summary = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "exp_id": args.exp_id,
        "model": str(args.model),
        "adapter_path": str(args.adapter_path) if args.adapter_path else None,
        "draft_model": str(args.draft_model) if args.draft_model else None,
        "kv_bits": args.kv_bits,
        "vocab_size": vocab_size,
        "model_size_gb": size_gb,
        "load_time_s": round(load_sec, 3),
        "peak_ram_gb": peak_ram_gb,
        "bpb": bpb_info["bpb"],
        "token_ppl": bpb_info["token_ppl"],
        "passed": passed,
        "total_tasks": len(TASKS),
        "accuracy_pct": round(100.0 * passed / len(TASKS), 1),
        "clean_stop_pct": round(100.0 * clean_stops / len(TASKS), 1),
        "avg_ttft_ms": round(sum(ttfts) / len(ttfts), 1),
        "avg_prompt_tps": round(sum(prompt_tpss) / len(prompt_tpss), 1),
        "avg_decode_tps": round(sum(decode_tpss) / len(decode_tpss), 1),
        "avg_wall_s": round(sum(wall_times) / len(wall_times), 2),
        "avg_gen_tokens": round(sum(total_tok_counts) / len(total_tok_counts), 1),
        "avg_think_tokens": round(sum(think_tok_counts) / max(1, len(think_tok_counts)), 1),
        "notes": args.notes,
        **long_info,
    }

    with RESULTS_JSONL.open("a", encoding="utf-8") as f:
        f.write(json.dumps(summary, ensure_ascii=False) + "\n")

    detail_path = DETAILS_DIR / f"{args.exp_id}.json"
    detail_path.write_text(
        json.dumps({"summary": summary, "tasks": task_records}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n=== SUMMARY ===")
    print(
        f"[{args.exp_id}] Acc: {passed}/{len(TASKS)} ({summary['accuracy_pct']}%) | BPB: {summary['bpb']} | "
        f"Decode: {summary['avg_decode_tps']} tok/s | Size: {size_gb} GB | PeakRAM: {peak_ram_gb} GB | "
        f"AvgWall: {summary['avg_wall_s']}s | AvgThink: {summary['avg_think_tokens']} tok"
    )
    del model, draft_model
    gc.collect()


if __name__ == "__main__":
    main()

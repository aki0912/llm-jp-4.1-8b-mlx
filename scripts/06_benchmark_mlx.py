#!/usr/bin/env python3
"""Benchmark & quality verification for converted MLX models (pruned vocab + mixed quant)
on Apple Silicon, testing both Harmony Thinking (low) and Fast-Path Instant (off) modes.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import mlx.core as mx
from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler
from tokenizers import Tokenizer

TEST_PROMPTS = [
    ("ja_general_off", "日本の四季の特徴を3行で簡潔に教えてください。", "off"),
    ("ja_stem_low", "二次方程式 x^2 - 5x + 6 = 0 の解を求めてください。", "low"),
    ("ja_math_low", "17 × 23 を計算してください。", "low"),
    ("code_swift_off", "Swiftでフィボナッチ数列の第n項を返す関数を書いてください。", "off"),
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


def split_harmony_text(raw: str, effort: str) -> tuple[str, str]:
    if effort == "off":
        return "", raw.split("<|return|>")[0].split("<|end|>")[0].strip()
    thinking = ""
    answer = raw
    if "<|channel|>analysis<|message|>" in raw:
        after = raw.split("<|channel|>analysis<|message|>", 1)[1]
        if "<|end|>" in after:
            thinking, rest = after.split("<|end|>", 1)
            if "<|channel|>final<|message|>" in rest:
                answer = rest.split("<|channel|>final<|message|>", 1)[1]
    elif "<|channel|>final<|message|>" in raw:
        answer = raw.split("<|channel|>final<|message|>", 1)[1]
    answer = answer.split("<|return|>")[0].split("<|end|>")[0].strip()
    return thinking.strip(), answer


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark MLX mobile model on M3 Pro")
    ap.add_argument("--model", type=Path, required=True, help="Path to MLX model directory")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--temp", type=float, default=0.3)
    args = ap.parse_args()

    print(f"Loading MLX model from {args.model} ...")
    t0 = time.perf_counter()
    model, tokenizer = load(str(args.model), tokenizer_config={"trust_remote_code": True})
    load_sec = time.perf_counter() - t0
    raw_tok = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    print(f"Loaded in {load_sec:.2f}s | vocab_size={raw_tok.get_vocab_size():,} | peak_mem={mx.get_peak_memory() / 1e9:.2f} GB")

    sampler = make_sampler(temp=args.temp, top_p=0.95)
    results = []

    for name, user_text, effort in TEST_PROMPTS:
        prompt = format_harmony(user_text, effort)
        t_start = time.perf_counter()
        first_t = None
        chunks = []
        last_resp = None
        for resp in stream_generate(
            model,
            tokenizer,
            prompt=prompt,
            max_tokens=args.max_tokens,
            sampler=sampler,
        ):
            if first_t is None:
                first_t = time.perf_counter()
            chunks.append(resp.text)
            last_resp = resp
            if resp.token in (2, 13):
                break

        raw_out = "".join(chunks)
        thinking, answer = split_harmony_text(raw_out, effort)
        ttft_ms = ((first_t or time.perf_counter()) - t_start) * 1000.0
        gen_tps = getattr(last_resp, "generation_tps", 0.0) if last_resp else 0.0
        prompt_tps = getattr(last_resp, "prompt_tps", 0.0) if last_resp else 0.0
        gen_tokens = getattr(last_resp, "generation_tokens", len(chunks)) if last_resp else 0
        peak_gb = mx.get_peak_memory() / 1e9

        print(f"\n==================== [{name} | effort={effort}] ====================")
        print(f"TTFT: {ttft_ms:.0f} ms | Prompt: {prompt_tps:.1f} tok/s | Decode: {gen_tps:.1f} tok/s | Tokens: {gen_tokens} | Peak RAM: {peak_gb:.2f} GB")
        if thinking:
            print(f"--- Thinking ---\n{thinking[:300]}{'...' if len(thinking) > 300 else ''}")
        print(f"--- Answer ---\n{answer[:500]}")

        results.append(
            {
                "name": name,
                "effort": effort,
                "ttft_ms": round(ttft_ms, 1),
                "prompt_tps": round(prompt_tps, 1),
                "decode_tps": round(gen_tps, 1),
                "gen_tokens": gen_tokens,
                "peak_ram_gb": round(peak_gb, 3),
                "thinking": thinking,
                "answer": answer,
            }
        )

    out_path = args.model / "benchmark_m3pro.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved benchmark results to {out_path}")


if __name__ == "__main__":
    main()

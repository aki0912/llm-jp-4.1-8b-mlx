#!/usr/bin/env python3
"""Exp 1b: Sweep EAGLE-3 draft bits (4-bit vs 3-bit), K=4..7, and target quantization (mixed_3_6 vs 4-bit)
and record structured results to experiments/exp1_eagle3_results.json.
"""

from __future__ import annotations

import gc
import json
from pathlib import Path

import mlx.core as mx
from mlx_lm import load
from tokenizers import Tokenizer

from eval_suite import TASKS, format_harmony
from exp1_eagle3_mlx import eagle3_generate_greedy, load_eagle3_draft, target_generate_greedy

ROOT = Path(__file__).resolve().parent.parent
EAGLE_DIR = ROOT / "models" / "llm-jp-4.1-8b-thinking-eagle3"
OUT_JSON = ROOT / "experiments" / "exp1_eagle3_results.json"


def run_combo(target_dir: Path, label: str, draft_bits: int, k_values: list[int]) -> list[dict]:
    print(f"\n=== [{label}] target={target_dir.name} draft_bits={draft_bits} ===", flush=True)
    target_model, _ = load(str(target_dir), tokenizer_config={"trust_remote_code": True})
    raw_tok = Tokenizer.from_file(str(target_dir / "tokenizer.json"))
    draft_model, d2t_map = load_eagle3_draft(EAGLE_DIR, target_dir, quant_bits=draft_bits)

    subset = TASKS[:6] + [TASKS[7], TASKS[10]]
    base_cache = {}
    for name, effort, prompt_txt, _ in subset:
        pids = raw_tok.encode(format_harmony(prompt_txt, effort), add_special_tokens=False).ids
        base_cache[name] = (pids, target_generate_greedy(target_model, pids, max_tokens=200))

    avg_base = sum(v[1]["decode_tps"] for v in base_cache.values()) / len(base_cache)
    rows = []
    for k_val in k_values:
        mx.reset_peak_memory()
        e_tpss, accs, steps = [], [], []
        exact_all = True
        for name, (pids, b) in base_cache.items():
            e = eagle3_generate_greedy(
                target_model, draft_model, d2t_map, pids,
                max_tokens=200, num_draft_tokens=k_val, aux_after_layers=(2, 16, 29),
            )
            if e["tokens"] != b["tokens"]:
                exact_all = False
            e_tpss.append(e["decode_tps"])
            accs.append(e["accept_rate"])
            steps.append(e["avg_tokens_per_step"])

        avg_e = sum(e_tpss) / len(e_tpss)
        row = {
            "label": label,
            "target": target_dir.name,
            "draft_bits": draft_bits,
            "k": k_val,
            "baseline_tps": round(avg_base, 1),
            "eagle3_tps": round(avg_e, 1),
            "speedup": round(avg_e / max(0.1, avg_base), 2),
            "accept_rate_pct": round(sum(accs) / len(accs), 1),
            "avg_tokens_per_step": round(sum(steps) / len(steps), 2),
            "exact_match": exact_all,
            "peak_ram_gb": round(mx.get_peak_memory() / 1e9, 3),
        }
        rows.append(row)
        print(
            f"  K={k_val}: {row['baseline_tps']} -> {row['eagle3_tps']} tok/s ({row['speedup']}x) | "
            f"Accept={row['accept_rate_pct']}% ({row['avg_tokens_per_step']} tok/step) | "
            f"Exact={row['exact_match']} | PeakRAM={row['peak_ram_gb']} GB",
            flush=True,
        )

    del target_model, draft_model
    gc.collect()
    return rows


def main() -> None:
    all_rows = []
    m36 = ROOT / "artifacts" / "llm-jp-4.1-8b-thinking-v48k-e3-mlx-mixed_3_6"
    all_rows.extend(run_combo(m36, "v48k_e3_mixed36_d4", draft_bits=4, k_values=[4, 5, 6, 7]))
    all_rows.extend(run_combo(m36, "v48k_e3_mixed36_d3", draft_bits=3, k_values=[4, 5, 6]))

    # Also test with 12/12 (100% accuracy) v48k-e3 uniform 4-bit target!
    t4 = ROOT / "artifacts" / "llm-jp-4.1-8b-thinking-v48k-e3-mlx-4bit"
    if t4.exists():
        all_rows.extend(run_combo(t4, "v48k_e3_4bit_d4", draft_bits=4, k_values=[4, 5, 6]))

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(all_rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved EAGLE-3 sweep to {OUT_JSON}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Exp 5: Layer Importance Analysis (ShortGPT Block Influence) and Depth Pruning
for llm-jp-4.1-8b-thinking.

Measures Block Influence BI_i = 1 - E[cosine_similarity(h_in, h_out)] across all 32 layers
on JP + STEM + Code calibration prompts, saves `experiments/layer_importance.json`,
and optionally exports a depth-pruned MLX model removing the N least-important middle layers.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.base import create_attention_mask
from tokenizers import Tokenizer

from eval_suite import BPB_TEXTS, TASKS, format_harmony

ROOT = Path(__file__).resolve().parent.parent


def compute_layer_importance(model_dir: Path) -> list[dict]:
    model, _ = load(str(model_dir), tokenizer_config={"trust_remote_code": True})
    raw_tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))

    prompts = list(BPB_TEXTS) + [format_harmony(t[2], t[1]) for t in TASKS[:6]]
    n_layers = len(model.model.layers)
    cos_sums = [0.0] * n_layers
    tok_total = 0

    for text in prompts:
        ids = raw_tok.encode(text, add_special_tokens=False).ids
        x = mx.array([ids], dtype=mx.int32)
        h = model.model.embed_tokens(x)
        mask = create_attention_mask(h, None)
        for idx, layer in enumerate(model.model.layers):
            h_in = h.astype(mx.float32)
            h_out = layer(h, mask, cache=None)
            h_out_f = h_out.astype(mx.float32)
            dot = mx.sum(h_in * h_out_f, axis=-1)
            norm_in = mx.sqrt(mx.sum(h_in * h_in, axis=-1) + 1e-8)
            norm_out = mx.sqrt(mx.sum(h_out_f * h_out_f, axis=-1) + 1e-8)
            cos = dot / (norm_in * norm_out)
            cos_sums[idx] += float(mx.sum(cos).item())
            h = h_out
        mx.eval(h)
        tok_total += len(ids)

    rows = []
    for idx in range(n_layers):
        avg_cos = cos_sums[idx] / max(1, tok_total)
        bi = 1.0 - avg_cos
        rows.append({"layer": idx, "avg_cos": round(avg_cos, 6), "block_influence": round(bi, 6)})
    return rows


def export_pruned_mlx_model(src_dir: Path, out_dir: Path, drop_layers: list[int]) -> None:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = json.loads((src_dir / "config.json").read_text(encoding="utf-8"))
    orig_n = cfg["num_hidden_layers"]
    drop_set = set(drop_layers)
    keep_layers = [i for i in range(orig_n) if i not in drop_set]
    old_to_new = {old: new for new, old in enumerate(keep_layers)}

    # Copy metadata
    for p in src_dir.iterdir():
        if p.is_file() and not p.name.endswith(".safetensors") and p.name != "model.safetensors.index.json":
            shutil.copy2(p, out_dir / p.name)

    cfg["num_hidden_layers"] = len(keep_layers)
    # Remap per-layer quantization keys if present
    if "quantization" in cfg and isinstance(cfg["quantization"], dict):
        new_q = {}
        for k, v in cfg["quantization"].items():
            if k.startswith("model.layers."):
                parts = k.split(".")
                old_idx = int(parts[2])
                if old_idx in old_to_new:
                    parts[2] = str(old_to_new[old_idx])
                    new_q[".".join(parts)] = v
            else:
                new_q[k] = v
        cfg["quantization"] = new_q

    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")

    # Load all safetensors weights, drop layers, remap indices, and save single shard
    weights = {}
    for shard in sorted(src_dir.glob("*.safetensors")):
        weights.update(mx.load(str(shard)))

    new_weights = {}
    for k, v in weights.items():
        if k.startswith("model.layers."):
            parts = k.split(".")
            old_idx = int(parts[2])
            if old_idx not in old_to_new:
                continue
            parts[2] = str(old_to_new[old_idx])
            new_weights[".".join(parts)] = v
        else:
            new_weights[k] = v

    mx.save_safetensors(str(out_dir / "model.safetensors"), new_weights)
    print(f"Exported pruned {len(keep_layers)}-layer model to {out_dir} (dropped {sorted(drop_layers)})")


def main() -> None:
    ap = argparse.ArgumentParser(description="ShortGPT Block Influence & Depth Pruning")
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--drop-count", type=int, default=0, help="Number of least-important middle layers to drop")
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args()

    rows = compute_layer_importance(args.model)
    out_json = ROOT / "experiments" / "layer_importance.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    ranked = sorted(rows, key=lambda r: r["block_influence"])
    print("\n=== Layer Block Influence (lowest = most redundant) ===")
    for r in ranked[:12]:
        print(f"  layer {r['layer']:2d}: BI={r['block_influence']:.5f} (cos={r['avg_cos']:.5f})")

    if args.drop_count > 0:
        if args.out_dir is None:
            raise SystemExit("--out-dir is required when --drop-count > 0")
        # Never drop first 2 or last 2 layers
        n = len(rows)
        eligible = [r for r in ranked if 2 <= r["layer"] <= n - 3]
        drop_layers = [r["layer"] for r in eligible[: args.drop_count]]
        export_pruned_mlx_model(args.model, args.out_dir, drop_layers)


if __name__ == "__main__":
    main()

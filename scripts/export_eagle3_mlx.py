#!/usr/bin/env python3
"""Export a mobile-ready, 4-bit quantized, vocab-remapped EAGLE-3 draft bundle
inside a target MLX model directory (`<target>/eagle3/`).

Produces:
  - <target>/eagle3/eagle3_config.json   (hidden_size, draft_vocab_size, aux_layers, quant config)
  - <target>/eagle3/weights.safetensors  (4-bit quantized MLX weights + remapped `draft_to_target` int32 table)

Total bundle size: ~260 MB (down from 981 MB BF16), enabling 2.5-3.0x lossless speedup on Mac & iPhone!
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from exp1_eagle3_mlx import Eagle3DraftModel

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser(description="Export quantized EAGLE-3 draft bundle for MLX Swift / Python")
    ap.add_argument("--eagle-src", type=Path, default=ROOT / "models" / "llm-jp-4.1-8b-thinking-eagle3")
    ap.add_argument("--target-mlx", type=Path, required=True, help="Target MLX model dir (e.g. artifacts/...-v48k-e3-mlx-4bit-g128)")
    ap.add_argument("--keep-ids", type=Path, default=None, help="pruned_keep_ids.json for remapping d2t")
    ap.add_argument("--bits", type=int, default=4, choices=[3, 4, 8])
    ap.add_argument("--group-size", type=int, default=64)
    args = ap.parse_args()

    cfg = json.loads((args.eagle_src / "config.json").read_text(encoding="utf-8"))
    target_cfg = json.loads((args.target_mlx / "config.json").read_text(encoding="utf-8"))
    target_vocab = target_cfg["vocab_size"]

    draft = Eagle3DraftModel(
        hidden_size=cfg["hidden_size"],
        intermediate_size=cfg["intermediate_size"],
        draft_vocab_size=cfg["draft_vocab_size"],
        eps=cfg.get("rms_norm_eps", 1e-6),
    )

    raw_weights = mx.load(str(args.eagle_src / "model.safetensors"))
    d2t = raw_weights.pop("d2t")
    raw_weights.pop("t2d", None)

    casted = {k: v.astype(mx.float16) for k, v in raw_weights.items()}
    draft.load_weights(list(casted.items()), strict=True)
    nn.quantize(draft, group_size=args.group_size, bits=args.bits)
    mx.eval(draft.parameters())

    # Remap draft_id -> target_id
    orig_target_ids = (mx.arange(len(d2t), dtype=d2t.dtype) + d2t).tolist()
    keep_path = args.keep_ids
    if keep_path is None and target_vocab != 196608:
        cand = ROOT / "models" / f"llm-jp-4.1-8b-thinking-v{target_vocab // 1024}k-e3" / "pruned_keep_ids.json"
        if cand.exists():
            keep_path = cand

    if keep_path is not None and keep_path.exists():
        keep_ids = json.loads(keep_path.read_text(encoding="utf-8"))["keep_ids"]
        orig_to_new = {orig: new for new, orig in enumerate(keep_ids)}
        mapped = [orig_to_new[oid] for oid in orig_target_ids]
        print(f"Remapped all {len(mapped):,} draft tokens into pruned {len(keep_ids):,} vocab (0 missing).")
    else:
        mapped = orig_target_ids

    out_dir = args.target_mlx / "eagle3"
    out_dir.mkdir(parents=True, exist_ok=True)

    flat_params = dict(tree_flatten(draft.parameters()))
    flat_params["draft_to_target"] = mx.array(mapped, dtype=mx.int32)
    mx.save_safetensors(str(out_dir / "weights.safetensors"), flat_params)

    eagle_cfg = {
        "architecture": "LlamaForCausalLMEagle3",
        "hidden_size": cfg["hidden_size"],
        "intermediate_size": cfg["intermediate_size"],
        "num_attention_heads": cfg["num_attention_heads"],
        "num_key_value_heads": cfg["num_key_value_heads"],
        "head_dim": cfg.get("head_dim", 128),
        "rms_norm_eps": cfg.get("rms_norm_eps", 1e-6),
        "rope_theta": cfg.get("rope_theta", 500000.0),
        "draft_vocab_size": cfg["draft_vocab_size"],
        "target_vocab_size": target_vocab,
        "aux_after_layers": [2, 16, 29],
        "recommended_k": 6,
        "quantization": {
            "bits": args.bits,
            "group_size": args.group_size,
            "mode": "affine",
        },
    }
    (out_dir / "eagle3_config.json").write_text(
        json.dumps(eagle_cfg, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    size_mb = sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file()) / (1024**2)
    print(f"Exported mobile EAGLE-3 bundle to {out_dir} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()

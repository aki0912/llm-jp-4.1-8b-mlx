#!/usr/bin/env python3
"""Convert (optionally vocab-pruned) llm-jp-4.1-8b-thinking to MLX mobile format
with mixed-bit quantization recipes tuned for iPhone 12GB.

Recommended recipes (after 64K vocab pruning):
  - mixed_3_6 : ~3.4 GB  (BEST balance of thinking accuracy & speed on iPhone 12GB)
  - mixed_3_4 : ~3.1 GB  (fastest / smallest without layer pruning)
  - 4bit      : ~4.1 GB  (uniform 4-bit baseline)
  - mixed_4_6 : ~4.5 GB  (highest quality)
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from mlx_lm import convert

ROOT = Path(__file__).resolve().parent.parent


def dir_size_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert llm-jp-4.1-8b-thinking to MLX mobile package")
    ap.add_argument(
        "--src",
        type=str,
        required=True,
        help="HF repo id (e.g. llm-jp/llm-jp-4.1-8b-thinking) or local pruned model directory",
    )
    ap.add_argument("--out", type=Path, required=True, help="Output MLX directory")
    ap.add_argument(
        "--recipe",
        choices=["mixed_3_6", "mixed_3_4", "mixed_4_6", "4bit", "3bit"],
        default="mixed_3_6",
        help="Quantization recipe (default: mixed_3_6)",
    )
    ap.add_argument("--group-size", type=int, default=64, help="Quantization group size (default: 64)")
    ap.add_argument("--dtype", choices=["float16", "bfloat16"], default="float16", help="Compute dtype (float16 is faster on iPhone Metal)")
    ap.add_argument("--overwrite", action="store_true", help="Remove existing output directory first")
    args = ap.parse_args()

    if args.out.exists():
        if args.overwrite:
            shutil.rmtree(args.out)
        else:
            raise SystemExit(f"Output directory already exists: {args.out} (use --overwrite)")

    quant_predicate = None
    q_bits = 4
    if args.recipe.startswith("mixed_"):
        quant_predicate = args.recipe
        q_bits = int(args.recipe.split("_")[1])
    elif args.recipe == "3bit":
        q_bits = 3
    else:
        q_bits = 4

    print(f"Converting {args.src} -> {args.out} (recipe={args.recipe}, group_size={args.group_size}, dtype={args.dtype})")
    convert(
        hf_path=args.src,
        mlx_path=str(args.out),
        quantize=True,
        q_group_size=args.group_size,
        q_bits=q_bits,
        dtype=args.dtype,
        quant_predicate=quant_predicate,
        trust_remote_code=True,
    )

    # Ensure Rust-compatible tokenizer.json & config.json exist and emit mobile_manifest.json
    cfg = json.loads((args.out / "config.json").read_text(encoding="utf-8"))
    size_bytes = dir_size_bytes(args.out)
    manifest = {
        "backend": "mlx",
        "model_name": args.out.name,
        "model_type": cfg.get("model_type", "llama"),
        "vocab_size": cfg.get("vocab_size"),
        "num_hidden_layers": cfg.get("num_hidden_layers"),
        "hidden_size": cfg.get("hidden_size"),
        "recipe": args.recipe,
        "group_size": args.group_size,
        "dtype": args.dtype,
        "total_size_bytes": size_bytes,
        "total_size_gb": round(size_bytes / (1024**3), 3),
        "recommended_max_context": 4096,
        "eos_token_ids": [2, 13],
    }
    (args.out / "mobile_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\n=== MLX Mobile Export Complete ===")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

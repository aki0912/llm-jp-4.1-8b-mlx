#!/usr/bin/env python3
"""End-to-end mobile optimization pipeline for llm-jp-4.1-8b-thinking:
  1. Download base HF safetensors (17 GB BF16) to models/llm-jp-4.1-8b-thinking-bf16
  2. Prune vocabulary (196,608 -> 65,536 by default; -1.07B params, 1/3 lm_head cost)
  3. Export MLX mixed-bit mobile package (default: mixed_3_6, ~3.4 GB)
  4. Optionally export Core ML (ANE / MLState / 4-bit LUT) package suite
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parent.parent
REPO_ID = "llm-jp/llm-jp-4.1-8b-thinking"


def run(cmd: list[str]) -> None:
    print("\n>>>", " ".join(cmd))
    subprocess.run(cmd, check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run full llm-jp-4.1-8b-thinking iPhone optimization pipeline")
    ap.add_argument("--target-vocab", type=int, default=65536, help="Pruned vocab size (default: 65536; 0 to skip pruning)")
    ap.add_argument("--mlx-recipe", default="mixed_3_6", choices=["mixed_3_6", "mixed_3_4", "mixed_4_6", "4bit", "3bit"])
    ap.add_argument("--export-coreml", action="store_true", help="Also run Core ML (ANE) export after pruning")
    ap.add_argument("--coreml-max-seq", type=int, default=2048)
    args = ap.parse_args()

    bf16_dir = ROOT / "models" / "llm-jp-4.1-8b-thinking-bf16"
    print(f"=== Step 1: Ensuring base model is downloaded at {bf16_dir} ===")
    bf16_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id=REPO_ID, local_dir=str(bf16_dir))

    if args.target_vocab > 0:
        pruned_dir = ROOT / "models" / f"llm-jp-4.1-8b-thinking-v{args.target_vocab // 1024}k"
        print(f"\n=== Step 2: Pruning vocabulary to {args.target_vocab:,} ===")
        run([
            sys.executable,
            str(ROOT / "scripts" / "02_prune_vocab.py"),
            "--model-dir",
            str(bf16_dir),
            "--out-dir",
            str(pruned_dir),
            "--target-vocab",
            str(args.target_vocab),
        ])
        source_for_export = pruned_dir
        suffix = f"v{args.target_vocab // 1024}k"
    else:
        source_for_export = bf16_dir
        suffix = "v196k"

    mlx_out = ROOT / "artifacts" / f"llm-jp-4.1-8b-thinking-{suffix}-mlx-{args.mlx_recipe}"
    print(f"\n=== Step 3: Exporting MLX ({args.mlx_recipe}) -> {mlx_out} ===")
    run([
        sys.executable,
        str(ROOT / "scripts" / "03_convert_mlx.py"),
        "--src",
        str(source_for_export),
        "--out",
        str(mlx_out),
        "--recipe",
        args.mlx_recipe,
        "--overwrite",
    ])

    if args.export_coreml:
        coreml_out = ROOT / "artifacts" / f"llm-jp-4.1-8b-thinking-{suffix}-coreml-ane"
        print(f"\n=== Step 4: Exporting Core ML (ANE) -> {coreml_out} ===")
        run([
            sys.executable,
            str(ROOT / "scripts" / "05_convert_coreml.py"),
            "--model-dir",
            str(source_for_export),
            "--out-dir",
            str(coreml_out),
            "--max-seq-len",
            str(args.coreml_max_seq),
        ])

    print("\n=== Pipeline Complete ===")
    print(f"MLX package ready: {mlx_out}")
    if args.export_coreml:
        print(f"Core ML package ready: {coreml_out}")


if __name__ == "__main__":
    main()

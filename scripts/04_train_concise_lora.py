#!/usr/bin/env python3
"""Prepare and run Concise-Thinking / Vocab-Recovery LoRA fine-tuning on M3 Pro (36GB) using mlx_lm.

Supports two use cases:
1. Recovery LoRA after vocabulary pruning (64K/48K) to adapt to slightly finer subword splits.
2. Concise-Thinking LoRA to shrink Harmony `analysis` chains by 3-5x for snappy iPhone UX.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

SEED_CONCISE_EXAMPLES = [
    {
        "messages": [
            {"role": "user", "content": "17 × 23 を暗算で計算して。"},
            {
                "role": "assistant",
                "thinking": "17×20=340, 17×3=51, 合計391。",
                "content": "17 × 23 = **391** です。（17×20=340 に 17×3=51 を足します）",
            },
        ]
    },
    {
        "messages": [
            {"role": "user", "content": "iPhoneのバッテリー消費を抑えるコツを3つ簡潔に教えて。"},
            {
                "role": "assistant",
                "thinking": "要点3つ: 画面輝度/自動ロック、バックグラウンド更新制限、低電力モード/最適化充電。",
                "content": "1. **画面の明るさ・自動ロック調整**: 自動明るさ調節をONにし、自動ロックを30秒〜1分に設定。\n2. **バックグラウンド更新の制限**: 不要なアプリの「Appのバックグラウンド更新」と位置情報（常に許可）をOFF。\n3. **充電の最適化**: 「バッテリー充電の最適化」をONにし、残量が少ない時は低電力モードを活用。",
            },
        ]
    },
    {
        "messages": [
            {"role": "user", "content": "Swiftで配列の重複を順序を保ったまま除去する関数を書いて。"},
            {
                "role": "assistant",
                "thinking": "Setで既出管理しfilter。Hashable制約。",
                "content": "```swift\nfunc uniquePreservingOrder<T: Hashable>(_ items: [T]) -> [T] {\n    var seen = Set<T>()\n    return items.filter { seen.insert($0).inserted }\n}\n```",
            },
        ]
    },
]


def render_harmony_training_sample(example: dict) -> str:
    """Renders a training sample in exact llm-jp-4.1 Harmony format."""
    msgs = example["messages"]
    out = [
        "<|start|>system<|message|>You are LLM-jp-4, a large language model trained by LLM-jp.\n"
        "Knowledge cutoff: 2025-12\nCurrent date: 2026-12-15\n\nReasoning: low\n\n"
        "# Valid channels: analysis, commentary, final. Channel must be included for every message.<|end|>"
    ]
    for idx, m in enumerate(msgs):
        role = m["role"]
        is_last = idx == len(msgs) - 1
        if role == "user":
            out.append(f"<|start|>user<|message|>{m['content']}<|end|>")
        elif role == "assistant":
            if is_last:
                if m.get("thinking"):
                    out.append(f"<|start|>assistant<|channel|>analysis<|message|>{m['thinking']}<|end|>")
                out.append(f"<|start|>assistant<|channel|>final<|message|>{m['content']}<|return|>")
            else:
                out.append(f"<|start|>assistant<|channel|>final<|message|>{m['content']}<|end|>")
    return "".join(out)


def write_seed_dataset(data_dir: Path) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps({"text": render_harmony_training_sample(ex)}, ensure_ascii=False) for ex in SEED_CONCISE_EXAMPLES]
    (data_dir / "train.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (data_dir / "valid.jsonl").write_text(lines[0] + "\n", encoding="utf-8")
    print(f"Wrote seed concise-thinking Harmony dataset to {data_dir}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Concise-Thinking / Recovery LoRA trainer via mlx_lm")
    ap.add_argument("--prepare-seed", action="store_true", help="Create seed Harmony JSONL dataset")
    ap.add_argument("--data-dir", type=Path, default=ROOT / "artifacts" / "concise_lora_data")
    ap.add_argument("--model", type=Path, help="Base MLX model directory")
    ap.add_argument("--adapter-out", type=Path, default=ROOT / "artifacts" / "concise_lora_adapter")
    ap.add_argument("--fused-out", type=Path, default=None, help="Optional fused MLX output directory")
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--num-layers", type=int, default=16)
    args = ap.parse_args()

    if args.prepare_seed:
        write_seed_dataset(args.data_dir)
        if not args.model:
            return

    if not args.model:
        raise SystemExit("--model is required to run training")

    cmd = [
        sys.executable,
        "-m",
        "mlx_lm",
        "lora",
        "--model",
        str(args.model),
        "--train",
        "--data",
        str(args.data_dir),
        "--adapter-path",
        str(args.adapter_out),
        "--iters",
        str(args.iters),
        "--batch-size",
        str(args.batch_size),
        "--learning-rate",
        str(args.lr),
        "--num-layers",
        str(args.num_layers),
        "--grad-checkpoint",
    ]
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)

    if args.fused_out:
        fuse_cmd = [
            sys.executable,
            "-m",
            "mlx_lm",
            "fuse",
            "--model",
            str(args.model),
            "--adapter-path",
            str(args.adapter_out),
            "--save-path",
            str(args.fused_out),
            "--de-quantize",
        ]
        print("Fusing:", " ".join(fuse_cmd))
        subprocess.run(fuse_cmd, check=True)


if __name__ == "__main__":
    main()

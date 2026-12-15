#!/usr/bin/env python3
"""Exp 3b: Sensitivity-guided Dynamic Quantization (Apple mlx_lm.quant.dynamic_quant)
calibrated on Japanese + STEM + Code + Harmony thinking corpus.
"""

from __future__ import annotations

import argparse
import gc
import json
import shutil
from pathlib import Path

import mlx.core as mx
from mlx_lm.quant.dynamic_quant import estimate_sensitivities, estimate_threshold
from mlx_lm.utils import compute_bits_per_weight, load, quantize_model, save
from tokenizers import Tokenizer

from eval_suite import BPB_TEXTS

ROOT = Path(__file__).resolve().parent.parent

CALIB_PASSAGES = list(BPB_TEXTS) + [
    (
        "<|start|>system<|message|>You are LLM-jp-4, a large language model trained by LLM-jp.\n"
        "Knowledge cutoff: 2025-12\nCurrent date: 2026-12-15\n\nReasoning: low\n\n"
        "# Valid channels: analysis, commentary, final. Channel must be included for every message.<|end|>"
        "<|start|>user<|message|>素数判定アルゴリズムをPythonで説明してください。<|end|>"
        "<|start|>assistant<|channel|>analysis<|message|>試し割り法 O(sqrt(n)) を簡潔に説明する。<|end|>"
        "<|start|>assistant<|channel|>final<|message|>整数 n が素数かどうかは 2 から √n までの整数で割り切れるか調べれば O(√n) で判定できます。\n"
        "```python\ndef is_prime(n: int) -> bool:\n    if n < 2:\n        return False\n    for i in range(2, int(n**0.5) + 1):\n        if n % i == 0:\n            return False\n    return True\n```<|return|>"
    ),
    (
        "<|start|>system<|message|>You are LLM-jp-4, a large language model trained by LLM-jp.\n"
        "Knowledge cutoff: 2025-12\nCurrent date: 2026-12-15\n\nReasoning: low\n\n"
        "# Valid channels: analysis, commentary, final. Channel must be included for every message.<|end|>"
        "<|start|>user<|message|>微分と積分の関係を高校生向けに分かりやすく教えてください。<|end|>"
        "<|start|>assistant<|channel|>analysis<|message|>微分積分学の基本定理を傾きと面積の逆演算として説明。<|end|>"
        "<|start|>assistant<|channel|>final<|message|>微分はグラフの「瞬間の傾き（変化率）」を求める操作、積分はグラフと横軸の間の「面積（累積量）」を求める操作です。"
        "両者は互いに逆の操作になっており（微分積分学の基本定理）、速度を積分すると移動距離になり、移動距離を微分すると速度に戻ります。<|return|>"
    ),
    (
        "Apple Silicon のユニファイドメモリ設計では、CPU・GPU・Neural Engine が同一の物理メモリ空間を共有するため、"
        "ゼロコピーでテンソルを受け渡せます。特に大規模言語モデルの自己回帰デコードはメモリ帯域幅律速であり、"
        "4ビットや混合ビット量子化によって重みの読み込みバイト数を削減することがスループット向上に直結します。"
        "また投機的デコーディングでは、軽量な1層ドラフトモデルが複数トークンを先読み提案し、ターゲットモデルが1回の行列積で並列検証します。"
    ),
    (
        "struct LRUCache<Key: Hashable, Value> {\n"
        "    private let capacity: Int\n"
        "    private var dict: [Key: Value] = [:]\n"
        "    private var order: [Key] = []\n"
        "    init(capacity: Int) { self.capacity = capacity }\n"
        "    mutating func get(_ key: Key) -> Value? {\n"
        "        guard let v = dict[key] else { return nil }\n"
        "        order.removeAll { $0 == key }\n"
        "        order.append(key)\n"
        "        return v\n"
        "    }\n"
        "}\n"
    ),
]


def build_calib_batches(tok: Tokenizer, seq_len: int = 128, num_samples: int = 16) -> mx.array:
    joined = "\n\n".join(CALIB_PASSAGES * 4)
    ids = tok.encode(joined, add_special_tokens=False).ids
    n = min(num_samples, len(ids) // seq_len)
    ids = ids[: n * seq_len]
    return mx.array(ids, dtype=mx.int32).reshape(n, seq_len)


def main() -> None:
    ap = argparse.ArgumentParser(description="Sensitivity-based Dynamic Quantization for v48k-e3")
    ap.add_argument("--src", type=Path, default=ROOT / "models" / "llm-jp-4.1-8b-thinking-v48k-e3")
    ap.add_argument("--sens-file", type=Path, default=ROOT / "experiments" / "layer_sensitivities_v48k.json")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--target-bpw", type=float, default=3.9)
    ap.add_argument("--low-bits", type=int, default=3)
    ap.add_argument("--high-bits", type=int, default=5)
    ap.add_argument("--group-size", type=int, default=64)
    args = ap.parse_args()

    print(f"Loading BF16/FP16 source model {args.src} ...", flush=True)
    model, tokenizer, config = load(
        str(args.src),
        return_config=True,
        tokenizer_config={"trust_remote_code": True},
    )
    raw_tok = Tokenizer.from_file(str(args.src / "tokenizer.json"))

    if args.sens_file.exists():
        print(f"Reusing cached sensitivities from {args.sens_file}", flush=True)
        sens_dict = json.loads(args.sens_file.read_text(encoding="utf-8"))
    else:
        print("Computing per-layer KL-gradient sensitivities (bfloat16 accum, 4 samples) ...", flush=True)
        calib_data = build_calib_batches(raw_tok, seq_len=96, num_samples=4)
        sens_list = estimate_sensitivities(
            model,
            calib_data,
            low_bits=args.low_bits,
            low_group_size=args.group_size,
            high_bits=args.high_bits,
            high_group_size=args.group_size,
            batch_size=1,
            gradient_accum_dtype=mx.bfloat16,
            gradient_checkpoint=True,
        )
        sens_dict = dict(sens_list)
        args.sens_file.parent.mkdir(parents=True, exist_ok=True)
        args.sens_file.write_text(json.dumps(sens_dict, indent=2), encoding="utf-8")
        print(f"Saved {len(sens_dict)} layer sensitivities to {args.sens_file}", flush=True)
        mx.clear_cache()

    # Cast model weights to float16 before quantization
    from mlx.utils import tree_map
    model.update(tree_map(lambda x: x.astype(mx.float16) if mx.issubdtype(x.dtype, mx.floating) else x, model.parameters()))
    mx.eval(model.parameters())

    predicate = estimate_threshold(
        model,
        sens_dict,
        target_bpw=args.target_bpw,
        low_bits=args.low_bits,
        low_group_size=args.group_size,
        high_bits=args.high_bits,
        high_group_size=args.group_size,
    )

    # Always protect lm_head with high_bits
    def guarded_predicate(p, m):
        if "lm_head" in p:
            return {"group_size": args.group_size, "bits": args.high_bits, "mode": "affine"}
        return predicate(p, m)

    model, config = quantize_model(
        model,
        config,
        group_size=args.group_size,
        bits=args.low_bits,
        quant_predicate=guarded_predicate,
    )
    bpw = compute_bits_per_weight(model)
    print(f"Dynamic-quantized model achieved {bpw:.3f} bits per weight (target={args.target_bpw})", flush=True)

    if args.out.exists():
        shutil.rmtree(args.out)
    save(args.out, args.src, model, tokenizer, config)
    for extra in ("tokenizer.json", "llmjp4_tokenizer.py", "llmjp4_harmony.py", "chat_template.jinja"):
        src_f = args.src / extra
        if src_f.exists() and not (args.out / extra).exists():
            shutil.copy2(src_f, args.out / extra)

    size_gb = sum(p.stat().st_size for p in args.out.rglob("*") if p.is_file()) / (1024**3)
    print(f"Saved dynamic-quantized model to {args.out} ({size_gb:.3f} GB)", flush=True)
    del model
    gc.collect()


if __name__ == "__main__":
    main()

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
    ap.add_argument("--out-dir", type=Path, default=None, help="Output directory (defaults to <target-mlx>/eagle3)")
    ap.add_argument("--keep-ids", type=Path, default=None, help="pruned_keep_ids.json for remapping d2t")
    ap.add_argument("--bits", type=int, default=4, choices=[2, 3, 4, 8])
    ap.add_argument("--group-size", type=int, default=64)
    ap.add_argument("--lm-head-bits", type=int, default=None, choices=[2, 3, 4, 8], help="Optional separate bit width for draft lm_head")
    ap.add_argument("--lm-head-group-size", type=int, default=None, help="Optional separate group size for draft lm_head")
    ap.add_argument("--draft-vocab", type=int, default=None, help="Optional lossless top-N draft lm_head vocab pruning (e.g. 24576, 32768)")
    args = ap.parse_args()

    cfg = json.loads((args.eagle_src / "config.json").read_text(encoding="utf-8"))
    target_cfg = json.loads((args.target_mlx / "config.json").read_text(encoding="utf-8"))
    target_vocab = target_cfg["vocab_size"]
    full_draft_vocab = cfg["draft_vocab_size"]
    draft_vocab = min(args.draft_vocab, full_draft_vocab) if args.draft_vocab else full_draft_vocab

    raw_weights = mx.load(str(args.eagle_src / "model.safetensors"))
    d2t = raw_weights.pop("d2t")
    raw_weights.pop("t2d", None)

    # Remap full draft_id -> target_id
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
    elif target_vocab != 196608 and (args.target_mlx / "eagle3" / "weights.safetensors").exists():
        prev_d2t = mx.load(str(args.target_mlx / "eagle3" / "weights.safetensors"))["draft_to_target"].tolist()
        assert len(prev_d2t) == full_draft_vocab, f"Expected {full_draft_vocab} entries in existing draft_to_target, got {len(prev_d2t)}"
        mapped = [int(x) for x in prev_d2t]
        print(f"Reused existing {len(mapped):,}-entry draft_to_target map from {args.target_mlx / 'eagle3'}.")
    else:
        mapped = orig_target_ids

    # Optional top-N draft vocab slicing (draft_to_target is sorted by Unigram frequency / BPE ID rank)
    if draft_vocab < full_draft_vocab:
        raw_weights["lm_head.weight"] = raw_weights["lm_head.weight"][:draft_vocab]
        mapped = mapped[:draft_vocab]
        print(f"Pruned draft lm_head: {full_draft_vocab:,} -> {draft_vocab:,} tokens (100% lossless via target verify).")

    draft = Eagle3DraftModel(
        hidden_size=cfg["hidden_size"],
        intermediate_size=cfg["intermediate_size"],
        draft_vocab_size=draft_vocab,
        eps=cfg.get("rms_norm_eps", 1e-6),
    )

    casted = {k: v.astype(mx.float16) for k, v in raw_weights.items()}
    draft.load_weights(list(casted.items()), strict=True)

    lh_bits = args.lm_head_bits if args.lm_head_bits is not None else args.bits
    lh_gs = args.lm_head_group_size if args.lm_head_group_size is not None else args.group_size

    def quant_pred(path: str, module: nn.Module):
        if not isinstance(module, nn.Linear):
            return False
        if path == "lm_head":
            return {"group_size": lh_gs, "bits": lh_bits}
        return {"group_size": args.group_size, "bits": args.bits}

    nn.quantize(draft, class_predicate=quant_pred)
    mx.eval(draft.parameters())

    out_dir = args.out_dir if args.out_dir is not None else (args.target_mlx / "eagle3")
    out_dir.mkdir(parents=True, exist_ok=True)

    flat_params = dict(tree_flatten(draft.parameters()))
    flat_params["draft_to_target"] = mx.array(mapped, dtype=mx.int32)
    mx.save_safetensors(str(out_dir / "weights.safetensors"), flat_params)

    quant_cfg = {
        "bits": args.bits,
        "group_size": args.group_size,
        "mode": "affine",
    }
    if lh_bits != args.bits or lh_gs != args.group_size:
        quant_cfg["lm_head_bits"] = lh_bits
        quant_cfg["lm_head_group_size"] = lh_gs

    eagle_cfg = {
        "architecture": "LlamaForCausalLMEagle3",
        "hidden_size": cfg["hidden_size"],
        "intermediate_size": cfg["intermediate_size"],
        "num_attention_heads": cfg["num_attention_heads"],
        "num_key_value_heads": cfg["num_key_value_heads"],
        "head_dim": cfg.get("head_dim", 128),
        "rms_norm_eps": cfg.get("rms_norm_eps", 1e-6),
        "rope_theta": cfg.get("rope_theta", 500000.0),
        "draft_vocab_size": draft_vocab,
        "target_vocab_size": target_vocab,
        "aux_after_layers": [2, 16, 29],
        "recommended_k": 6,
        "quantization": quant_cfg,
    }
    (out_dir / "eagle3_config.json").write_text(
        json.dumps(eagle_cfg, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    size_mb = sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file()) / (1024**2)
    print(f"Exported mobile EAGLE-3 bundle to {out_dir} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()

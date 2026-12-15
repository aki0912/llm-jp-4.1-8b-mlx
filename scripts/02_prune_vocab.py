#!/usr/bin/env python3
"""Vocabulary pruning for llm-jp-4.1-8b-thinking (196,608 -> 49,152 or 65,536).

Key design points:
- Preserves IDs 0..607 verbatim (all special tokens, Harmony tokens, and 256 byte-fallback tokens)
  so bos/eos/pad/Harmony token IDs never shift.
- Always keeps tokens required by chat_template.jinja (Harmony system/developer/assistant strings)
  and common math/STEM Greek letters.
- Filters out non-JP/EN script tokens (Hangul, Arabic, Cyrillic, Thai, etc.) first, then ranks
  remaining JP/EN/code tokens by Unigram log-prob score (optionally boosted by corpus counts).
- Supports --dry-run (tokenizer-only analysis & fertility benchmark without needing full weights)
  as well as full weight slicing (embed_tokens.weight + lm_head.weight) on safetensors shards.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import unicodedata
from pathlib import Path
from typing import Iterable

from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_META_DIR = ROOT / "models" / "llm-jp-4.1-8b-thinking-meta"

FIXED_PREFIX_END = 608  # 0..351 special/reserved + 352..607 <0x00>..<0xFF>

STEM_GREEK = set("αβγδεζηθικλμνξοπρστυφχψωΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ±×÷≠≤≥≈∞∫∑∏√∂∇∈∉⊂⊃∪∩→←⇒⇔°′″")

HARMONY_TEMPLATE_STRINGS = [
    "You are LLM-jp-4, a large language model trained by LLM-jp.",
    "Knowledge cutoff: 2025-12",
    "Current date: 2026-12-15",
    "Reasoning: low",
    "Reasoning: medium",
    "Reasoning: high",
    "# Valid channels: analysis, commentary, final. Channel must be included for every message.",
    "Calls to these tools must go to the commentary channel: 'functions'.",
    "system",
    "developer",
    "user",
    "assistant",
    "analysis",
    "commentary",
    "final",
    "functions",
    "to=functions.",
    "to=assistant",
    "# Instructions",
    "# Tools",
    "json",
]

BENCHMARK_SAMPLES = {
    "ja_general": (
        "日本の首都は東京です。人工知能とスマートフォン向けローカルLLMの進化により、"
        "オフライン環境でも自然な日本語で会話や要約、翻訳ができるようになりました。"
        "プライバシーを守りながら高速に動作する軽量モデルへの期待が高まっています。"
    ),
    "ja_stem": (
        "二次方程式 ax^2 + bx + c = 0 の解の公式は x = (-b ± √(b^2 - 4ac)) / (2a) である。"
        "判別式 D = b^2 - 4ac > 0 のとき異なる2つの実数解を持つ。積分 ∫_0^1 x^2 dx = 1/3。"
    ),
    "en_general": (
        "Running large language models directly on an iPhone with 12GB of unified memory "
        "requires careful optimization of vocabulary embeddings, quantization, and KV caching."
    ),
    "code_python_swift": (
        "def binary_search(arr: list[int], target: int) -> int:\n"
        "    lo, hi = 0, len(arr) - 1\n"
        "    while lo <= hi:\n"
        "        mid = (lo + hi) // 2\n"
        "        if arr[mid] == target:\n"
        "            return mid\n"
        "        elif arr[mid] < target:\n"
        "            lo = mid + 1\n"
        "        else:\n"
        "            hi = mid - 1\n"
        "    return -1\n"
    ),
}


def is_allowed_char(ch: str) -> bool:
    """Keep Japanese (Hiragana, Katakana, CJK Unified Ideographs BMP, JP punctuation),
    ASCII, Latin-1 supplement, common math/STEM symbols, and SentencePiece space ▁.
    Exclude scripts rarely needed on a JP/EN mobile model (Hangul, Cyrillic, Arabic, etc.).
    """
    cp = ord(ch)
    if ch == "▁" or ch in STEM_GREEK:
        return True
    # ASCII printable + whitespace
    if 0x0009 <= cp <= 0x007E:
        return True
    # Latin-1 Supplement (é, ü, ×, ÷, etc.)
    if 0x00A0 <= cp <= 0x00FF:
        return True
    # General punctuation, arrows, math operators, geometric shapes, box drawing
    if 0x2000 <= cp <= 0x27BF:
        return True
    # CJK Symbols & Punctuation, Hiragana, Katakana
    if 0x3000 <= cp <= 0x30FF:
        return True
    # CJK Unified Ideographs (BMP main block) + Extension A
    if 0x4E00 <= cp <= 0x9FFF or 0x3400 <= cp <= 0x4DBF:
        return True
    # Halfwidth and Fullwidth Forms (fullwidth ASCII/katakana)
    if 0xFF00 <= cp <= 0xFFEF:
        return True
    return False


def is_japanese_or_cjk_token(piece: str) -> bool:
    for ch in piece:
        cp = ord(ch)
        if 0x3040 <= cp <= 0x30FF or 0x4E00 <= cp <= 0x9FFF:
            return True
    return False


def is_pure_allowed_token(piece: str) -> bool:
    return all(is_allowed_char(ch) for ch in piece)


def select_keep_ids(
    tok_json: dict,
    target_vocab_size: int,
    jp_bonus: float = 1.2,
    corpus_paths: Iterable[Path] = (),
    eagle3_safetensors: Path | None = None,
) -> list[int]:
    vocab: list[list] = tok_json["model"]["vocab"]
    orig_size = len(vocab)
    if target_vocab_size >= orig_size:
        return list(range(orig_size))
    if target_vocab_size % 128 != 0:
        raise ValueError(f"target_vocab_size ({target_vocab_size}) should be a multiple of 128 for GPU/ANE alignment")

    orig_tok = Tokenizer.from_str(json.dumps(tok_json))

    # 1. Fixed prefix 0..607
    must_keep: set[int] = set(range(FIXED_PREFIX_END))

    # 1b. Optional EAGLE-3 t2d real-generation vocabulary (48,000 tokens!)
    if eagle3_safetensors is not None:
        from safetensors import safe_open
        import torch

        with safe_open(str(eagle3_safetensors), framework="pt", device="cpu") as f:
            t2d = f.get_tensor("t2d")
            eagle_ids = torch.nonzero(t2d, as_tuple=False).squeeze(-1).tolist()
        must_keep.update(eagle_ids)
        print(f"Loaded {len(eagle_ids):,} EAGLE-3 t2d tokens into must_keep (union size={len(must_keep):,})")

    # 2. Harmony template strings
    for s in HARMONY_TEMPLATE_STRINGS:
        for tid in orig_tok.encode(s, add_special_tokens=False).ids:
            must_keep.add(tid)

    # 3. Single-character ASCII, Hiragana, Katakana, common punctuation, STEM Greek
    for tid in range(FIXED_PREFIX_END, orig_size):
        piece = vocab[tid][0]
        stripped = piece.lstrip("▁")
        if len(stripped) == 1 and is_allowed_char(stripped):
            cp = ord(stripped)
            # Keep single ASCII, Hiragana, Katakana, STEM Greek, JP punctuation unconditionally
            if cp <= 0x007E or (0x3000 <= cp <= 0x30FF) or stripped in STEM_GREEK:
                must_keep.add(tid)

    # Optional corpus frequency boost
    corpus_counts: dict[int, int] = {}
    for path in corpus_paths:
        text = path.read_text(encoding="utf-8", errors="ignore")
        for tid in orig_tok.encode(text, add_special_tokens=False).ids:
            corpus_counts[tid] = corpus_counts.get(tid, 0) + 1

    # 4. Score remaining candidates
    allowed_candidates: list[tuple[float, int]] = []
    fallback_candidates: list[tuple[float, int]] = []

    for tid in range(FIXED_PREFIX_END, orig_size):
        if tid in must_keep:
            continue
        piece, score = vocab[tid][0], float(vocab[tid][1])
        # Higher score = higher log probability (closer to 0)
        adj_score = score
        if is_japanese_or_cjk_token(piece):
            adj_score += jp_bonus
        if tid in corpus_counts:
            import math
            adj_score += 0.5 * math.log1p(corpus_counts[tid])

        if is_pure_allowed_token(piece):
            allowed_candidates.append((adj_score, tid))
        else:
            fallback_candidates.append((adj_score, tid))

    allowed_candidates.sort(key=lambda x: (-x[0], x[1]))
    fallback_candidates.sort(key=lambda x: (-x[0], x[1]))

    need = target_vocab_size - len(must_keep)
    if need < 0:
        raise ValueError(f"must_keep ({len(must_keep)}) exceeds target_vocab_size ({target_vocab_size})")

    chosen = [tid for _, tid in allowed_candidates[:need]]
    if len(chosen) < need:
        rem = need - len(chosen)
        chosen.extend(tid for _, tid in fallback_candidates[:rem])

    # Keep IDs 0..607 in exact original order; sort remaining IDs in original score/ID order
    rest = sorted(set(must_keep.difference(range(FIXED_PREFIX_END))) | set(chosen))
    keep_ids = list(range(FIXED_PREFIX_END)) + rest
    assert len(keep_ids) == target_vocab_size, f"Expected {target_vocab_size}, got {len(keep_ids)}"
    return keep_ids


def build_pruned_tokenizer_json(tok_json: dict, keep_ids: list[int]) -> dict:
    pruned = json.loads(json.dumps(tok_json))
    orig_vocab = tok_json["model"]["vocab"]
    pruned["model"]["vocab"] = [orig_vocab[i] for i in keep_ids]
    # added_tokens are all in 0..351, whose IDs are unchanged!
    return pruned


def evaluate_fertility(orig_tok: Tokenizer, pruned_tok: Tokenizer) -> None:
    print("\n=== Token fertility comparison (original 196K vs pruned) ===")
    total_orig = 0
    total_pruned = 0
    for name, text in BENCHMARK_SAMPLES.items():
        ids_o = orig_tok.encode(text, add_special_tokens=False).ids
        ids_p = pruned_tok.encode(text, add_special_tokens=False).ids
        dec_p = pruned_tok.decode(ids_p, skip_special_tokens=False)
        ratio = len(ids_p) / max(1, len(ids_o))
        roundtrip_ok = (dec_p == text)
        total_orig += len(ids_o)
        total_pruned += len(ids_p)
        print(
            f"  {name:18s}: {len(ids_o):4d} -> {len(ids_p):4d} tokens "
            f"({ratio:.3f}x, +{(ratio - 1) * 100:.1f}%) | roundtrip_ok={roundtrip_ok}"
        )
    overall = total_pruned / max(1, total_orig)
    print(f"  {'OVERALL':18s}: {total_orig:4d} -> {total_pruned:4d} tokens ({overall:.3f}x, +{(overall - 1) * 100:.1f}%)")


def prune_safetensors_weights(model_dir: Path, out_dir: Path, keep_ids: list[int]) -> None:
    import numpy as np
    from safetensors import safe_open
    from safetensors.numpy import save_file

    import mlx.core as mx

    out_dir.mkdir(parents=True, exist_ok=True)
    idx_file = model_dir / "model.safetensors.index.json"
    keep_mx = mx.array(keep_ids, dtype=mx.uint32)

    if idx_file.exists():
        index_data = json.loads(idx_file.read_text(encoding="utf-8"))
        weight_map: dict[str, str] = index_data["weight_map"]
        shards = sorted(set(weight_map.values()))
        total_size = 0

        for shard_name in shards:
            src = model_dir / shard_name
            dst = out_dir / shard_name
            tensors = mx.load(str(src))
            modified = False
            for k in list(tensors.keys()):
                if k in ("model.embed_tokens.weight", "lm_head.weight"):
                    orig_shape = tensors[k].shape
                    tensors[k] = tensors[k][keep_mx]
                    print(f"  Sliced {k}: {orig_shape} -> {tensors[k].shape} ({tensors[k].dtype})")
                    modified = True
            if modified:
                mx.save_safetensors(str(dst), tensors)
            else:
                # Hardlink or copy untouched shards to avoid wasting disk space
                if dst.exists():
                    dst.unlink()
                try:
                    dst.hardlink_to(src)
                except OSError:
                    shutil.copy2(src, dst)
            total_size += dst.stat().st_size

        index_data.setdefault("metadata", {})["total_size"] = total_size
        (out_dir / "model.safetensors.index.json").write_text(
            json.dumps(index_data, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    else:
        src = model_dir / "model.safetensors"
        tensors = mx.load(str(src))
        for k in ("model.embed_tokens.weight", "lm_head.weight"):
            if k in tensors:
                orig_shape = tensors[k].shape
                tensors[k] = tensors[k][keep_mx]
                print(f"  Sliced {k}: {orig_shape} -> {tensors[k].shape}")
        mx.save_safetensors(str(out_dir / "model.safetensors"), tensors)


def main() -> None:
    ap = argparse.ArgumentParser(description="Prune vocabulary of llm-jp-4.1-8b-thinking")
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_META_DIR, help="Source model/meta dir")
    ap.add_argument("--out-dir", type=Path, default=None, help="Output pruned model dir")
    ap.add_argument("--target-vocab", type=int, default=65536, help="Target vocab size (multiple of 128, e.g. 49152 or 65536)")
    ap.add_argument("--jp-bonus", type=float, default=1.2, help="Log-prob bonus for Japanese/CJK tokens")
    ap.add_argument("--corpus", type=Path, nargs="*", default=[], help="Optional text files to boost token scores")
    ap.add_argument("--eagle3-t2d", type=Path, default=None, help="Path to EAGLE-3 model.safetensors to preserve all 48K t2d tokens")
    ap.add_argument("--dry-run", action="store_true", help="Only analyze tokenizer & fertility without writing weights")
    args = ap.parse_args()

    tok_path = args.model_dir / "tokenizer.json"
    tok_json = json.loads(tok_path.read_text(encoding="utf-8"))
    orig_vocab_size = len(tok_json["model"]["vocab"])
    print(f"Source vocab size: {orig_vocab_size:,} -> Target vocab size: {args.target_vocab:,}")

    keep_ids = select_keep_ids(
        tok_json,
        target_vocab_size=args.target_vocab,
        jp_bonus=args.jp_bonus,
        corpus_paths=args.corpus,
        eagle3_safetensors=args.eagle3_t2d,
    )
    pruned_tok_json = build_pruned_tokenizer_json(tok_json, keep_ids)

    orig_tok = Tokenizer.from_str(json.dumps(tok_json))
    pruned_tok = Tokenizer.from_str(json.dumps(pruned_tok_json))

    # Parameter & memory savings estimate
    hidden_size = 4096
    orig_emb_params = orig_vocab_size * hidden_size * 2  # embed_tokens + lm_head (untied)
    new_emb_params = args.target_vocab * hidden_size * 2
    saved_params = orig_emb_params - new_emb_params
    print(f"Embedding+LMHead params: {orig_emb_params / 1e9:.3f}B -> {new_emb_params / 1e9:.3f}B (saved {saved_params / 1e9:.3f}B)")
    print(f"Estimated size reduction: BF16 -{saved_params * 2 / 1e9:.2f} GB | 4bit -{saved_params * 0.55 / 1e9:.2f} GB | lm_head 6bit -{saved_params * 0.65 / 1e9:.2f} GB")

    evaluate_fertility(orig_tok, pruned_tok)

    if args.dry_run:
        print("\n[dry-run] Skipping weight slicing.")
        return

    if args.out_dir is None:
        args.out_dir = ROOT / "models" / f"llm-jp-4.1-8b-thinking-v{args.target_vocab // 1024}k"

    args.out_dir.mkdir(parents=True, exist_ok=True)
    # Copy auxiliary metadata files
    for fname in (
        "chat_template.jinja",
        "generation_config.json",
        "llmjp4_harmony.py",
        "llmjp4_tokenizer.py",
        "special_tokens_map.json",
        "tokenizer_config.json",
    ):
        src_f = args.model_dir / fname
        if src_f.exists():
            shutil.copy2(src_f, args.out_dir / fname)

    # Write updated config.json
    cfg_path = args.model_dir / "config.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        cfg["vocab_size"] = args.target_vocab
        (args.out_dir / "config.json").write_text(
            json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    # Write pruned tokenizer.json & keep_ids mapping
    (args.out_dir / "tokenizer.json").write_text(
        json.dumps(pruned_tok_json, ensure_ascii=False), encoding="utf-8"
    )
    (args.out_dir / "pruned_keep_ids.json").write_text(
        json.dumps({"orig_vocab_size": orig_vocab_size, "target_vocab_size": args.target_vocab, "keep_ids": keep_ids}),
        encoding="utf-8",
    )

    # Slice weights if present
    has_weights = (args.model_dir / "model.safetensors.index.json").exists() or (
        args.model_dir / "model.safetensors"
    ).exists()
    if has_weights and list(args.model_dir.glob("*.safetensors")):
        print("\nSlicing safetensors weights...")
        prune_safetensors_weights(args.model_dir, args.out_dir, keep_ids)
    else:
        print("\nNo .safetensors files found in --model-dir; wrote tokenizer/config only.")

    print(f"\nSaved pruned artifacts to {args.out_dir}")


if __name__ == "__main__":
    main()

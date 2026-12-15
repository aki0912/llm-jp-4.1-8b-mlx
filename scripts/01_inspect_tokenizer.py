#!/usr/bin/env python3
"""Download metadata/tokenizer files (excluding large weights) of llm-jp-4.1-8b-thinking,
inspect its architecture & custom tokenizer/Harmony format, and emit golden test vectors
for Rust/Swift parity verification.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

REPO_ID = "llm-jp/llm-jp-4.1-8b-thinking"
ROOT = Path(__file__).resolve().parent.parent
META_DIR = ROOT / "models" / "llm-jp-4.1-8b-thinking-meta"
GOLDEN_OUT = ROOT / "tests" / "golden_tokenizer_vectors.json"


def download_metadata() -> Path:
    META_DIR.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=REPO_ID,
        local_dir=str(META_DIR),
        ignore_patterns=["*.safetensors", "*.bin", "*.pt", "*.pth", "*.gguf"],
    )
    return META_DIR


def summarize_config(meta_dir: Path) -> dict[str, Any]:
    cfg_path = meta_dir / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    keys = [
        "architectures",
        "model_type",
        "vocab_size",
        "hidden_size",
        "intermediate_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "max_position_embeddings",
        "rope_theta",
        "rope_scaling",
        "tie_word_embeddings",
        "rms_norm_eps",
        "hidden_act",
        "bos_token_id",
        "eos_token_id",
        "pad_token_id",
    ]
    summary = {k: cfg.get(k) for k in keys if k in cfg}
    print("=== config.json summary ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return cfg


def inspect_files(meta_dir: Path) -> None:
    print("\n=== Downloaded metadata files ===")
    for p in sorted(meta_dir.rglob("*")):
        if p.is_file():
            rel = p.relative_to(meta_dir)
            size_kb = p.stat().st_size / 1024
            print(f"  {rel} ({size_kb:.1f} KiB)")


def generate_golden_vectors(meta_dir: Path) -> None:
    tok = AutoTokenizer.from_pretrained(str(meta_dir), trust_remote_code=True)
    print("\n=== Tokenizer class & properties ===")
    print("class:", type(tok))
    print("vocab_size:", tok.vocab_size, "len(tok):", len(tok))
    print("bos_token:", repr(tok.bos_token), tok.bos_token_id)
    print("eos_token:", repr(tok.eos_token), tok.eos_token_id)
    print("pad_token:", repr(tok.pad_token), tok.pad_token_id)
    print("unk_token:", repr(tok.unk_token), tok.unk_token_id)
    print("all_special_tokens (first 40):", tok.all_special_tokens[:40])

    sample_texts = [
        "こんにちは、世界！",
        "iPhone 12GBでローカルLLMを快適に動かす方法を教えてください。",
        "def fib(n: int) -> int:\n    return n if n <= 1 else fib(n - 1) + fib(n - 2)\n",
        "Hello, world! 123 + 456 = 579 🚀",
        "   leading and trailing spaces   \n\tタブと改行",
        "特殊な漢字：𠮟る、𠮷野家、鷗外",
    ]

    text_vectors = []
    for text in sample_texts:
        ids_no_special = tok.encode(text, add_special_tokens=False)
        ids_with_special = tok.encode(text, add_special_tokens=True)
        decoded = tok.decode(ids_no_special, skip_special_tokens=False)
        text_vectors.append(
            {
                "text": text,
                "ids_no_special": ids_no_special,
                "ids_with_special": ids_with_special,
                "decoded": decoded,
            }
        )

    chat_cases = [
        {
            "name": "simple_ja_default",
            "messages": [
                {"role": "user", "content": "東京の天気について短く教えて。"},
            ],
            "kwargs": {"add_generation_prompt": True},
        },
        {
            "name": "with_system_and_effort_low",
            "messages": [
                {"role": "system", "content": "あなたは簡潔に答える日本語アシスタントです。"},
                {"role": "user", "content": "17 * 23 は？"},
            ],
            "kwargs": {"add_generation_prompt": True, "reasoning_effort": "low"},
        },
        {
            "name": "multi_turn",
            "messages": [
                {"role": "user", "content": "日本の首都は？"},
                {"role": "assistant", "content": "日本の首都は東京です。"},
                {"role": "user", "content": "人口はどれくらい？"},
            ],
            "kwargs": {"add_generation_prompt": True},
        },
    ]

    chat_vectors = []
    for case in chat_cases:
        try:
            rendered = tok.apply_chat_template(
                case["messages"],
                tokenize=False,
                **case["kwargs"],
            )
            ids = tok.encode(rendered, add_special_tokens=False)
            chat_vectors.append(
                {
                    "name": case["name"],
                    "messages": case["messages"],
                    "kwargs": case["kwargs"],
                    "rendered": rendered,
                    "ids": ids,
                }
            )
        except Exception as e:
            chat_vectors.append(
                {
                    "name": case["name"],
                    "error": repr(e),
                }
            )

    # Also inspect special tokens map
    special_map = {}
    for st in tok.all_special_tokens:
        special_map[st] = tok.convert_tokens_to_ids(st)

    GOLDEN_OUT.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "repo_id": REPO_ID,
        "vocab_size": tok.vocab_size,
        "len_tokenizer": len(tok),
        "special_tokens": special_map,
        "text_vectors": text_vectors,
        "chat_vectors": chat_vectors,
    }
    GOLDEN_OUT.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"\nWrote golden vectors to {GOLDEN_OUT}")


def main() -> None:
    meta_dir = download_metadata()
    inspect_files(meta_dir)
    summarize_config(meta_dir)
    generate_golden_vectors(meta_dir)


if __name__ == "__main__":
    main()

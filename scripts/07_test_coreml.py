#!/usr/bin/env python3
"""Diagnose and benchmark Core ML 8B packages on Mac (load time, per-step latency,
compute unit behavior, and end-to-end token generation sanity check).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import coremltools as ct
import numpy as np
from tokenizers import Tokenizer


def test_single_components(base: Path) -> None:
    tests = [
        ("embeddings.mlpackage", ct.ComputeUnit.CPU_AND_NE),
        ("transformer_chunk_0.mlpackage", ct.ComputeUnit.CPU_AND_NE),
        ("transformer_chunk_0.mlpackage", ct.ComputeUnit.ALL),
        ("lm_head.mlpackage", ct.ComputeUnit.CPU_AND_NE),
        ("lm_head.mlpackage", ct.ComputeUnit.ALL),
    ]
    for name, cu in tests:
        t0 = time.perf_counter()
        print(f"\n--- Loading {name} ({cu}) ---", flush=True)
        try:
            m = ct.models.MLModel(str(base / name), compute_units=cu)
            print(f"Loaded in {time.perf_counter() - t0:.2f}s", flush=True)
            if "embeddings" in name:
                for step in range(3):
                    t2 = time.perf_counter()
                    out = m.predict({"input_ids": np.array([[10]], dtype=np.int32)})
                    shape = out["hidden_states"].shape
                    print(f"  step {step}: {(time.perf_counter() - t2) * 1000:.1f} ms | shape={shape}", flush=True)
            elif "chunk" in name:
                st = m.make_state()
                h = np.zeros((1, 1, 4096), dtype=np.float16)
                p = np.array([0], dtype=np.int32)
                mask = np.zeros((1, 1, 1, 2048), dtype=np.float16)
                for step in range(3):
                    t2 = time.perf_counter()
                    out = m.predict({"hidden_states": h, "position_ids": p, "causal_mask": mask}, state=st)
                    shape = out["out_hidden_states"].shape
                    print(f"  step {step}: {(time.perf_counter() - t2) * 1000:.1f} ms | shape={shape}", flush=True)
            elif "lm_head" in name:
                h = np.zeros((1, 1, 4096), dtype=np.float16)
                for step in range(3):
                    t2 = time.perf_counter()
                    out = m.predict({"hidden_states": h})
                    print(f"  step {step}: {(time.perf_counter() - t2) * 1000:.1f} ms | keys={list(out.keys())}", flush=True)
        except Exception as e:
            print(f"FAILED after {time.perf_counter() - t0:.2f}s: {e!r}", flush=True)


def test_end_to_end(base: Path, compute_unit_name: str, max_new: int) -> None:
    cu_map = {
        "cpu_and_ne": ct.ComputeUnit.CPU_AND_NE,
        "cpu_and_gpu": ct.ComputeUnit.CPU_AND_GPU,
        "all": ct.ComputeUnit.ALL,
    }
    cu = cu_map[compute_unit_name]
    manifest = json.loads((base / "coreml_manifest.json").read_text(encoding="utf-8"))
    tok = Tokenizer.from_file(str(base / "tokenizer.json"))

    print(f"\n=== End-to-End Core ML Test (compute_units={cu}) ===", flush=True)
    t0 = time.perf_counter()
    emb = ct.models.MLModel(str(base / "embeddings.mlpackage"), compute_units=cu)
    chunks = [
        ct.models.MLModel(str(base / f"transformer_chunk_{i}.mlpackage"), compute_units=cu)
        for i in range(manifest["num_chunks"])
    ]
    lm = ct.models.MLModel(str(base / "lm_head.mlpackage"), compute_units=cu)
    print(f"All 6 packages loaded in {time.perf_counter() - t0:.2f}s", flush=True)

    prompt = (
        "<|start|>system<|message|>You are LLM-jp-4, a large language model trained by LLM-jp.\n"
        "Knowledge cutoff: 2025-12\nCurrent date: 2026-12-15\n\nReasoning: low\n\n"
        "# Valid channels: analysis, commentary, final. Channel must be included for every message.<|end|>"
        "<|start|>user<|message|>17 × 23 は？<|end|>"
        "<|start|>assistant<|channel|>analysis<|message|><|end|><|start|>assistant<|channel|>final<|message|>"
    )
    ids = tok.encode(prompt, add_special_tokens=False).ids
    print(f"Prompt tokens: {len(ids)}", flush=True)

    states = [c.make_state() for c in chunks]
    max_seq = manifest["max_seq_len"]

    def run_hidden(tid: int, pos: int) -> np.ndarray:
        mask = np.full((1, 1, 1, max_seq), -65504.0, dtype=np.float16)
        mask[0, 0, 0, : pos + 1] = 0.0
        h = emb.predict({"input_ids": np.array([[tid]], dtype=np.int32)})["hidden_states"].astype(np.float16)
        p = np.array([pos], dtype=np.int32)
        for c, st in zip(chunks, states):
            h = c.predict({"hidden_states": h, "position_ids": p, "causal_mask": mask}, state=st)["out_hidden_states"].astype(np.float16)
        return h

    def sample_argmax(h: np.ndarray) -> int:
        out = lm.predict({"hidden_states": h})
        logits = np.concatenate([out[f"logits_{i}"].reshape(-1) for i in range(manifest["lm_splits"])])
        return int(np.argmax(logits))

    t_prefill = time.perf_counter()
    last_h = None
    for pos, tid in enumerate(ids):
        last_h = run_hidden(tid, pos)
    prefill_sec = time.perf_counter() - t_prefill
    print(f"Prefill {len(ids)} tokens in {prefill_sec:.2f}s ({len(ids)/prefill_sec:.2f} tok/s)", flush=True)

    gen = []
    pos = len(ids)
    next_id = sample_argmax(last_h)
    t_dec = time.perf_counter()
    for _ in range(max_new):
        gen.append(next_id)
        if next_id in (2, 11, 13):
            break
        h = run_hidden(next_id, pos)
        pos += 1
        next_id = sample_argmax(h)
    dec_sec = time.perf_counter() - t_dec
    print(f"Decoded {len(gen)} tokens in {dec_sec:.2f}s ({len(gen)/max(dec_sec, 1e-4):.2f} tok/s)", flush=True)
    print("Generated IDs:", gen, flush=True)
    print("Decoded text:", repr(tok.decode(gen, skip_special_tokens=False)), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=Path("artifacts/llm-jp-4.1-8b-thinking-v64k-coreml-ane"))
    ap.add_argument("--e2e", action="store_true")
    ap.add_argument("--cu", choices=["cpu_and_ne", "cpu_and_gpu", "all"], default="cpu_and_ne")
    ap.add_argument("--max-new", type=int, default=20)
    args = ap.parse_args()

    if args.e2e:
        test_end_to_end(args.dir, args.cu, args.max_new)
    else:
        test_single_components(args.dir)


if __name__ == "__main__":
    main()

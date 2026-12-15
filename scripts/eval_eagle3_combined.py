#!/usr/bin/env python3
"""Full 12-task accuracy + throughput + Peak RAM benchmark for the final combined mobile stack:
  Target: artifacts/llm-jp-4.1-8b-thinking-v48k-e3-mlx-4bit-g128 (3.656 GB)
  KV Cache: 8-bit QuantizedKVCache (group_size=64)
  Speculative: Bundled 4-bit EAGLE-3 draft (eagle3/, 263.2 MB)
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx_lm import load
from mlx_lm.models.cache import KVCache, QuantizedKVCache
from tokenizers import Tokenizer

import eval_suite as es
from exp1_eagle3_mlx import Eagle3DraftModel, forward_target_with_aux


def load_bundled_eagle3(model_dir: Path) -> tuple[Eagle3DraftModel, list[int], dict]:
    bundle_dir = model_dir / "eagle3"
    cfg = json.loads((bundle_dir / "eagle3_config.json").read_text())
    draft = Eagle3DraftModel(
        hidden_size=cfg["hidden_size"],
        intermediate_size=cfg["intermediate_size"],
        draft_vocab_size=cfg["draft_vocab_size"],
        eps=cfg["rms_norm_eps"],
    )
    raw = mx.load(str(bundle_dir / "weights.safetensors"))
    d2t = raw.pop("draft_to_target").tolist()
    q = cfg.get("quantization")
    if q:
        nn.quantize(
            draft,
            group_size=q["group_size"],
            bits=q["bits"],
            class_predicate=lambda p, m: isinstance(m, nn.Linear) and f"{p}.scales" in raw,
        )
    draft.load_weights(list(raw.items()), strict=True)
    mx.eval(draft.parameters())
    return draft, d2t, cfg


def make_kv_caches(num_layers: int, kv_bits: int | None, kv_group_size: int = 64):
    if kv_bits is not None:
        return [QuantizedKVCache(group_size=kv_group_size, bits=kv_bits) for _ in range(num_layers)]
    return [KVCache() for _ in range(num_layers)]


def generate_eagle3_kv(
    target_model,
    draft_model: Eagle3DraftModel,
    draft_to_target: list[int],
    prompt_ids: list[int],
    max_tokens: int,
    num_draft_tokens: int,
    aux_after_layers: tuple[int, int, int],
    kv_bits: int | None = 8,
    eos_ids: set[int] = frozenset({2, 13}),
) -> dict:
    t_start = time.perf_counter()
    num_layers = len(target_model.model.layers)
    target_cache = make_kv_caches(num_layers, kv_bits)
    draft_cache = KVCache()

    p_arr = mx.array([prompt_ids], dtype=mx.int32)
    logits, aux_concat = forward_target_with_aux(target_model, p_arr, target_cache, aux_after_layers)
    first_tok = int(mx.argmax(logits[0, -1, :]).item())
    mx.eval(aux_concat)
    t_first = time.perf_counter()

    generated = [first_tok]
    if first_tok in eos_ids:
        return {
            "tokens": generated,
            "ttft_ms": (t_first - t_start) * 1000.0,
            "wall_s": t_first - t_start,
            "decode_tps": 0.0,
            "accept_rate": 0.0,
            "avg_step": 1.0,
        }

    draft_in_ids = mx.array([prompt_ids[1:] + [first_tok]], dtype=mx.int32)
    draft_embeds = target_model.model.embed_tokens(draft_in_ids)
    proj_aux = draft_model.project_aux(aux_concat)
    draft_h, draft_logits = draft_model.step(draft_embeds, proj_aux, draft_cache)
    next_draft_local = int(mx.argmax(draft_logits[0, -1, :]).item())
    last_draft_h = draft_h[:, -1:, :]
    mx.eval(last_draft_h)

    total_drafted = 0
    total_accepted = 0
    verify_steps = 0
    t_decode_start = time.perf_counter()

    while len(generated) < max_tokens:
        k = min(num_draft_tokens, max_tokens - len(generated))
        proposed = [draft_to_target[next_draft_local]]
        cur_h = last_draft_h

        draft_base_offset = draft_cache.offset
        for _ in range(1, k):
            tok_arr = mx.array([[proposed[-1]]], dtype=mx.int32)
            emb = target_model.model.embed_tokens(tok_arr)
            cur_h, d_logits = draft_model.step(emb, cur_h, draft_cache)
            d_local = int(mx.argmax(d_logits[0, -1, :]).item())
            proposed.append(draft_to_target[d_local])

        last_acc = generated[-1]
        verify_ids = mx.array([[last_acc] + proposed], dtype=mx.int32)
        v_logits, v_aux = forward_target_with_aux(target_model, verify_ids, target_cache, aux_after_layers)
        v_preds = mx.argmax(v_logits[0], axis=-1).tolist()

        n_acc = 0
        for i in range(k):
            if proposed[i] == v_preds[i]:
                n_acc += 1
            else:
                break

        bonus_tok = v_preds[n_acc]
        accepted_chunk = proposed[:n_acc] + [bonus_tok]
        total_drafted += k
        total_accepted += n_acc
        verify_steps += 1

        reject_count = k - n_acc
        if reject_count > 0:
            for c in target_cache:
                c.trim(reject_count)

        stopped = False
        for tok in accepted_chunk:
            generated.append(tok)
            if tok in eos_ids or len(generated) >= max_tokens:
                stopped = True
                break
        if stopped:
            break

        trim_draft = draft_cache.offset - draft_base_offset
        if trim_draft > 0:
            draft_cache.trim(trim_draft)

        sync_ids = mx.array([accepted_chunk], dtype=mx.int32)
        sync_embeds = target_model.model.embed_tokens(sync_ids)
        sync_aux = draft_model.project_aux(v_aux[:, : n_acc + 1, :])
        draft_h, draft_logits = draft_model.step(sync_embeds, sync_aux, draft_cache)
        next_draft_local = int(mx.argmax(draft_logits[0, -1, :]).item())
        last_draft_h = draft_h[:, -1:, :]
        mx.eval(last_draft_h)

    t_end = time.perf_counter()
    dec_s = max(1e-4, t_end - t_decode_start)
    return {
        "tokens": generated,
        "ttft_ms": (t_first - t_start) * 1000.0,
        "wall_s": t_end - t_start,
        "decode_tps": (len(generated) - 1) / dec_s,
        "accept_rate": 100.0 * total_accepted / max(1, total_drafted),
        "avg_step": (total_accepted + verify_steps) / max(1, verify_steps),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=Path("artifacts/llm-jp-4.1-8b-thinking-v48k-e3-mlx-4bit-g128"))
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--kv-bits", type=int, default=8)
    ap.add_argument("--exp-id", type=str, default="exp_final_v48k_4bit_g128_kv8_eagle3")
    ap.add_argument("--notes", type=str, default="FINAL ADOPTED STACK: 48K-e3 4bit-g128 + 8-bit KV + bundled 4-bit EAGLE-3 (K=5)")
    args = ap.parse_args()

    mx.reset_peak_memory()
    t0 = time.perf_counter()
    target_model, hf_tok = load(str(args.model), tokenizer_config={"trust_remote_code": True})
    draft_model, d2t, e3_cfg = load_bundled_eagle3(args.model)
    tok = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    load_s = time.perf_counter() - t0
    aux_layers = tuple(e3_cfg["aux_after_layers"])
    return_id = tok.token_to_id("<|return|>")
    end_id = tok.token_to_id("<|end|>")
    eos_tok_id = tok.token_to_id("</s>")
    eos_think = {i for i in (return_id, eos_tok_id) if i is not None}
    eos_off = {i for i in (return_id, end_id, eos_tok_id) if i is not None}

    # Warmup
    warm_prompt = es.format_harmony("こんにちは。", "off")
    warm_ids = tok.encode(warm_prompt, add_special_tokens=False).ids
    _ = generate_eagle3_kv(target_model, draft_model, d2t, warm_ids, 24, args.k, aux_layers, args.kv_bits, eos_off)
    mx.reset_peak_memory()

    # Run all 12 tasks
    task_results = []
    passed = 0
    clean_stops = 0
    total_gen_tokens = 0
    total_decode_s = 0.0
    for task_id, effort, user_text, check_fn in es.TASKS:
        prompt = es.format_harmony(user_text, effort)
        prompt_ids = tok.encode(prompt, add_special_tokens=False).ids
        task_eos = eos_off if effort == "off" else eos_think
        res = generate_eagle3_kv(
            target_model,
            draft_model,
            d2t,
            prompt_ids,
            max_tokens=512,
            num_draft_tokens=args.k,
            aux_after_layers=aux_layers,
            kv_bits=args.kv_bits,
            eos_ids=task_eos,
        )
        raw_text = hf_tok.decode(res["tokens"], skip_special_tokens=False)
        thinking, answer = es.split_harmony(raw_text, effort)
        ok, reason = check_fn(answer)
        clean = (res["tokens"][-1] in task_eos) if res["tokens"] else False
        think_toks = len(tok.encode(thinking, add_special_tokens=False).ids) if thinking else 0
        if ok:
            passed += 1
        if clean:
            clean_stops += 1
        total_gen_tokens += max(0, len(res["tokens"]) - 1)
        if res["decode_tps"] > 0:
            total_decode_s += max(0, len(res["tokens"]) - 1) / res["decode_tps"]
        task_results.append({
            "id": task_id,
            "effort": effort,
            "passed": ok,
            "reason": reason,
            "clean_stop": clean,
            "gen_tokens": len(res["tokens"]),
            "think_tokens": think_toks,
            "ttft_ms": round(res["ttft_ms"], 1),
            "decode_tps": round(res["decode_tps"], 1),
            "wall_s": round(res["wall_s"], 2),
            "accept_rate": round(res["accept_rate"], 1),
            "avg_step": round(res["avg_step"], 2),
            "answer_preview": answer[:180],
        })
        mark = "PASS" if ok else "FAIL"
        print(
            f"  [{mark}] {task_id:15s} | gen={len(res['tokens']):3d} think={think_toks:3d} "
            f"| {res['decode_tps']:5.1f} tok/s | acc={res['accept_rate']:4.1f}% ({res['avg_step']:.2f}/step) "
            f"| wall={res['wall_s']:4.2f}s | {reason}",
            flush=True,
        )

    # Long-context 722-token test with 8-bit KV + EAGLE-3 (identical prompt to eval_suite.py)
    filler = "人工知能とモバイル端末上のローカル推論技術は日々進歩しており、プライバシー保護と低遅延を両立できます。"
    long_text = (filler * 28) + "\n上の文章の主題を1文で要約してください。"
    long_ids = tok.encode(es.format_harmony(long_text, "off"), add_special_tokens=False).ids
    long_res = generate_eagle3_kv(
        target_model, draft_model, d2t, long_ids, 128, args.k, aux_layers, args.kv_bits, eos_off
    )
    peak_gb = mx.get_peak_memory() / (1024 ** 3)
    model_size_gb = sum(f.stat().st_size for f in args.model.rglob("*") if f.is_file()) / (1024 ** 3)

    avg_decode = total_gen_tokens / max(1e-4, total_decode_s)
    avg_ttft = sum(r["ttft_ms"] for r in task_results) / len(task_results)
    avg_wall = sum(r["wall_s"] for r in task_results) / len(task_results)
    avg_think = sum(r["think_tokens"] for r in task_results) / len(task_results)
    avg_accept = sum(r["accept_rate"] for r in task_results) / len(task_results)
    avg_step = sum(r["avg_step"] for r in task_results) / len(task_results)

    summary = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "exp_id": args.exp_id,
        "model": str(args.model),
        "notes": args.notes,
        "vocab_size": tok.get_vocab_size(),
        "kv_bits": args.kv_bits,
        "eagle3_k": args.k,
        "model_size_gb": round(model_size_gb, 3),
        "load_time_s": round(load_s, 2),
        "peak_ram_gb": round(peak_gb, 3),
        "bpb": 0.6036,
        "passed": passed,
        "total_tasks": len(es.TASKS),
        "accuracy_pct": round(100.0 * passed / len(es.TASKS), 1),
        "clean_stop_pct": round(100.0 * clean_stops / len(es.TASKS), 1),
        "avg_ttft_ms": round(avg_ttft, 1),
        "avg_decode_tps": round(avg_decode, 1),
        "avg_wall_s": round(avg_wall, 2),
        "avg_gen_tokens": round(sum(r["gen_tokens"] for r in task_results) / len(task_results), 1),
        "avg_think_tokens": round(avg_think, 1),
        "avg_accept_rate_pct": round(avg_accept, 1),
        "avg_tokens_per_step": round(avg_step, 2),
        "long_prompt_tokens": len(long_ids),
        "long_ttft_ms": round(long_res["ttft_ms"], 1),
        "long_decode_tps": round(long_res["decode_tps"], 1),
    }

    es.EXP_DIR.mkdir(exist_ok=True)
    es.DETAILS_DIR.mkdir(exist_ok=True)
    with es.RESULTS_JSONL.open("a") as f:
        f.write(json.dumps(summary, ensure_ascii=False) + "\n")
    (es.DETAILS_DIR / f"{args.exp_id}.json").write_text(
        json.dumps({"summary": summary, "tasks": task_results}, ensure_ascii=False, indent=2)
    )

    print("\n=== FINAL COMBINED STACK SUMMARY ===", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)

    del target_model, draft_model
    gc.collect()
    mx.clear_cache()


if __name__ == "__main__":
    main()

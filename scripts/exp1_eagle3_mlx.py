#!/usr/bin/env python3
"""Exp 1: Lossless EAGLE-3 Speculative Decoding on MLX for llm-jp-4.1-8b-thinking
(supports both unpruned 196K and EAGLE-3-t2d-guided pruned 64K / 48K target models!).

Also supports quantizing the 1-layer EAGLE-3 draft model (490M -> ~260 MB at 4-bit)
and measuring acceptance rate, lossless parity against greedy target output, and wall-clock speedup.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Sequence

import mlx.core as mx
import mlx.nn as nn
from mlx_lm import load
from mlx_lm.models.base import create_attention_mask, scaled_dot_product_attention
from mlx_lm.models.cache import KVCache, make_prompt_cache
from tokenizers import Tokenizer

from eval_suite import TASKS, format_harmony, split_harmony


class Eagle3Attention(nn.Module):
    def __init__(self, hidden_size: int = 4096, n_heads: int = 32, n_kv_heads: int = 8, head_dim: int = 128, rope_theta: float = 500000.0):
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.scale = head_dim**-0.5

        # EAGLE-3 takes concat([norm(embed), norm(hidden)]) -> 2 * hidden_size
        self.q_proj = nn.Linear(hidden_size * 2, n_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size * 2, n_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size * 2, n_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * head_dim, hidden_size, bias=False)
        self.rope = nn.RoPE(head_dim, traditional=False, base=rope_theta)

    def __call__(self, x: mx.array, mask, cache: KVCache) -> mx.array:
        B, L, _ = x.shape
        q = self.q_proj(x).reshape(B, L, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.k_proj(x).reshape(B, L, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(B, L, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)

        q = self.rope(q, offset=cache.offset)
        k = self.rope(k, offset=cache.offset)
        k, v = cache.update_and_fetch(k, v)

        out = scaled_dot_product_attention(q, k, v, cache=cache, scale=self.scale, mask=mask)
        out = out.transpose(0, 2, 1, 3).reshape(B, L, -1)
        return self.o_proj(out)


class Eagle3MLP(nn.Module):
    def __init__(self, hidden_size: int = 4096, intermediate_size: int = 14336):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class Eagle3MidLayer(nn.Module):
    def __init__(self, hidden_size: int = 4096, intermediate_size: int = 14336, eps: float = 1e-6):
        super().__init__()
        self.input_layernorm = nn.RMSNorm(hidden_size, eps=eps)
        self.hidden_norm = nn.RMSNorm(hidden_size, eps=eps)
        self.self_attn = Eagle3Attention(hidden_size=hidden_size)
        self.post_attention_layernorm = nn.RMSNorm(hidden_size, eps=eps)
        self.mlp = Eagle3MLP(hidden_size=hidden_size, intermediate_size=intermediate_size)

    def __call__(self, inputs_embeds: mx.array, hidden_states: mx.array, mask, cache: KVCache) -> mx.array:
        residual = hidden_states
        e = self.input_layernorm(inputs_embeds)
        h = self.hidden_norm(hidden_states)
        x = mx.concatenate([e, h], axis=-1)
        h = residual + self.self_attn(x, mask=mask, cache=cache)
        h = h + self.mlp(self.post_attention_layernorm(h))
        return h


class Eagle3DraftModel(nn.Module):
    def __init__(self, hidden_size: int = 4096, intermediate_size: int = 14336, draft_vocab_size: int = 48000, eps: float = 1e-6):
        super().__init__()
        self.fc = nn.Linear(hidden_size * 3, hidden_size, bias=False)
        self.midlayer = Eagle3MidLayer(hidden_size=hidden_size, intermediate_size=intermediate_size, eps=eps)
        self.norm = nn.RMSNorm(hidden_size, eps=eps)
        self.lm_head = nn.Linear(hidden_size, draft_vocab_size, bias=False)

    def project_aux(self, aux_concat: mx.array) -> mx.array:
        return self.fc(aux_concat)

    def step(self, inputs_embeds: mx.array, hidden_states: mx.array, cache: KVCache) -> tuple[mx.array, mx.array]:
        mask = create_attention_mask(hidden_states, cache)
        h = self.midlayer(inputs_embeds, hidden_states, mask=mask, cache=cache)
        logits = self.lm_head(self.norm(h))
        return h, logits


def load_eagle3_draft(
    eagle_dir: Path,
    target_model_dir: Path,
    quant_bits: int | None = 4,
    group_size: int = 64,
    dtype=mx.float16,
) -> tuple[Eagle3DraftModel, list[int]]:
    cfg = json.loads((eagle_dir / "config.json").read_text(encoding="utf-8"))
    draft = Eagle3DraftModel(
        hidden_size=cfg["hidden_size"],
        intermediate_size=cfg["intermediate_size"],
        draft_vocab_size=cfg["draft_vocab_size"],
        eps=cfg.get("rms_norm_eps", 1e-6),
    )

    weights = mx.load(str(eagle_dir / "model.safetensors"))
    d2t = weights.pop("d2t")
    weights.pop("t2d", None)

    casted = {k: v.astype(dtype) for k, v in weights.items()}
    draft.load_weights(list(casted.items()), strict=True)

    if quant_bits is not None:
        nn.quantize(draft, group_size=group_size, bits=quant_bits)
    mx.eval(draft.parameters())

    # Build draft_id -> target_id lookup table (remapped if target vocab is pruned)
    orig_target_ids = (mx.arange(len(d2t), dtype=d2t.dtype) + d2t).tolist()
    keep_path = target_model_dir / "pruned_keep_ids.json"
    if not keep_path.exists():
        # Check parent / sibling pruned model if MLX export didn't copy pruned_keep_ids.json
        tok_cfg = json.loads((target_model_dir / "config.json").read_text(encoding="utf-8"))
        vsize = tok_cfg["vocab_size"]
        if vsize != 196608:
            cand = target_model_dir.parent.parent / "models" / f"llm-jp-4.1-8b-thinking-v{vsize // 1024}k-e3" / "pruned_keep_ids.json"
            if cand.exists():
                keep_path = cand

    if keep_path.exists():
        keep_ids = json.loads(keep_path.read_text(encoding="utf-8"))["keep_ids"]
        orig_to_new = {orig: new for new, orig in enumerate(keep_ids)}
        mapped = []
        missing = 0
        for oid in orig_target_ids:
            if oid in orig_to_new:
                mapped.append(orig_to_new[oid])
            else:
                mapped.append(0)
                missing += 1
        print(f"Remapped EAGLE-3 d2t to pruned target vocab ({len(keep_ids):,}): missing={missing}", flush=True)
        draft_to_target = mapped
    else:
        draft_to_target = orig_target_ids

    return draft, draft_to_target


def forward_target_with_aux(
    target_model,
    input_ids: mx.array,
    cache: list[KVCache],
    aux_after_layers: tuple[int, int, int],
) -> tuple[mx.array, mx.array]:
    """Runs Llama target model and captures 3 intermediate hidden states for EAGLE-3."""
    inner = target_model.model
    h = inner.embed_tokens(input_ids)
    mask = create_attention_mask(h, cache[0])
    aux_list = []
    for idx, (layer, c) in enumerate(zip(inner.layers, cache)):
        h = layer(h, mask, cache=c)
        if idx in aux_after_layers:
            aux_list.append(h)
    aux_concat = mx.concatenate(aux_list, axis=-1)
    logits = target_model.lm_head(inner.norm(h))
    return logits, aux_concat


def eagle3_generate_greedy(
    target_model,
    draft_model: Eagle3DraftModel,
    draft_to_target: list[int],
    prompt_ids: list[int],
    max_tokens: int = 256,
    num_draft_tokens: int = 3,
    aux_after_layers: tuple[int, int, int] = (1, 15, 28),
    eos_ids: set[int] = frozenset({2, 13}),
) -> dict:
    """Lossless greedy speculative decoding using EAGLE-3."""
    t_start = time.perf_counter()
    target_cache = make_prompt_cache(target_model)
    draft_cache = KVCache()

    # 1. Target prefill
    p_arr = mx.array([prompt_ids], dtype=mx.int32)
    logits, aux_concat = forward_target_with_aux(target_model, p_arr, target_cache, aux_after_layers)
    first_tok = int(mx.argmax(logits[0, -1, :]).item())
    mx.eval(aux_concat)
    t_first = time.perf_counter()

    generated = [first_tok]
    if first_tok in eos_ids:
        return {"tokens": generated, "ttft_ms": (t_first - t_start) * 1000.0, "decode_tps": 0.0, "accept_rate": 0.0, "avg_accept": 0.0}

    # 2. Draft prefill: inputs are shifted left by 1 (prompt[1:] + [first_tok]), paired with fc(aux_concat)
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
        # Propose K draft tokens
        k = min(num_draft_tokens, max_tokens - len(generated))
        proposed = [draft_to_target[next_draft_local]]
        cur_h = last_draft_h

        # Roll back draft_cache after speculation? We track offset cleanly!
        draft_base_offset = draft_cache.offset
        for step_i in range(1, k):
            tok_arr = mx.array([[proposed[-1]]], dtype=mx.int32)
            emb = target_model.model.embed_tokens(tok_arr)
            cur_h, d_logits = draft_model.step(emb, cur_h, draft_cache)
            d_local = int(mx.argmax(d_logits[0, -1, :]).item())
            proposed.append(draft_to_target[d_local])

        # Target verifies [last_accepted, d1, ..., dk] in ONE forward pass (length k + 1)
        last_acc = generated[-1]
        verify_ids = mx.array([[last_acc] + proposed], dtype=mx.int32)
        v_logits, v_aux = forward_target_with_aux(target_model, verify_ids, target_cache, aux_after_layers)
        v_preds = mx.argmax(v_logits[0], axis=-1).tolist()  # length k + 1

        # Greedy verification: exact mathematical match with target model!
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

        # Trim rejected tokens from target KV cache
        # We appended (k + 1) tokens to target_cache, and want to keep (n_acc + 1) tokens:
        # Wait: target_cache had `last_acc` NOT yet in cache; now it has [last_acc, d1..d_{n_acc}] = (n_acc + 1) valid tokens,
        # and `bonus_tok` will be fed on the NEXT verification step!
        reject_count = k - n_acc
        if reject_count > 0:
            for c in target_cache:
                c.trim(reject_count)

        # Check EOS inside accepted_chunk
        stopped = False
        for tok in accepted_chunk:
            generated.append(tok)
            if tok in eos_ids or len(generated) >= max_tokens:
                stopped = True
                break
        if stopped:
            break

        # Synchronize draft_cache back to draft_base_offset and feed the (n_acc + 1) newly verified pairs:
        # Target aux at verify positions 0..n_acc correspond to [last_acc, d1..d_{n_acc}],
        # whose next tokens are accepted_chunk = [d1..d_{n_acc}, bonus_tok]!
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
        "ttft_ms": round((t_first - t_start) * 1000.0, 1),
        "decode_tps": round((len(generated) - 1) / dec_s, 1),
        "total_tokens": len(generated),
        "verify_steps": verify_steps,
        "accept_rate": round(100.0 * total_accepted / max(1, total_drafted), 1),
        "avg_tokens_per_step": round((total_accepted + verify_steps) / max(1, verify_steps), 2),
    }


def target_generate_greedy(target_model, prompt_ids: list[int], max_tokens: int = 256, eos_ids: set[int] = frozenset({2, 13})) -> dict:
    t_start = time.perf_counter()
    cache = make_prompt_cache(target_model)
    p_arr = mx.array([prompt_ids], dtype=mx.int32)
    logits = target_model(p_arr, cache=cache)
    tok = int(mx.argmax(logits[0, -1, :]).item())
    t_first = time.perf_counter()
    generated = [tok]
    t_dec = time.perf_counter()
    while len(generated) < max_tokens and tok not in eos_ids:
        logits = target_model(mx.array([[tok]], dtype=mx.int32), cache=cache)
        tok = int(mx.argmax(logits[0, -1, :]).item())
        generated.append(tok)
    dec_s = max(1e-4, time.perf_counter() - t_dec)
    return {
        "tokens": generated,
        "ttft_ms": round((t_first - t_start) * 1000.0, 1),
        "decode_tps": round((len(generated) - 1) / dec_s, 1),
        "total_tokens": len(generated),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Test EAGLE-3 speculative decoding on MLX")
    ap.add_argument("--target", type=Path, required=True)
    ap.add_argument("--eagle", type=Path, default=Path("models/llm-jp-4.1-8b-thinking-eagle3"))
    ap.add_argument("--draft-bits", type=int, default=4, help="Quant bits for EAGLE-3 draft (0 for fp16)")
    ap.add_argument("--k", type=int, default=3, help="Num draft tokens per step")
    ap.add_argument("--probe-layers", action="store_true", help="Auto-probe (1,15,28) vs (2,16,29) aux layer indexing")
    args = ap.parse_args()

    print(f"Loading target: {args.target}", flush=True)
    target_model, _ = load(str(args.target), tokenizer_config={"trust_remote_code": True})
    raw_tok = Tokenizer.from_file(str(args.target / "tokenizer.json"))

    qbits = None if args.draft_bits == 0 else args.draft_bits
    print(f"Loading EAGLE-3 draft (bits={qbits}): {args.eagle}", flush=True)
    draft_model, d2t_map = load_eagle3_draft(args.eagle, args.target, quant_bits=qbits)

    probe_prompt = format_harmony("二次方程式 x^2 - 7x + 12 = 0 の解をすべて求めてください。", "low")
    probe_ids = raw_tok.encode(probe_prompt, add_special_tokens=False).ids

    base_res = target_generate_greedy(target_model, probe_ids, max_tokens=160)
    print(f"\n[Baseline Target Only] {base_res['decode_tps']} tok/s | {base_res['total_tokens']} tok", flush=True)

    candidates = [(1, 15, 28), (2, 16, 29)] if args.probe_layers else [(2, 16, 29)]
    best_layers = candidates[0]
    best_acc = -1.0
    for layers in candidates:
        res = eagle3_generate_greedy(
            target_model, draft_model, d2t_map, probe_ids,
            max_tokens=160, num_draft_tokens=args.k, aux_after_layers=layers,
        )
        exact = (res["tokens"] == base_res["tokens"])
        speedup = res["decode_tps"] / max(0.1, base_res["decode_tps"])
        print(
            f"[EAGLE-3 aux_after={layers} k={args.k}] {res['decode_tps']} tok/s ({speedup:.2f}x) | "
            f"accept={res['accept_rate']}% ({res['avg_tokens_per_step']} tok/step) | lossless_exact={exact}",
            flush=True,
        )
        if res["accept_rate"] > best_acc:
            best_acc = res["accept_rate"]
            best_layers = layers

    # Benchmark across multiple tasks & K values with best_layers
    print(f"\n=== Multi-Task EAGLE-3 Benchmark (aux_after={best_layers}, draft_bits={qbits}) ===", flush=True)
    subset = TASKS[:6] + [TASKS[7], TASKS[10]]  # 8 representative tasks (Math, STEM, JSON, Python)
    for k_val in [3, 4, 5]:
        base_tps_list, eagle_tps_list, acc_list, tok_step_list = [], [], [], []
        exact_all = True
        mx.reset_peak_memory()
        for name, effort, prompt_txt, _ in subset:
            p = format_harmony(prompt_txt, effort)
            pids = raw_tok.encode(p, add_special_tokens=False).ids
            b = target_generate_greedy(target_model, pids, max_tokens=200)
            e = eagle3_generate_greedy(
                target_model, draft_model, d2t_map, pids,
                max_tokens=200, num_draft_tokens=k_val, aux_after_layers=best_layers,
            )
            if b["tokens"] != e["tokens"]:
                exact_all = False
            base_tps_list.append(b["decode_tps"])
            eagle_tps_list.append(e["decode_tps"])
            acc_list.append(e["accept_rate"])
            tok_step_list.append(e["avg_tokens_per_step"])
        avg_b = sum(base_tps_list) / len(base_tps_list)
        avg_e = sum(eagle_tps_list) / len(eagle_tps_list)
        avg_acc = sum(acc_list) / len(acc_list)
        avg_step = sum(tok_step_list) / len(tok_step_list)
        peak_gb = mx.get_peak_memory() / 1e9
        print(
            f"  K={k_val}: Baseline={avg_b:.1f} tok/s -> EAGLE-3={avg_e:.1f} tok/s ({avg_e/avg_b:.2f}x) | "
            f"Accept={avg_acc:.1f}% ({avg_step:.2f} tok/step) | ExactMatch={exact_all} | PeakRAM={peak_gb:.2f} GB",
            flush=True,
        )


if __name__ == "__main__":
    main()

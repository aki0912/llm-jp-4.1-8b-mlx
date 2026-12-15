#!/usr/bin/env python3
"""Convert a (vocab-pruned) llm-jp-4.1-8b-thinking Llama model into an ANE-optimized
Core ML package suite using iOS 18+ Stateful KV Cache (MLState) and 4-bit LUT Palettization.

Architecture split for Apple Neural Engine (ANE):
  1. embeddings.mlpackage          : Token IDs -> hidden_states [1, seq, hidden]
  2. transformer_chunk_{i}.mlpackage : Stateful KV-cache chunk (MLState) with 4-bit LUT weights
  3. lm_head.mlpackage             : Final RMSNorm + chunked lm_head -> logits (4-bit/6-bit LUT)

Note: Requires optional dependencies installed via:
  uv sync --python 3.12 --extra coreml
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import shutil
from pathlib import Path
from typing import List, Tuple

ROOT = Path(__file__).resolve().parent.parent


def require_coreml_deps():
    try:
        import coremltools as ct
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
    except ImportError as e:
        raise SystemExit(
            f"Missing CoreML conversion dependencies ({e}). Install with:\n"
            "  uv sync --python 3.12 --extra coreml"
        )
    return ct, torch, nn, F


def build_coreml_modules(ct, torch, nn, F):
    class RMSNorm(nn.Module):
        def __init__(self, weight: torch.Tensor, eps: float):
            super().__init__()
            self.weight = nn.Parameter(weight.float(), requires_grad=False)
            self.eps = eps

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            var = x.pow(2).mean(dim=-1, keepdim=True)
            return x * torch.rsqrt(var + self.eps) * self.weight

    class EmbeddingModule(nn.Module):
        def __init__(self, weight: torch.Tensor):
            super().__init__()
            self.emb = nn.Embedding.from_pretrained(weight.float(), freeze=True)

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            return self.emb(input_ids)

    class ChunkedLMHeadModule(nn.Module):
        """Splits vocab_size (e.g., 65536 = 16384 * 4) into ANE-friendly linear heads."""

        def __init__(self, norm_weight: torch.Tensor, lm_weight: torch.Tensor, eps: float, num_splits: int = 4):
            super().__init__()
            self.norm = RMSNorm(norm_weight, eps)
            vocab, hidden = lm_weight.shape
            assert vocab % num_splits == 0, f"vocab_size ({vocab}) must be divisible by num_splits ({num_splits})"
            chunk = vocab // num_splits
            self.heads = nn.ModuleList()
            for i in range(num_splits):
                lin = nn.Linear(hidden, chunk, bias=False)
                lin.weight = nn.Parameter(lm_weight[i * chunk : (i + 1) * chunk].float(), requires_grad=False)
                self.heads.append(lin)

        def forward(self, hidden_states: torch.Tensor) -> Tuple[torch.Tensor, ...]:
            x = self.norm(hidden_states)
            # Return tuple of logit slices so ANE never allocates a giant single output tensor
            return tuple(head(x) for head in self.heads)

    class StatefulLlamaChunk(nn.Module):
        """A contiguous chunk of Llama decoder layers with internal stateful KV cache buffers
        compatible with Core ML MLState (iOS 18+).
        """

        def __init__(
            self,
            layers_weights: List[dict],
            hidden_size: int,
            num_heads: int,
            num_kv_heads: int,
            head_dim: int,
            rms_eps: float,
            max_seq_len: int,
            rope_theta: float,
        ):
            super().__init__()
            self.num_layers = len(layers_weights)
            self.hidden_size = hidden_size
            self.num_heads = num_heads
            self.num_kv_heads = num_kv_heads
            self.head_dim = head_dim
            self.n_rep = num_heads // num_kv_heads
            self.max_seq_len = max_seq_len

            self.input_norms = nn.ModuleList()
            self.post_norms = nn.ModuleList()
            self.q_projs = nn.ModuleList()
            self.k_projs = nn.ModuleList()
            self.v_projs = nn.ModuleList()
            self.o_projs = nn.ModuleList()
            self.gate_projs = nn.ModuleList()
            self.up_projs = nn.ModuleList()
            self.down_projs = nn.ModuleList()

            for lw in layers_weights:
                self.input_norms.append(RMSNorm(lw["input_layernorm"], rms_eps))
                self.post_norms.append(RMSNorm(lw["post_attention_layernorm"], rms_eps))
                for mod_list, key in [
                    (self.q_projs, "q_proj"),
                    (self.k_projs, "k_proj"),
                    (self.v_projs, "v_proj"),
                    (self.o_projs, "o_proj"),
                    (self.gate_projs, "gate_proj"),
                    (self.up_projs, "up_proj"),
                    (self.down_projs, "down_proj"),
                ]:
                    w = lw[key].float()
                    lin = nn.Linear(w.shape[1], w.shape[0], bias=False)
                    lin.weight = nn.Parameter(w, requires_grad=False)
                    mod_list.append(lin)

            # Precompute RoPE tables [max_seq_len, head_dim]
            inv_freq = 1.0 / (rope_theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
            t = torch.arange(max_seq_len, dtype=torch.float32)
            freqs = torch.outer(t, inv_freq)
            emb = torch.cat((freqs, freqs), dim=-1)
            self.register_buffer("cos_table", emb.cos())
            self.register_buffer("sin_table", emb.sin())

            # Registered stateful KV cache buffers: [num_layers, num_kv_heads, max_seq_len, head_dim]
            self.register_buffer(
                "key_cache",
                torch.zeros(self.num_layers, num_kv_heads, max_seq_len, head_dim, dtype=torch.float16),
            )
            self.register_buffer(
                "value_cache",
                torch.zeros(self.num_layers, num_kv_heads, max_seq_len, head_dim, dtype=torch.float16),
            )

        @staticmethod
        def rotate_half(x: torch.Tensor) -> torch.Tensor:
            d = x.shape[-1] // 2
            return torch.cat((-x[..., d:], x[..., :d]), dim=-1)

        def forward(
            self,
            hidden_states: torch.Tensor,  # [1, 1, hidden] (decode) or [1, S, hidden]
            position_ids: torch.Tensor,   # [1] (start pos)
            causal_mask: torch.Tensor,    # [1, 1, S, max_seq_len]
        ) -> torch.Tensor:
            bsz, seq_len, _ = hidden_states.shape
            pos = position_ids[0]
            positions = pos + torch.arange(seq_len, dtype=position_ids.dtype, device=position_ids.device)
            cos = self.cos_table[positions].unsqueeze(0).unsqueeze(0)  # [1, 1, S, D]
            sin = self.sin_table[positions].unsqueeze(0).unsqueeze(0)

            x = hidden_states
            for idx in range(self.num_layers):
                residual = x
                h = self.input_norms[idx](x)

                q = self.q_projs[idx](h).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
                k = self.k_projs[idx](h).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
                v = self.v_projs[idx](h).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

                q = (q * cos) + (self.rotate_half(q) * sin)
                k = (k * cos) + (self.rotate_half(k) * sin)

                # Update stateful KV cache in-place
                self.key_cache[idx, :, pos : pos + seq_len, :] = k[0].to(torch.float16)
                self.value_cache[idx, :, pos : pos + seq_len, :] = v[0].to(torch.float16)

                full_k = self.key_cache[idx].unsqueeze(0).to(q.dtype)
                full_v = self.value_cache[idx].unsqueeze(0).to(q.dtype)

                if self.n_rep > 1:
                    full_k = full_k.repeat_interleave(self.n_rep, dim=1)
                    full_v = full_v.repeat_interleave(self.n_rep, dim=1)

                attn = torch.matmul(q, full_k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
                attn = attn + causal_mask
                attn = F.softmax(attn, dim=-1)
                out = torch.matmul(attn, full_v).transpose(1, 2).contiguous().view(bsz, seq_len, self.hidden_size)
                x = residual + self.o_projs[idx](out)

                # SwiGLU FFN
                residual = x
                h = self.post_norms[idx](x)
                ffn = self.down_projs[idx](F.silu(self.gate_projs[idx](h)) * self.up_projs[idx](h))
                x = residual + ffn

            return x

    return EmbeddingModule, ChunkedLMHeadModule, StatefulLlamaChunk


class LazySafetensorsLoader:
    """Loads tensors on-demand from sharded safetensors to keep peak RAM low during Core ML export."""

    def __init__(self, model_dir: Path):
        self.model_dir = model_dir
        idx_file = model_dir / "model.safetensors.index.json"
        if idx_file.exists():
            self.weight_map: dict[str, str] = json.loads(idx_file.read_text(encoding="utf-8"))["weight_map"]
        else:
            from safetensors import safe_open
            self.weight_map = {}
            for shard in sorted(model_dir.glob("*.safetensors")):
                with safe_open(str(shard), framework="pt", device="cpu") as f:
                    for k in f.keys():
                        self.weight_map[k] = shard.name

    def get(self, keys: List[str]) -> dict:
        from safetensors import safe_open

        by_shard: dict[str, List[str]] = {}
        for k in keys:
            shard = self.weight_map[k]
            by_shard.setdefault(shard, []).append(k)

        out = {}
        for shard, shard_keys in by_shard.items():
            with safe_open(str(self.model_dir / shard), framework="pt", device="cpu") as f:
                for k in shard_keys:
                    out[k] = f.get_tensor(k)
        return out


def compress_mlmodel(ct, mlmodel, nbits: int, method: str = "linear_int4", group_size: int = 32):
    if method == "linear_int4" and nbits == 4:
        op_config = ct.optimize.coreml.OpLinearQuantizerConfig(
            mode="linear_symmetric",
            dtype="int4",
            granularity="per_block",
            block_size=group_size,
            weight_threshold=512,
        )
        config = ct.optimize.coreml.OptimizationConfig(global_config=op_config)
        return ct.optimize.coreml.linear_quantize_weights(mlmodel, config=config)

    # Fallback / 6-bit / 8-bit or explicit LUT palettization
    mode = "uniform" if method == "uniform_lut" else "kmeans"
    op_config = ct.optimize.coreml.OpPalettizerConfig(
        mode=mode,
        nbits=nbits,
        granularity="per_grouped_channel",
        group_size=group_size,
        weight_threshold=512,
    )
    config = ct.optimize.coreml.OptimizationConfig(global_config=op_config)
    return ct.optimize.coreml.palettize_weights(mlmodel, config=config)


def main() -> None:
    ap = argparse.ArgumentParser(description="Export llm-jp-4.1 to Core ML (ANE + MLState + 4bit LUT)")
    ap.add_argument("--model-dir", type=Path, required=True, help="Pruned BF16/FP16 HuggingFace safetensors dir")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for .mlpackage suite")
    ap.add_argument("--max-seq-len", type=int, default=2048, help="Fixed KV cache context length (default: 2048)")
    ap.add_argument("--num-chunks", type=int, default=4, help="Number of transformer chunks (default: 4)")
    ap.add_argument("--lm-splits", type=int, default=4, help="LM head splits for ANE (default: 4)")
    ap.add_argument("--nbits", type=int, default=4, choices=[4, 6, 8], help="Bit-width for transformer")
    ap.add_argument("--lm-nbits", type=int, default=6, choices=[4, 6, 8], help="Bit-width for lm_head")
    ap.add_argument(
        "--method",
        choices=["linear_int4", "uniform_lut", "kmeans"],
        default="linear_int4",
        help="Compression method (linear_int4 is fastest and iOS 18+ ANE native; 6-bit uses uniform_lut/kmeans)",
    )
    args = ap.parse_args()

    ct, torch, nn, F = require_coreml_deps()
    EmbeddingModule, ChunkedLMHeadModule, StatefulLlamaChunk = build_coreml_modules(ct, torch, nn, F)

    cfg = json.loads((args.model_dir / "config.json").read_text(encoding="utf-8"))
    vocab_size = cfg["vocab_size"]
    hidden_size = cfg["hidden_size"]
    num_layers = cfg["num_hidden_layers"]
    num_heads = cfg["num_attention_heads"]
    num_kv_heads = cfg["num_key_value_heads"]
    head_dim = cfg.get("head_dim", hidden_size // num_heads)
    rms_eps = cfg.get("rms_norm_eps", 1e-6)
    rope_theta = cfg.get("rope_theta", 500000.0)

    if num_layers % args.num_chunks != 0:
        raise SystemExit(f"num_layers ({num_layers}) must be divisible by --num-chunks ({args.num_chunks})")
    if vocab_size % args.lm_splits != 0:
        raise SystemExit(f"vocab_size ({vocab_size}) must be divisible by --lm-splits ({args.lm_splits})")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Initializing lazy safetensors loader from {args.model_dir} (vocab={vocab_size}, layers={num_layers})...")
    loader = LazySafetensorsLoader(args.model_dir)

    # 1. Embeddings
    print("Exporting embeddings.mlpackage ...")
    emb_w = loader.get(["model.embed_tokens.weight"])["model.embed_tokens.weight"]
    emb_mod = EmbeddingModule(emb_w).eval()
    traced_emb = torch.jit.trace(emb_mod, (torch.zeros((1, 1), dtype=torch.int32),))
    emb_ml = ct.convert(
        traced_emb,
        inputs=[ct.TensorType(name="input_ids", shape=(1, 1), dtype=int)],
        outputs=[ct.TensorType(name="hidden_states")],
        minimum_deployment_target=ct.target.iOS18,
        compute_precision=ct.precision.FLOAT16,
    )
    emb_ml = compress_mlmodel(ct, emb_ml, nbits=6, method="uniform_lut" if args.method == "linear_int4" else args.method, group_size=32)
    emb_ml.save(str(args.out_dir / "embeddings.mlpackage"))
    del emb_w, emb_mod, traced_emb, emb_ml
    gc.collect()

    # 2. Transformer chunks with MLState KV cache
    layers_per_chunk = num_layers // args.num_chunks
    for c in range(args.num_chunks):
        l_start = c * layers_per_chunk
        l_end = l_start + layers_per_chunk
        print(f"Exporting transformer_chunk_{c}.mlpackage (layers {l_start}..{l_end - 1}) ...")
        need_keys = []
        for idx in range(l_start, l_end):
            p = f"model.layers.{idx}"
            need_keys.extend([
                f"{p}.input_layernorm.weight",
                f"{p}.post_attention_layernorm.weight",
                f"{p}.self_attn.q_proj.weight",
                f"{p}.self_attn.k_proj.weight",
                f"{p}.self_attn.v_proj.weight",
                f"{p}.self_attn.o_proj.weight",
                f"{p}.mlp.gate_proj.weight",
                f"{p}.mlp.up_proj.weight",
                f"{p}.mlp.down_proj.weight",
            ])
        chunk_tensors = loader.get(need_keys)
        layer_list = []
        for idx in range(l_start, l_end):
            p = f"model.layers.{idx}"
            layer_list.append(
                {
                    "input_layernorm": chunk_tensors[f"{p}.input_layernorm.weight"],
                    "post_attention_layernorm": chunk_tensors[f"{p}.post_attention_layernorm.weight"],
                    "q_proj": chunk_tensors[f"{p}.self_attn.q_proj.weight"],
                    "k_proj": chunk_tensors[f"{p}.self_attn.k_proj.weight"],
                    "v_proj": chunk_tensors[f"{p}.self_attn.v_proj.weight"],
                    "o_proj": chunk_tensors[f"{p}.self_attn.o_proj.weight"],
                    "gate_proj": chunk_tensors[f"{p}.mlp.gate_proj.weight"],
                    "up_proj": chunk_tensors[f"{p}.mlp.up_proj.weight"],
                    "down_proj": chunk_tensors[f"{p}.mlp.down_proj.weight"],
                }
            )
        del chunk_tensors

        chunk_mod = StatefulLlamaChunk(
            layer_list,
            hidden_size=hidden_size,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            rms_eps=rms_eps,
            max_seq_len=args.max_seq_len,
            rope_theta=rope_theta,
        ).eval()

        ex_hidden = torch.zeros((1, 1, hidden_size), dtype=torch.float32)
        ex_pos = torch.zeros((1,), dtype=torch.int32)
        ex_mask = torch.zeros((1, 1, 1, args.max_seq_len), dtype=torch.float32)
        traced_chunk = torch.jit.trace(chunk_mod, (ex_hidden, ex_pos, ex_mask))

        states = [
            ct.StateType(
                wrapped_type=ct.TensorType(
                    shape=(layers_per_chunk, num_kv_heads, args.max_seq_len, head_dim),
                    dtype=ct.converters.mil.mil.types.fp16,
                ),
                name="key_cache",
            ),
            ct.StateType(
                wrapped_type=ct.TensorType(
                    shape=(layers_per_chunk, num_kv_heads, args.max_seq_len, head_dim),
                    dtype=ct.converters.mil.mil.types.fp16,
                ),
                name="value_cache",
            ),
        ]
        chunk_ml = ct.convert(
            traced_chunk,
            inputs=[
                ct.TensorType(name="hidden_states", shape=(1, 1, hidden_size), dtype=ct.converters.mil.mil.types.fp16),
                ct.TensorType(name="position_ids", shape=(1,), dtype=int),
                ct.TensorType(name="causal_mask", shape=(1, 1, 1, args.max_seq_len), dtype=ct.converters.mil.mil.types.fp16),
            ],
            outputs=[ct.TensorType(name="out_hidden_states")],
            states=states,
            minimum_deployment_target=ct.target.iOS18,
            compute_precision=ct.precision.FLOAT16,
        )
        chunk_ml = compress_mlmodel(ct, chunk_ml, nbits=args.nbits, method=args.method, group_size=32)
        chunk_ml.save(str(args.out_dir / f"transformer_chunk_{c}.mlpackage"))
        del layer_list, chunk_mod, traced_chunk, chunk_ml
        gc.collect()

    # 3. Chunked LM Head
    print(f"Exporting lm_head.mlpackage ({args.lm_splits} splits of {vocab_size // args.lm_splits}) ...")
    lm_tensors = loader.get(["model.norm.weight", "lm_head.weight"])
    lm_mod = ChunkedLMHeadModule(
        lm_tensors["model.norm.weight"],
        lm_tensors["lm_head.weight"],
        eps=rms_eps,
        num_splits=args.lm_splits,
    ).eval()
    del lm_tensors
    traced_lm = torch.jit.trace(lm_mod, (torch.zeros((1, 1, hidden_size), dtype=torch.float32),))
    lm_ml = ct.convert(
        traced_lm,
        inputs=[ct.TensorType(name="hidden_states", shape=(1, 1, hidden_size), dtype=ct.converters.mil.mil.types.fp16)],
        outputs=[ct.TensorType(name=f"logits_{i}") for i in range(args.lm_splits)],
        minimum_deployment_target=ct.target.iOS18,
        compute_precision=ct.precision.FLOAT16,
    )
    lm_method = "uniform_lut" if (args.method == "linear_int4" and args.lm_nbits != 4) else args.method
    lm_ml = compress_mlmodel(ct, lm_ml, nbits=args.lm_nbits, method=lm_method, group_size=32)
    lm_ml.save(str(args.out_dir / "lm_head.mlpackage"))
    del lm_mod, traced_lm, lm_ml
    gc.collect()

    # Copy tokenizer.json & emit manifest
    if (args.model_dir / "tokenizer.json").exists():
        shutil.copy2(args.model_dir / "tokenizer.json", args.out_dir / "tokenizer.json")

    total_bytes = sum(p.stat().st_size for p in args.out_dir.rglob("*") if p.is_file())
    manifest = {
        "backend": "coreml",
        "vocab_size": vocab_size,
        "hidden_size": hidden_size,
        "num_layers": num_layers,
        "num_chunks": args.num_chunks,
        "lm_splits": args.lm_splits,
        "max_seq_len": args.max_seq_len,
        "nbits": args.nbits,
        "lm_nbits": args.lm_nbits,
        "method": args.method,
        "total_size_bytes": total_bytes,
        "total_size_gb": round(total_bytes / (1024**3), 3),
        "eos_token_ids": [2, 13],
    }
    (args.out_dir / "coreml_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\n=== Core ML (ANE) Export Complete ===")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

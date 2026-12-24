# Copyright (c) 2025 The vLLM-Sim authors
# SPDX-License-Identifier: GPL-3.0-only
"""Model dimensions needed by the cost model, independent of vLLM objects."""
from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import Any

_8BIT_QUANT = ("fp8", "int8", "w8a8", "compressed-tensors", "fbgemm_fp8", "modelopt")
_4BIT_QUANT = ("awq", "gptq", "fp4", "nvfp4", "mxfp4", "int4", "bitsandbytes")
_DTYPE_BYTES = {
    "float32": 4, "float": 4, "float16": 2, "half": 2, "bfloat16": 2,
    "float8": 1, "fp8": 1, "int8": 1,
}


@dataclass(frozen=True)
class ModelSpec:
    hidden_size: int
    num_layers: int
    num_heads: int
    num_kv_heads: int
    head_size: int
    intermediate_size: int
    vocab_size: int
    dtype_bytes: int = 2          # activations and KV cache
    weight_bytes: float = 0       # 0 = same as dtype_bytes; 1 for FP8/INT8 weights
    max_model_len: int = 4096
    # MoE (0 = dense)
    num_experts: int = 0
    num_experts_per_tok: int = 0
    moe_intermediate_size: int = 0
    num_shared_experts: int = 0
    first_k_dense_replace: int = 0
    # Explicit per-layer MoE flags for interleaved models (Llama-4, Qwen
    # decoder_sparse_step / mlp_only_layers, DeepSeek moe_layer_freq). Empty =
    # every layer from first_k_dense_replace on is MoE.
    moe_layer_mask: tuple = ()
    # MLA (DeepSeek); kv_lora_rank > 0 means MLA
    q_lora_rank: int = 0
    kv_lora_rank: int = 0
    qk_nope_head_dim: int = 0
    qk_rope_head_dim: int = 0
    v_head_dim: int = 0
    tie_word_embeddings: bool = False

    def __post_init__(self):
        if not self.weight_bytes:
            object.__setattr__(self, "weight_bytes", self.dtype_bytes)

    @property
    def is_moe(self) -> bool:
        return self.num_experts > 0 and self.num_experts_per_tok > 0

    @property
    def is_mla(self) -> bool:
        return self.kv_lora_rank > 0

    @property
    def kv_bytes_per_token(self) -> int:
        """KV-cache bytes per token over all layers (unsharded)."""
        if self.is_mla:
            per_layer = self.kv_lora_rank + self.qk_rope_head_dim
        else:
            per_layer = 2 * self.num_kv_heads * self.head_size
        return per_layer * self.num_layers * self.dtype_bytes

    def attn_params_per_layer(self) -> int:
        return int(self.attn_params_per_rank(1))

    def num_params(self) -> int:
        """Approximate parameter count (weights only)."""
        layers = sum(self.layer_params_per_rank(i, tp=1) for i in range(self.num_layers))
        emb = (1 if self.tie_word_embeddings else 2) * self.vocab_size * self.hidden_size
        return int(layers + emb + self.hidden_size)  # + final norm

    def is_moe_layer(self, layer_idx: int) -> bool:
        if not self.is_moe:
            return False
        if self.moe_layer_mask:
            return bool(self.moe_layer_mask[layer_idx])
        return layer_idx >= self.first_k_dense_replace

    @property
    def num_moe_layers(self) -> int:
        return sum(self.is_moe_layer(i) for i in range(self.num_layers))

    @property
    def num_dense_layers(self) -> int:
        return self.num_layers - self.num_moe_layers

    def mla_absorbed_bytes_per_rank(self, tp: int) -> float:
        """vLLM keeps an activation-dtype copy of kv_b_proj split into W_UK^T
        and W_UV for the absorbed decode path (in addition to kv_b_proj itself,
        used by prefill). Per layer, per TP rank."""
        if not self.is_mla:
            return 0.0
        n = self.num_heads / tp
        return (n * self.qk_nope_head_dim * self.kv_lora_rank +
                n * self.kv_lora_rank * self.v_head_dim) * self.dtype_bytes

    # ---- per-rank sizes under tensor parallelism (as vLLM shards them) ----
    def kv_heads_per_rank(self, tp: int) -> int:
        """KV heads held by one TP rank; replicated when tp > num_kv_heads."""
        return max(1, self.num_kv_heads // tp)

    def attn_params_per_rank(self, tp: int) -> float:
        h = self.hidden_size
        if self.is_mla:
            n = self.num_heads / tp
            qk = self.qk_nope_head_dim + self.qk_rope_head_dim
            # q_a / kv_a down-projections and their norms are replicated.
            replicated = (h * self.q_lora_rank + self.q_lora_rank +
                          h * (self.kv_lora_rank + self.qk_rope_head_dim) +
                          self.kv_lora_rank)
            q_up = (self.q_lora_rank if self.q_lora_rank else h) * n * qk
            sharded = (q_up + self.kv_lora_rank * n * (self.qk_nope_head_dim + self.v_head_dim)
                       + n * self.v_head_dim * h)
            return replicated + sharded
        d = self.head_size
        q = self.num_heads / tp  # placement validation enforces divisibility
        return h * (q + 2 * self.kv_heads_per_rank(tp)) * d + q * d * h

    def experts_per_rank(self, ep: int) -> int:
        """Routed experts on the busiest EP rank (vLLM gives the remainder to
        the first ranks)."""
        return math.ceil(self.num_experts / ep)

    def ffn_params_per_rank(self, layer_idx: int, tp: int, ep: int = 1) -> float:
        """FFN weights on one rank. With ep > 1 (expert parallel, ep == tp)
        whole routed experts are spread over the ranks; shared experts and
        dense layers stay TP-sharded."""
        h = self.hidden_size
        if self.is_moe_layer(layer_idx):
            shared = 3 * h * self.moe_intermediate_size * self.num_shared_experts / tp
            if ep > 1:
                routed = 3 * h * self.moe_intermediate_size * self.experts_per_rank(ep)
            else:
                routed = 3 * h * self.moe_intermediate_size / tp * self.num_experts
            return routed + shared + h * self.num_experts
        return 3 * h * self.intermediate_size / tp

    def layer_params_per_rank(self, layer_idx: int, tp: int, ep: int = 1) -> float:
        return (self.attn_params_per_rank(tp) + self.ffn_params_per_rank(layer_idx, tp, ep) +
                2 * self.hidden_size)

    def kv_bytes_per_token_per_layer_per_rank(self, tp: int) -> int:
        """KV-cache bytes one TP rank stores per token per layer."""
        if self.is_mla:  # the latent cache is replicated on every TP rank
            return (self.kv_lora_rank + self.qk_rope_head_dim) * self.dtype_bytes
        return 2 * self.kv_heads_per_rank(tp) * self.head_size * self.dtype_bytes

    @classmethod
    def from_hf_config(cls, hf: Any, dtype_bytes: int = 2,
                       max_model_len: int | None = None) -> "ModelSpec":
        """Build from a transformers PretrainedConfig (text config)."""
        g = lambda *names, default=0: next(  # noqa: E731
            (getattr(hf, n) for n in names if getattr(hf, n, None) is not None),
            default)
        hidden = g("hidden_size", "d_model", "n_embd")
        heads = g("num_attention_heads", "n_head")
        head_size = g("head_dim", default=0) or hidden // heads
        num_experts = g("n_routed_experts", "num_experts", "num_local_experts")
        num_layers = g("num_hidden_layers", "n_layer", "num_layers")
        dense_inter = g("intermediate_size", "ffn_dim", "n_inner", default=4 * hidden)
        moe_inter = g("moe_intermediate_size", default=0) or (
            g("intermediate_size") if num_experts else 0)
        n_shared = g("n_shared_experts", default=0)
        model_type = str(getattr(hf, "model_type", ""))
        if num_experts and model_type.startswith("llama4"):
            # Llama-4: intermediate_size is the expert width, intermediate_size_mlp
            # the dense width; every MoE layer has one shared expert.
            dense_inter = g("intermediate_size_mlp", default=dense_inter)
            n_shared = n_shared or 1
        shared_inter = g("shared_expert_intermediate_size", default=0)
        if num_experts and not n_shared and shared_inter and moe_inter:
            # Qwen2-MoE: one wide shared expert, priced as n moe-sized experts.
            n_shared = max(1, round(shared_inter / moe_inter))
        first_k = g("first_k_dense_replace", default=0)
        mask: tuple = ()
        if num_experts:
            freq = g("moe_layer_freq", default=1) or 1                 # DeepSeek
            step = (g("interleave_moe_layer_step", default=0)          # Llama-4
                    or g("decoder_sparse_step", default=1) or 1)       # Qwen-MoE
            only_dense = set(g("mlp_only_layers", default=()) or ())   # Qwen-MoE
            flags = tuple(i >= first_k and i % freq == 0 and (i + 1) % step == 0
                          and i not in only_dense for i in range(num_layers))
            if flags != tuple(i >= first_k for i in range(num_layers)):
                mask = flags
        return cls(
            hidden_size=hidden,
            num_layers=num_layers,
            num_heads=heads,
            num_kv_heads=g("num_key_value_heads", default=heads) or heads,
            head_size=head_size,
            intermediate_size=dense_inter,
            vocab_size=g("vocab_size"),
            dtype_bytes=dtype_bytes,
            max_model_len=max_model_len or g("max_position_embeddings", default=4096),
            num_experts=num_experts,
            num_experts_per_tok=g("num_experts_per_tok", "moe_topk") if num_experts else 0,
            moe_intermediate_size=moe_inter,
            num_shared_experts=n_shared,
            first_k_dense_replace=first_k,
            moe_layer_mask=mask,
            q_lora_rank=g("q_lora_rank", default=0) or 0,
            kv_lora_rank=g("kv_lora_rank", default=0) or 0,
            qk_nope_head_dim=g("qk_nope_head_dim", default=0),
            qk_rope_head_dim=g("qk_rope_head_dim", default=0),
            v_head_dim=g("v_head_dim", default=0),
            tie_word_embeddings=bool(getattr(hf, "tie_word_embeddings", False)),
        )

    @classmethod
    def from_vllm_model_config(cls, model_config: Any) -> "ModelSpec":
        dtype = model_config.dtype
        dtype_bytes = getattr(dtype, "itemsize", None) or _DTYPE_BYTES.get(str(dtype), 2)
        quant = (getattr(model_config, "quantization", None) or "").lower()
        weight_bytes = 1 if any(q in quant for q in _8BIT_QUANT) else (
            0.5 if any(q in quant for q in _4BIT_QUANT) else dtype_bytes)
        spec = cls.from_hf_config(model_config.hf_text_config, dtype_bytes=dtype_bytes,
                                  max_model_len=model_config.max_model_len)
        return dataclasses.replace(spec, weight_bytes=weight_bytes)

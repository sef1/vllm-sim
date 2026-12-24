# Copyright (c) 2025 The vLLM-Sim authors
# SPDX-License-Identifier: GPL-3.0-only
"""MoE (TP and EP), MoE layer patterns and MLA decode/prefill paths."""
import dataclasses
from types import SimpleNamespace

import pytest

from vllm_sim.cost_model import ChunkContext, CostModel
from vllm_sim.hw_config import DeviceType, HardwareTopology
from vllm_sim.model_spec import ModelSpec
from vllm_sim.placement import Placement

DSV3 = ModelSpec(hidden_size=7168, num_layers=61, num_heads=128, num_kv_heads=128,
                 head_size=192, intermediate_size=18432, vocab_size=129280,
                 weight_bytes=1, num_experts=256, num_experts_per_tok=8,
                 moe_intermediate_size=2048, num_shared_experts=1, first_k_dense_replace=3,
                 q_lora_rank=1536, kv_lora_rank=512, qk_nope_head_dim=128,
                 qk_rope_head_dim=64, v_head_dim=128)
MIXTRAL = ModelSpec(hidden_size=4096, num_layers=32, num_heads=32, num_kv_heads=8,
                    head_size=128, intermediate_size=14336, vocab_size=32000,
                    num_experts=8, num_experts_per_tok=2, moe_intermediate_size=14336)
BW = 3350e9


def cm(spec, tp=1, nodes=1, ep=False, **kw):
    hw = HardwareTopology.create(nodes, 8, device_type=DeviceType.NVidiaH800)
    return CostModel(spec, hw, tp=tp, expert_parallel=ep, **kw)


# ---- MoE ------------------------------------------------------------------
def test_moe_decode_reads_only_routed_experts():
    """Batch-1 decode on Mixtral reads 2 of 8 experts per layer."""
    m = cm(MIXTRAL)
    res = m._analyze_moe_ffn(SimpleNamespace(batch_size=1, chunk_size_act=1))
    expert_bytes = 3 * 4096 * 14336 * 2
    t = res['moe_w13']['inference_time'] + res['moe_w2']['inference_time']
    assert t == pytest.approx(2 * expert_bytes / BW, rel=0.02)


def test_moe_prefill_touches_all_experts_and_pairs():
    m = cm(MIXTRAL)
    res = m._analyze_moe_ffn(SimpleNamespace(batch_size=1, chunk_size_act=4096))
    assert res['moe_w13']['OPs'] == pytest.approx(2 * 4096 * 2 * 4096 * 2 * 14336)
    # every (token, expert) pair gathers its token row
    assert res['moe_w13']['memory_access'] >= 2 * 4096 * 2 * 4096 + 2 * 3 * 4096 * 14336 * 8 * 2 / 3


def test_expert_parallel_same_memory_less_activation_traffic():
    tp_pl = Placement(DSV3, HardwareTopology.create(2, 8, device_type=DeviceType.NVidiaH800), tp=16)
    ep_pl = Placement(DSV3, HardwareTopology.create(2, 8, device_type=DeviceType.NVidiaH800), tp=16,
                      expert_parallel=True)
    assert ep_pl.ep == 16 and tp_pl.ep == 1
    assert ep_pl.stage_weight_bytes(0) == pytest.approx(tp_pl.stage_weight_bytes(0), rel=1e-6)
    w = [(0, 4096)]
    assert cm(DSV3, tp=16, nodes=2, ep=True).step(w).groups['ffn'] < \
        0.5 * cm(DSV3, tp=16, nodes=2).step(w).groups['ffn']
    # TP comm is the same all-reduce in both modes (DP = 1)
    assert cm(DSV3, tp=16, nodes=2, ep=True).step(w).groups['tp_comm'] == \
        pytest.approx(cm(DSV3, tp=16, nodes=2).step(w).groups['tp_comm'])


def test_expert_parallel_relaxes_intermediate_divisibility():
    odd = dataclasses.replace(MIXTRAL, moe_intermediate_size=14335, intermediate_size=14336)
    topo = HardwareTopology.create(1, 8, device_type=DeviceType.NVidiaH800)
    with pytest.raises(ValueError, match="moe_intermediate_size"):
        Placement(odd, topo, tp=8)
    Placement(odd, topo, tp=8, expert_parallel=True)
    with pytest.raises(ValueError, match="at least 16 experts"):
        Placement(MIXTRAL, HardwareTopology.create(2, 8, device_type=DeviceType.NVidiaH800),
                  tp=16, expert_parallel=True)


def test_moe_layer_patterns_from_hf_configs():
    base = dict(hidden_size=1024, num_hidden_layers=8, num_attention_heads=8,
                num_key_value_heads=8, vocab_size=1000, max_position_embeddings=4096)
    llama4 = ModelSpec.from_hf_config(SimpleNamespace(
        **base, model_type="llama4_text", num_local_experts=128, num_experts_per_tok=1,
        intermediate_size=8192, intermediate_size_mlp=16384, interleave_moe_layer_step=2))
    assert [llama4.is_moe_layer(i) for i in range(8)] == [False, True] * 4
    assert llama4.intermediate_size == 16384 and llama4.moe_intermediate_size == 8192
    assert llama4.num_shared_experts == 1
    qwen = ModelSpec.from_hf_config(SimpleNamespace(
        **base, num_experts=60, num_experts_per_tok=4, intermediate_size=5632,
        moe_intermediate_size=1408, decoder_sparse_step=1, mlp_only_layers=[0, 7]))
    assert qwen.num_moe_layers == 6 and not qwen.is_moe_layer(0) and not qwen.is_moe_layer(7)
    ds = ModelSpec.from_hf_config(SimpleNamespace(
        **base, n_routed_experts=64, num_experts_per_tok=6, intermediate_size=10944,
        moe_intermediate_size=1408, first_k_dense_replace=1, moe_layer_freq=1))
    assert ds.num_moe_layers == 7 and ds.moe_layer_mask == ()


def test_dense_layers_of_interleaved_moe_use_dense_width():
    spec = dataclasses.replace(MIXTRAL, intermediate_size=28672,
                               moe_layer_mask=tuple(i % 2 == 1 for i in range(32)))
    assert spec.num_dense_layers == 16
    one = spec.layer_params_per_rank(0, 1) - spec.attn_params_per_rank(1)
    assert one == pytest.approx(3 * 4096 * 28672 + 2 * 4096)


# ---- MLA ------------------------------------------------------------------
def test_mla_decode_uses_absorbed_path():
    m = cm(DSV3, tp=8)
    core = m._analyze_mla_core(SimpleNamespace(batch_size=1, chunk_size_act=1, chunk_size_kv=4095))
    assert set(core) == {'flash_attn'}
    # latent cache (576 dims) read once per step on every TP rank
    assert core['flash_attn']['memory_access'] >= 4096 * 576 * 2
    projs = m._analyze_mla_projections(SimpleNamespace(
        batch_size=1, chunk_size_act=32, chunk_size_kv=0, decode_tokens=32))
    assert 'mla_absorb' in projs
    projs = m._analyze_mla_projections(SimpleNamespace(
        batch_size=1, chunk_size_act=4096, chunk_size_kv=0, decode_tokens=0))
    assert 'mla_absorb' not in projs


def test_mla_prefill_uses_mha_form():
    """Prefill runs MHA with 192/128-dim heads after expanding latents, not the
    absorbed 576/512-dim MQA: about 3.4x fewer attention FLOPs."""
    m = cm(DSV3, tp=8)
    s = 8192
    core = m._analyze_mla_core(SimpleNamespace(batch_size=1, chunk_size_act=s, chunk_size_kv=0))
    assert set(core) == {'mla_kv_up', 'flash_attn'}
    n = 128 / 8
    keys = (s + 1) / 2
    absorbed = 2 * s * n * (576 + 512) * keys
    assert core['flash_attn']['OPs'] < absorbed / 3
    # kv_b up-projection of every context token
    assert core['mla_kv_up']['OPs'] == pytest.approx(2 * s * 512 * n * 256)


def test_mla_chunked_prefill_reexpands_context():
    m = cm(DSV3, tp=8)
    a = m._analyze_mla_core(SimpleNamespace(batch_size=1, chunk_size_act=2048, chunk_size_kv=0))
    b = m._analyze_mla_core(SimpleNamespace(batch_size=1, chunk_size_act=2048, chunk_size_kv=14336))
    assert b['mla_kv_up']['OPs'] == pytest.approx(8 * a['mla_kv_up']['OPs'])


def test_mla_weights_include_absorbed_copy():
    pl = Placement(DSV3, HardwareTopology.create(2, 8, device_type=DeviceType.NVidiaH800), tp=16)
    copy = 61 * (8 * 128 * 512 * 2) * 2
    no_copy = sum(DSV3.layer_params_per_rank(i, 16) for i in range(61)) + \
        2 * DSV3.vocab_size * DSV3.hidden_size / 16 + DSV3.hidden_size
    assert pl.stage_weight_bytes(0) == pytest.approx(no_copy * 1 + copy)


# ---- estimate --------------------------------------------------------------
def test_estimate_matches_step_for_moe_and_mla():
    m = cm(DSV3, tp=16, nodes=2)
    r = m.estimate_cost_of(ChunkContext(stage="x", batch_size=4, chunk_size_act=1024,
                                        output_length=2))
    first = m.step([(1024, 1)] * 4).seconds
    last = m.step([(1025, 1)] * 4).seconds
    assert r["TBT"] == pytest.approx((first + last) / 2 * 1000)
    assert r["TTFT"] == pytest.approx(m.step([(0, 1024)] * 4).seconds * 1000)

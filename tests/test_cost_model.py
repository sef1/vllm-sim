# Copyright (c) 2025 The vLLM-Sim authors
# SPDX-License-Identifier: GPL-3.0-only
"""Unit tests for the analytic cost model (pure Python, no vLLM engine)."""
from types import SimpleNamespace

import pytest

from vllm_sim.cost_model import STEP_GROUPS, ChunkContext, CostModel
from vllm_sim.hw_config import DeviceType, HardwareTopology
from vllm_sim.model_spec import ModelSpec

# Llama-3-8B-like dimensions (GQA: 32 query heads, 8 KV heads).
LLAMA8B = ModelSpec(hidden_size=4096, num_layers=32, num_heads=32, num_kv_heads=8,
                    head_size=128, intermediate_size=14336, vocab_size=128256)
HEADS, KV_HEADS, HEAD_DIM, HIDDEN = 32, 8, 128, 4096


def make_cost_model(tp=1, pp=1, compute_util=1.0, mem_bw_util=1.0,
                    device=DeviceType.NVidiaH800, spec=LLAMA8B):
    hw = HardwareTopology.create(number_of_ranks=1, npus_per_rank=8, device_type=device,
                                 compute_util=compute_util, mem_bw_util=mem_bw_util)
    return CostModel(spec, hw, tp=tp, pp=pp)


def ffn_time(cm, tokens):
    ctx = SimpleNamespace(batch_size=1, chunk_size_act=tokens, chunk_size_kv=0)
    res = cm._analyze_std_ffn_layer(ctx)
    return sum(res[op]["inference_time"] for op in ("gate_up_proj", "act_fn", "down_proj"))


def test_ffn_scales_with_one_over_tp():
    assert ffn_time(make_cost_model(tp=1), 4096) / ffn_time(make_cost_model(tp=4), 4096) \
        == pytest.approx(4.0, rel=0.05)  # not 16 (tp^2)


def test_tp_comm_only_with_tp():
    w = [(0, 512)]
    assert make_cost_model(tp=1).step(w).groups["tp_comm"] == 0.0
    assert make_cost_model(tp=4).step(w).groups["tp_comm"] > 0.0
    t1 = make_cost_model(tp=1).step(w).seconds
    t4 = make_cost_model(tp=4).step(w).seconds
    assert 1.0 < t1 / t4 < 4.0  # faster, but less than linear (communication)


def test_pp_adds_only_transfer_time():
    w = [(0, 512)]
    one, two = make_cost_model(pp=1).step(w), make_cost_model(pp=2).step(w)
    assert two.groups["pp_comm"] > 0 and one.groups["pp_comm"] == 0
    assert two.seconds == pytest.approx(one.seconds + two.groups["pp_comm"])


def test_gqa_qkv_projection_size():
    ctx = SimpleNamespace(batch_size=1, chunk_size_act=1024, chunk_size_kv=0)
    ops = make_cost_model()._analyze_std_attention_projections(ctx)["qkv_proj"]["OPs"]
    assert ops == 2 * 1024 * HIDDEN * (HEADS + 2 * KV_HEADS) * HEAD_DIM


def test_decode_time_grows_with_context():
    cm = make_cost_model()
    assert cm.step([(8192, 1)] * 32).seconds > cm.step([(128, 1)] * 32).seconds > 0


def test_compute_util_slows_compute_bound_prefill():
    w = [(0, 8192)]
    fast = make_cost_model().step(w).seconds
    slow = make_cost_model(compute_util=0.6).step(w).seconds
    assert slow / fast == pytest.approx(1 / 0.6, rel=0.1)


def test_step_breakdown_sums_to_total():
    cost = make_cost_model(tp=2, pp=2).step([(100, 1), (0, 300)])
    assert set(cost.groups) == set(STEP_GROUPS)
    assert sum(cost.groups.values()) == pytest.approx(cost.seconds)
    assert cost.num_tokens == 301 and cost.num_reqs == 2
    assert sum(cost.bound.values()) > 0


def test_step_cache_and_empty():
    cm = make_cost_model()
    a = cm.step([(10, 5), (3, 1)])
    assert cm.step([(10, 5, 99), (3, 1)]) is a  # extra fields ignored, cached
    assert cm.step([]).seconds == 0.0


def test_moe_cheaper_than_dense_equivalent():
    moe = ModelSpec(hidden_size=4096, num_layers=32, num_heads=32, num_kv_heads=8,
                    head_size=128, intermediate_size=14336, vocab_size=32000,
                    num_experts=8, num_experts_per_tok=2, moe_intermediate_size=14336)
    dense_all = ModelSpec(hidden_size=4096, num_layers=32, num_heads=32, num_kv_heads=8,
                          head_size=128, intermediate_size=14336 * 8, vocab_size=32000)
    w = [(0, 4096)]
    assert make_cost_model(spec=moe).step(w).groups["ffn"] < \
        make_cost_model(spec=dense_all).step(w).groups["ffn"]


def test_utilization_must_be_passed_to_create():
    hw = HardwareTopology.create(1, 8, device_type=DeviceType.NVidiaH800,
                                 compute_util=0.5, mem_bw_util=0.5)
    assert hw.hw_conf.npu_flops_fp16 == pytest.approx(989e12 * 0.5)
    assert hw.hw_conf.local_memory_bandwidth == pytest.approx(3350e9 * 0.5)


def test_end_to_end_estimate():
    cm = make_cost_model(tp=2)
    res = cm.estimate_cost_of(ChunkContext(stage="None", batch_size=8,
                                           chunk_size_act=2048, output_length=128))
    assert res["error"] is None
    assert res["TTFT"] > res["TBT"] > 0
    longer = cm.estimate_cost_of(ChunkContext(stage="None", batch_size=8,
                                              chunk_size_act=16384, output_length=128))
    assert longer["TBT"] > res["TBT"]


def test_model_spec_params_llama8b():
    assert LLAMA8B.num_params() == pytest.approx(8.03e9, rel=0.02)
    assert LLAMA8B.kv_bytes_per_token == 2 * 8 * 128 * 32 * 2


# ---- correctness of the roofline terms ------------------------------------
def test_decode_streams_weights_once():
    """Batch-1 decode is memory bound: time ~= weight bytes / HBM bandwidth."""
    cm = make_cost_model()
    t = cm.step([(16, 1)]).seconds
    layer_weights = (LLAMA8B.num_params() - 2 * LLAMA8B.vocab_size * HIDDEN) * 2
    lm_head = LLAMA8B.vocab_size * HIDDEN * 2
    assert t == pytest.approx((layer_weights + lm_head) / 3350e9, rel=0.03)


def test_decode_attention_reads_k_and_v():
    cm = make_cost_model()
    ctx = 8192
    t = cm.step([(ctx, 1)] * 64).groups["attn_core"]
    kv_bytes = 64 * (ctx + 1) * LLAMA8B.kv_bytes_per_token
    assert t == pytest.approx(kv_bytes / 3350e9, rel=0.02)


def test_prefill_attention_is_causal():
    cm = make_cost_model()
    ctx = SimpleNamespace(batch_size=1, chunk_size_act=8192, chunk_size_kv=0)
    ops = cm._analyze_std_attention_core(ctx)["flash_attn"]["OPs"]
    full = 4 * 8192 * HEADS * HEAD_DIM * 8192
    assert 0.45 * full < ops < 0.55 * full


def test_fp8_attention_uses_16bit_peak():
    fp8 = ModelSpec(hidden_size=4096, num_layers=32, num_heads=32, num_kv_heads=8,
                    head_size=128, intermediate_size=14336, vocab_size=128256,
                    weight_bytes=1)
    w = [(0, 8192)]
    a16 = make_cost_model().step(w).groups["attn_core"]
    a8 = make_cost_model(spec=fp8).step(w).groups["attn_core"]
    assert a8 == pytest.approx(a16)
    assert make_cost_model(spec=fp8).step(w).groups["ffn"] < \
        0.6 * make_cost_model().step(w).groups["ffn"]


def test_tied_embeddings_counted_once():
    tied = ModelSpec(hidden_size=2048, num_layers=16, num_heads=32, num_kv_heads=8,
                     head_size=64, intermediate_size=8192, vocab_size=128256,
                     tie_word_embeddings=True)
    assert tied.num_params() == pytest.approx(1.24e9, rel=0.02)  # Llama-3.2-1B


def test_qwen2_moe_shared_expert_from_hf_config():
    hf = SimpleNamespace(hidden_size=2048, num_hidden_layers=24, num_attention_heads=16,
                         num_key_value_heads=16, intermediate_size=5632, vocab_size=151936,
                         num_experts=60, num_experts_per_tok=4, moe_intermediate_size=1408,
                         shared_expert_intermediate_size=5632, max_position_embeddings=8192)
    spec = ModelSpec.from_hf_config(hf)
    assert spec.num_shared_experts == 4
    assert spec.num_params() == pytest.approx(14.3e9, rel=0.03)  # Qwen1.5-MoE-A2.7B

# Copyright (c) 2025 The vLLM-Sim authors
# SPDX-License-Identifier: GPL-3.0-only
"""Placement, per-device fit, TP divisibility and cross-node communication."""
import dataclasses

import pytest

from vllm_sim.cost_model import CostModel
from vllm_sim.hw_config import DeviceType, HardwareTopology
from vllm_sim.model_spec import ModelSpec
from vllm_sim.placement import Placement, pp_layer_partition
from vllm_sim.settings import SimSettings
from vllm_sim.worker import kv_budget_bytes

LLAMA8B = ModelSpec(hidden_size=4096, num_layers=32, num_heads=32, num_kv_heads=8,
                    head_size=128, intermediate_size=14336, vocab_size=128256)
LLAMA70B = ModelSpec(hidden_size=8192, num_layers=80, num_heads=64, num_kv_heads=8,
                     head_size=128, intermediate_size=28672, vocab_size=128256)
DSV3_LIKE = ModelSpec(hidden_size=7168, num_layers=61, num_heads=128, num_kv_heads=128,
                      head_size=192, intermediate_size=18432, vocab_size=129280,
                      dtype_bytes=2, weight_bytes=1, num_experts=256, num_experts_per_tok=8,
                      moe_intermediate_size=2048, num_shared_experts=1,
                      first_k_dense_replace=3, q_lora_rank=1536, kv_lora_rank=512,
                      qk_nope_head_dim=128, qk_rope_head_dim=64, v_head_dim=128)


def topo(nodes=1, npn=8, device=DeviceType.NVidiaH800):
    return HardwareTopology.create(nodes, npn, device_type=device)


def test_pp_partition_matches_vllm():
    assert pp_layer_partition(32, 4) == [8, 8, 8, 8]
    assert pp_layer_partition(30, 4) == [7, 8, 8, 7]  # extras skip the last stage
    assert pp_layer_partition(61, 2) == [31, 30]


@pytest.mark.parametrize("spec,tp,msg", [
    (LLAMA8B, 3, "num_attention_heads"),
    (dataclasses.replace(LLAMA8B, num_kv_heads=6, num_heads=48), 4, "num_key_value_heads"),
    (dataclasses.replace(LLAMA8B, intermediate_size=14337), 2, "intermediate_size"),
])
def test_tp_divisibility(spec, tp, msg):
    with pytest.raises(ValueError, match=msg):
        Placement(spec, topo(), tp=tp)


def test_tp_must_fill_whole_nodes_when_crossing():
    with pytest.raises(ValueError, match="multiple of npus_per_rank"):
        Placement(dataclasses.replace(LLAMA8B, num_heads=48, num_kv_heads=6), topo(nodes=2, npn=4), tp=6)
    Placement(LLAMA8B, topo(nodes=2, npn=4), tp=8)  # two full nodes: fine


def test_pp_cannot_exceed_layers():
    with pytest.raises(ValueError, match="num_hidden_layers"):
        Placement(dataclasses.replace(LLAMA8B, num_layers=2), topo(), tp=1, pp=4)


def test_kv_heads_replicated_when_tp_exceeds_them():
    assert LLAMA70B.kv_heads_per_rank(8) == 1
    assert LLAMA70B.kv_heads_per_rank(16) == 1  # replicated, not 0.5
    pl8 = Placement(LLAMA70B, topo(nodes=2), tp=8)
    pl16 = Placement(LLAMA70B, topo(nodes=2), tp=16)
    # Each rank still stores one full KV head, so per-device KV per token is equal.
    assert pl16.stage_kv_bytes_per_token(0) == pl8.stage_kv_bytes_per_token(0)


def test_per_device_weights_sum_to_model():
    pl = Placement(LLAMA8B, topo(), tp=2, pp=2)
    per_dev = [pl.stage_weight_bytes(s) for s in range(2)]
    # Embedding on stage 0, lm_head on stage 1, everything else split evenly.
    assert sum(per_dev) * 2 == pytest.approx(LLAMA8B.num_params() * 2, rel=1e-3)


def test_model_too_big_for_device_reports_stage():
    with pytest.raises(ValueError, match="PP stage 0"):
        Placement(LLAMA70B, topo(), tp=1).kv_capacity_tokens(0.9, 2e9)
    # tp=2 fits 70B in bf16 on 2 x 80 GB? No: 70 GB/device + reserve > 72 GB usable.
    with pytest.raises(ValueError):
        Placement(LLAMA70B, topo(), tp=2).kv_capacity_tokens(0.9, 2e9)
    assert Placement(LLAMA70B, topo(), tp=4).kv_capacity_tokens(0.9, 2e9) > 0


def test_uneven_pp_is_limited_by_the_heaviest_stage():
    # The old pooled check (sum of HBM - sum of weights) would accept this.
    spec = dataclasses.replace(LLAMA8B, vocab_size=3_000_000)  # huge embeddings
    pl = Placement(spec, topo(device=DeviceType.ASCEND910B4), tp=1, pp=4)
    pooled = 4 * (32e9 * 0.9 - 2e9) - spec.num_params() * 2
    assert pooled > 0
    with pytest.raises(ValueError, match="PP stage 0"):
        pl.kv_capacity_tokens(0.9, 2e9)


def test_kv_budget_scales_with_tp_for_gqa_not_for_mla():
    s1 = SimSettings(tp=1, number_of_ranks=1, npus_per_rank=8)
    s2 = SimSettings(tp=2, number_of_ranks=1, npus_per_rank=8)
    b1 = kv_budget_bytes(Placement(LLAMA8B, topo(), tp=1), s1, 0.9)
    b2 = kv_budget_bytes(Placement(LLAMA8B, topo(), tp=2), s2, 0.9)
    assert b2 > 2 * b1  # 2x the heads' memory, plus freed weight memory
    # MLA: the latent cache is replicated on every TP rank.
    # (671B in FP8 does not fit on one 8 x 80 GB node, so compare 2 vs 4 nodes.)
    s16 = SimSettings(tp=16, number_of_ranks=4, npus_per_rank=8)
    s32 = SimSettings(tp=32, number_of_ranks=4, npus_per_rank=8)
    m16 = kv_budget_bytes(Placement(DSV3_LIKE, topo(nodes=4), tp=16), s16, 0.9)
    m32 = kv_budget_bytes(Placement(DSV3_LIKE, topo(nodes=4), tp=32), s32, 0.9)
    assert m16 < m32 < 2 * m16  # only the freed weight memory helps


def test_kv_cache_memory_bytes_is_per_device():
    s = SimSettings(tp=2)
    pl = Placement(LLAMA8B, topo(), tp=2)
    per_token_dev = pl.stage_kv_bytes_per_token(0)
    tokens = pl.kv_capacity_tokens(0.9, 2e9, kv_cache_memory_bytes=10**9)
    assert tokens == int(10**9 / per_token_dev)
    assert kv_budget_bytes(pl, s, 0.9, 10**9) == tokens * LLAMA8B.kv_bytes_per_token
    with pytest.raises(ValueError, match="exceed"):
        pl.kv_capacity_tokens(0.9, 2e9, kv_cache_memory_bytes=10**12)


def test_layout_is_tp_innermost():
    pl = Placement(LLAMA70B, topo(nodes=2), tp=8, pp=2)
    assert [g.nodes for g in pl.tp_groups] == [1, 1]
    assert pl.boundary_inter_node == [True]
    pl = Placement(LLAMA70B, topo(nodes=1), tp=4, pp=2)
    assert pl.boundary_inter_node == [False]
    pl = Placement(LLAMA70B, topo(nodes=2), tp=16)
    assert pl.tp_groups[0].nodes == 2 and pl.tp_groups[0].per_node == 8


def test_cross_node_tp_costs_more_than_nvlink():
    nbytes = 32 * 8192 * 2
    intra = Placement(LLAMA70B, topo(nodes=2), tp=8).allreduce_time(nbytes, 0)
    cross = Placement(LLAMA70B, topo(nodes=2), tp=16).allreduce_time(nbytes, 0)
    assert cross > intra > 0
    w = [(2048, 1)] * 32
    t8 = CostModel(LLAMA70B, topo(nodes=2), tp=8).step(w)
    t16 = CostModel(LLAMA70B, topo(nodes=2), tp=16).step(w)
    assert t16.groups["tp_comm"] > 2 * t8.groups["tp_comm"]


def test_pp_boundary_cost_depends_on_placement():
    w = [(0, 2048)]
    same_node = CostModel(LLAMA70B, topo(nodes=1), tp=4, pp=2).step(w).groups["pp_comm"]
    cross_node = CostModel(LLAMA70B, topo(nodes=2), tp=8, pp=2).step(w).groups["pp_comm"]
    assert cross_node > same_node > 0

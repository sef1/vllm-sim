# Copyright (c) 2025 The vLLM-Sim authors
# SPDX-License-Identifier: GPL-3.0-only
"""Time-series bucketing: gauges hold their level across bins with no stats."""
from vllm_sim.metrics import _bucketize


def test_kv_usage_holds_across_empty_bins():
    sched = [{"t": 0.5, "running": 4, "waiting": 1, "kv_usage": 0.3},
             {"t": 1.2, "gen_tokens": 7},            # iteration-only row
             {"t": 3.5, "running": 6, "waiting": 0, "kv_usage": 0.5}]
    bins = _bucketize([], sched, dur=4.0, n_bins=4)
    assert [b["kv_usage"] for b in bins] == [0.3, 0.3, 0.3, 0.5]
    assert [b["running"] for b in bins] == [4, 4, 4, 6]
    assert bins[1]["gen_tokens"] == 7

# Copyright (c) 2025 The vLLM-Sim authors
# SPDX-License-Identifier: GPL-3.0-only
"""Time-series bucketing: gauges hold across empty bins, counters are spread."""
import pytest

from vllm_sim.cost_model import STEP_GROUPS
from vllm_sim.metrics import _bucketize


def test_kv_usage_holds_across_empty_bins():
    sched = [{"t": 0.5, "running": 4, "waiting": 1, "kv_usage": 0.3},
             {"t": 1.2, "gen_tokens": 7},            # iteration-only row
             {"t": 3.5, "running": 6, "waiting": 0, "kv_usage": 0.5}]
    bins = _bucketize([], sched, dur=4.0, n_bins=4)
    assert [b["kv_usage"] for b in bins] == [0.3, 0.3, 0.3, 0.5]
    assert [b["running"] for b in bins] == [4, 4, 4, 6]
    assert sum(b["gen_tokens"] for b in bins) == pytest.approx(7)


def test_steps_longer_than_a_bin_are_spread():
    # Steps of 1.5 bins each: binned by start time alone, every third bin is
    # empty and its neighbours double up. Spread by overlap, the rate is flat.
    steps = [{"t": 1.5 * i, "dt": 1.5, "prefill_tokens": 0, "decode_tokens": 30,
              "groups": dict.fromkeys(STEP_GROUPS, 0.0)} for i in range(4)]
    sched = [{"t0": s["t"], "t": s["t"] + s["dt"], "gen_tokens": 30,
              "running": 30, "waiting": 0, "kv_usage": 0.1} for s in steps]
    bins = _bucketize(steps, sched, dur=6.0, n_bins=6)
    assert [b["gen_tokens"] for b in bins] == pytest.approx([20] * 6)
    assert [b["decode_tokens"] for b in bins] == pytest.approx([20] * 6)
    assert [b["utilization"] for b in bins] == pytest.approx([1.0] * 6)


def test_real_samples_spread_since_previous_poll():
    # Real-server rows have no t0: counts accrue since the previous sample.
    sched = [{"t": 0.0, "gen_tokens": 0, "kv_usage": 0.0},
             {"t": 2.0, "gen_tokens": 40, "kv_usage": 0.1},
             {"t": 4.0, "gen_tokens": 40, "kv_usage": 0.1}]
    bins = _bucketize([], sched, dur=4.0, n_bins=4)
    assert [b["gen_throughput"] for b in bins] == pytest.approx([20] * 4)

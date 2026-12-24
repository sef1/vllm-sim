# Copyright (c) 2025 The vLLM-Sim authors
# SPDX-License-Identifier: GPL-3.0-only
import math

import pytest

from vllm_sim.arrivals import arrival_times
from vllm_sim.clock import VirtualClock


def test_arrivals_rate_and_determinism():
    a = arrival_times(1000, request_rate=10.0, seed=1)
    assert a == arrival_times(1000, request_rate=10.0, seed=1)
    assert a != arrival_times(1000, request_rate=10.0, seed=2)
    assert a[-1] == pytest.approx(100.0)  # normalized to N / rate
    assert all(x <= y for x, y in zip(a, a[1:]))


def test_arrivals_inf_rate_and_constant():
    assert arrival_times(5, math.inf) == [0.0] * 5
    assert arrival_times(4, 2.0, burstiness=math.inf) == pytest.approx([0.5, 1.0, 1.5, 2.0])
    assert arrival_times(3, timestamps=[0.0, 1.5, None]) == [0.0, 1.5, 0.0]


def test_virtual_clock():
    c = VirtualClock()
    c.advance(1.25)
    assert c.time() == c.monotonic() == 1.25
    assert c.monotonic_ns() == 1_250_000_000
    with pytest.raises(ValueError):
        c.advance(-1)
    assert callable(c.perf_counter)  # forwarded to the real time module

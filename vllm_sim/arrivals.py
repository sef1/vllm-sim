# Copyright (c) 2025 The vLLM-Sim authors
# SPDX-License-Identifier: GPL-3.0-only
"""Request arrival times, matching `vllm bench serve` semantics.

Reproduces the delay computation of ``vllm.benchmarks.serve.get_request``
(Poisson / gamma burstiness, linear/exponential ramp-up, normalization of the
total span to N / rate) as a pure function of a seeded RNG, returning absolute
arrival offsets in seconds instead of sleeping.
"""
from __future__ import annotations

import math
from typing import Literal, Sequence

import numpy as np


def _rate_at(i: int, n: int, rate: float, ramp: str | None,
             start_rps: float | None, end_rps: float | None) -> float:
    if ramp and start_rps is not None and end_rps is not None:
        progress = i / max(n - 1, 1)
        if ramp == "linear":
            return start_rps + (end_rps - start_rps) * progress
        if ramp == "exponential":
            return start_rps * (end_rps / start_rps) ** progress
        raise ValueError(f"Unknown ramp-up strategy: {ramp}")
    return rate


def arrival_times(
    n: int,
    request_rate: float = math.inf,
    burstiness: float = 1.0,
    seed: int = 0,
    ramp_up_strategy: Literal["linear", "exponential"] | None = None,
    ramp_up_start_rps: float | None = None,
    ramp_up_end_rps: float | None = None,
    timestamps: Sequence[float | None] | None = None,
) -> list[float]:
    """Absolute arrival offsets (seconds from t=0) for `n` requests.

    If `timestamps` is given (timed traces), those are used verbatim.
    """
    if n <= 0:
        return []
    if timestamps is not None:
        return [float(t or 0.0) for t in timestamps]
    if burstiness <= 0:
        raise ValueError("burstiness must be > 0")

    # `vllm bench serve` seeds the legacy global generator (np.random.seed(seed))
    # and draws the gaps with np.random.gamma; a RandomState with the same seed
    # replays exactly the same schedule (default_rng(seed) is a different stream,
    # so the simulator used to see other bursts than the real benchmark).
    rng = np.random.RandomState(seed)
    delays: list[float] = []
    for i in range(n):
        rate = _rate_at(i, n, request_rate, ramp_up_strategy,
                        ramp_up_start_rps, ramp_up_end_rps)
        if rate <= 0:
            raise ValueError(f"non-positive request rate {rate}")
        if rate == math.inf:
            delays.append(0.0)
        elif burstiness == math.inf:
            delays.append(1.0 / rate)
        else:
            delays.append(float(rng.gamma(shape=burstiness,
                                          scale=1.0 / (rate * burstiness))))
    cum = list(np.cumsum(delays))
    if ramp_up_strategy is None and cum[-1] != 0 and request_rate != math.inf:
        factor = (n / request_rate) / cum[-1]
        cum = [c * factor for c in cum]
    return [float(c) for c in cum]

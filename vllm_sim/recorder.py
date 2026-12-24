# Copyright (c) 2025 The vLLM-Sim authors
# SPDX-License-Identifier: GPL-3.0-only
"""In-process telemetry sink shared by the worker, stat logger and driver."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Recorder:
    # One entry per model step (from SimWorker).
    steps: list[dict] = field(default_factory=list)
    # One entry per engine iteration (from SimStatLogger).
    sched: list[dict] = field(default_factory=list)
    # request_id -> vLLM FinishedRequestStats fields (from SimStatLogger).
    finished: dict[str, dict] = field(default_factory=dict)

    def reset(self) -> None:
        self.steps.clear()
        self.sched.clear()
        self.finished.clear()

    def add_step(self, t_start: float, cost, num_prefill_tokens: int,
                 num_decode_tokens: int, num_prefill_reqs: int,
                 num_decode_reqs: int, overhead: float = 0.0) -> None:
        self.steps.append({
            "t": t_start,
            "dt": cost.seconds + overhead,
            "tokens": cost.num_tokens,
            "reqs": cost.num_reqs,
            "prefill_tokens": num_prefill_tokens,
            "decode_tokens": num_decode_tokens,
            "prefill_reqs": num_prefill_reqs,
            "decode_reqs": num_decode_reqs,
            "groups": dict(cost.groups),
            "bound": dict(cost.bound),
        })


_RECORDER = Recorder()


def get_recorder() -> Recorder:
    return _RECORDER

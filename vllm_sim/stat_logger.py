# Copyright (c) 2025 The vLLM-Sim authors
# SPDX-License-Identifier: GPL-3.0-only
"""StatLogger that records vLLM's scheduler/iteration stats on virtual time."""
from __future__ import annotations

from vllm.v1.metrics.loggers import StatLoggerBase

from vllm_sim.clock import get_clock
from vllm_sim.recorder import get_recorder


class SimStatLogger(StatLoggerBase):

    def __init__(self, vllm_config, engine_index: int = 0):
        self.recorder = get_recorder()
        self.clock = get_clock()

    def record(self, scheduler_stats, iteration_stats, mm_cache_stats=None,
               engine_idx: int = 0):
        now = self.clock.now
        # The interval this row's counters accrued over: from the start of the
        # latest model step (or the previous row, if later) to now. Used to
        # spread token counts over time when bucketing the series.
        rec = self.recorder
        t0 = rec.steps[-1]["t"] if rec.steps else now
        if rec.sched:
            t0 = max(t0, rec.sched[-1]["t"])
        row = {"t": now, "t0": min(t0, now)}
        if scheduler_stats is not None:
            pc = scheduler_stats.prefix_cache_stats
            row.update(
                running=scheduler_stats.num_running_reqs,
                waiting=scheduler_stats.num_waiting_reqs
                + scheduler_stats.num_skipped_waiting_reqs,
                kv_usage=scheduler_stats.kv_cache_usage,
                prefix_queries=pc.queries,
                prefix_hits=pc.hits,
            )
        if iteration_stats is not None:
            row.update(
                gen_tokens=iteration_stats.num_generation_tokens,
                prompt_tokens=iteration_stats.prompt_token_stats.computed
                if hasattr(iteration_stats.prompt_token_stats, "computed") else 0,
                preempted=iteration_stats.num_preempted_reqs,
                finished=len(iteration_stats.finished_requests),
            )
            for f in iteration_stats.finished_requests:
                if f.request_id is not None:
                    self.recorder.finished[f.request_id] = {
                        "queued_time": f.queued_time,
                        "prefill_time": f.prefill_time,
                        "decode_time": f.decode_time,
                        "inference_time": f.inference_time,
                        "e2e_latency": f.e2e_latency,
                        "num_preemptions": f.num_preemptions,
                        "num_cached_tokens": f.num_cached_tokens,
                    }
        self.recorder.sched.append(row)

    def log_engine_initialized(self):
        pass

    def log(self):
        pass

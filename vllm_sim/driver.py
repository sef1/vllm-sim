# Copyright (c) 2025 The vLLM-Sim authors
# SPDX-License-Identifier: GPL-3.0-only
"""Discrete-event simulation driver.

Requests are injected into an in-process vLLM ``LLMEngine`` at their
(virtual) arrival times. Every ``engine.step()`` runs vLLM's real scheduler
and KV-cache manager; ``SimWorker`` prices the step with the cost model and
advances the virtual clock. No sleeping: a run takes as long as the
scheduler's CPU work, and all reported latencies are in simulated time.
"""
from __future__ import annotations

import heapq
import os
import time as _wall
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

# Must be set before vLLM resolves its platform / engine mode.
os.environ.setdefault("PREDSIM_ENABLE", "1")
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

from vllm_sim.settings import ENV_DEVICE, SimSettings  # noqa: E402


@dataclass
class SimRequest:
    request_id: str
    prompt: Any                 # str or list[int] token ids
    prompt_len: int
    output_len: int
    arrival: float


@dataclass
class RequestRecord:
    request_id: str
    prompt_len: int
    output_len: int
    arrival: float
    token_times: list[float] = field(default_factory=list)
    finish: float | None = None

    @property
    def ttft(self) -> float:
        return self.token_times[0] - self.arrival if self.token_times else 0.0

    @property
    def latency(self) -> float:
        return (self.finish or self.arrival) - self.arrival

    @property
    def itl(self) -> list[float]:
        t = self.token_times
        return [b - a for a, b in zip(t, t[1:])]


@dataclass
class EngineOptions:
    model: str
    tokenizer: str | None = None
    dtype: str = "auto"
    max_model_len: int | None = None
    max_num_batched_tokens: int | None = None
    max_num_seqs: int | None = None
    gpu_memory_utilization: float = 0.9
    enable_prefix_caching: bool = True
    enable_chunked_prefill: bool | None = None
    block_size: int | None = None
    kv_cache_memory_bytes: int | None = None
    trust_remote_code: bool = False
    seed: int = 0


def build_engine(opts: EngineOptions, settings: SimSettings):
    os.environ[ENV_DEVICE] = settings.device
    from vllm.engine.arg_utils import EngineArgs
    from vllm.v1.engine.llm_engine import LLMEngine

    from vllm_sim.clock import install
    from vllm_sim.stat_logger import SimStatLogger

    clock = install()
    clock.set(0.0)
    kwargs = dict(
        model=opts.model, tokenizer=opts.tokenizer, dtype=opts.dtype,
        max_model_len=opts.max_model_len,
        gpu_memory_utilization=opts.gpu_memory_utilization,
        enable_prefix_caching=opts.enable_prefix_caching,
        trust_remote_code=opts.trust_remote_code, seed=opts.seed,
        disable_log_stats=False,
        additional_config={"predsim": settings.to_dict()},
    )
    for k in ("max_num_batched_tokens", "max_num_seqs", "block_size",
              "kv_cache_memory_bytes", "enable_chunked_prefill"):
        if getattr(opts, k) is not None:
            kwargs[k] = getattr(opts, k)
    from vllm.usage.usage_lib import UsageContext

    # Serving defaults (max_num_seqs / max_num_batched_tokens) as `vllm serve`
    # would pick for the simulated device's memory.
    engine = LLMEngine.from_engine_args(EngineArgs(**kwargs),
                                        usage_context=UsageContext.OPENAI_API_SERVER,
                                        stat_loggers=[SimStatLogger])
    return engine


def _external_id(req_id: str) -> str:
    # vLLM appends "-<8 random chars>" to request ids internally.
    return req_id.rsplit("-", 1)[0] if "-" in req_id else req_id


def simulate(engine, requests: Sequence[SimRequest],
             progress: Callable[[int, int, float], None] | None = None,
             max_stalled_steps: int = 10_000,
             max_concurrency: int | None = None) -> dict:
    """Run the requests through the engine on virtual time.

    `max_concurrency` emulates `vllm bench serve --max-concurrency`: a request
    is sent at its arrival time or, if all slots are busy, when the client has
    received the last token of an earlier request (its send time becomes the
    arrival that TTFT / E2EL are measured from).

    Returns records keyed by request id plus run-level timing.
    """
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind

    from vllm_sim.clock import get_clock
    from vllm_sim.recorder import get_recorder

    from vllm_sim.settings import SimSettings

    clock = get_clock()
    recorder = get_recorder()
    recorder.reset()
    clock.set(0.0)
    st = SimSettings.from_vllm_config(engine.vllm_config)
    out_delay = st.frontend_out_ms / 1e3

    in_fixed = st.frontend_in_ms / 1e3
    in_per_tok = st.frontend_in_us_per_token / 1e6
    svc_fixed = st.frontend_service_ms / 1e3
    svc_per_tok = st.frontend_service_us_per_token / 1e6
    svc_per_out = st.frontend_us_per_output_token / 1e6
    # The API server is modeled as one FIFO server (a single event loop): each
    # new request occupies it for svc_fixed + svc_per_tok * prompt_len, and each
    # step's output tokens for svc_per_out per token before they are streamed.
    # So bursts queue in the frontend and streaming load slows both new requests
    # and token delivery. frontend_in_* / frontend_out_ms are pure latencies.
    fe_free = 0.0

    # Records keep the *client* arrival (what `vllm bench serve` measures
    # from). A request reaches the engine core after the frontend; it waits in
    # `pending` until then.
    reqs = sorted(requests, key=lambda r: r.arrival)
    records = {r.request_id: RequestRecord(r.request_id, r.prompt_len, r.output_len,
                                           r.arrival) for r in reqs}
    n, i, done, injected = len(reqs), 0, 0, 0
    pending: list[tuple[float, int, SimRequest]] = []   # heap of (engine arrival, seq, req)
    stalled = 0
    # Start time of the previous engine step while the engine stays busy
    # (None when idle). With async scheduling, step k is scheduled when step
    # k-1 starts, so only requests queued before that can join step k.
    prev_start: float | None = None
    idle_since: float | None = 0.0   # engine idle since this time (None while busy)
    wall_start = _wall.perf_counter()

    # Client slots (max_concurrency): times at which a slot is free.
    free_slots: list[float] | None = ([0.0] * max_concurrency
                                      if max_concurrency and max_concurrency > 0 else None)

    def send_time(k: int) -> float | None:
        """When the client sends request k (None: waiting for a busy slot)."""
        if free_slots is None:
            return reqs[k].arrival
        return max(reqs[k].arrival, free_slots[0]) if free_slots else None

    def admit(upto: float) -> None:
        """Client sends up to `upto` enter the frontend."""
        nonlocal i, fe_free
        while i < n:
            t_send = send_time(i)
            if t_send is None or t_send > upto:
                break
            if free_slots is not None:
                heapq.heappop(free_slots)
            r = reqs[i]
            records[r.request_id].arrival = t_send
            fe_free = max(t_send, fe_free) + svc_fixed + svc_per_tok * r.prompt_len
            t = fe_free + in_fixed + in_per_tok * r.prompt_len
            heapq.heappush(pending, (t, i, r))
            i += 1

    def next_event() -> float | None:
        cands = [pending[0][0]] if pending else []
        if i < n and (t := send_time(i)) is not None:
            cands.append(t)
        return min(cands) if cands else None

    while i < n or pending or engine.has_unfinished_requests():
        admit(clock.now)
        if not engine.has_unfinished_requests():
            prev_start = None
            if idle_since is None:
                idle_since = clock.now
            # Idle: jump to the next event (a client arrival or an engine arrival).
            while not (pending and pending[0][0] <= clock.now):
                t = next_event()
                if t is None:
                    break
                clock.set(max(clock.now, t))
                admit(clock.now)
        now = clock.now
        cutoff = prev_start if (st.async_scheduling and prev_start is not None) else now
        while pending and pending[0][0] <= cutoff:
            t_eng, _, r = heapq.heappop(pending)
            params = SamplingParams(
                max_tokens=r.output_len, min_tokens=r.output_len, ignore_eos=True,
                temperature=0.0, detokenize=False,
                output_kind=RequestOutputKind.DELTA)
            prompt = ({"prompt_token_ids": list(r.prompt)}
                      if isinstance(r.prompt, (list, tuple)) else r.prompt)
            clock.set(t_eng)  # exact QUEUED timestamp
            engine.add_request(r.request_id, prompt, params, arrival_time=t_eng)
            clock.set(now)
            injected += 1
            if idle_since is not None:  # first request after an idle period
                clock.idle_gap = max(0.0, now - idle_since)
                idle_since = None

        before = clock.now
        outs = list(engine.step())
        n_tok = sum(len(c.token_ids) for out in outs for c in out.outputs[:1])
        if n_tok and svc_per_out > 0:
            fe_free = max(clock.now, fe_free) + svc_per_out * n_tok
            t_out = fe_free + out_delay
        else:
            t_out = clock.now + out_delay
        for out in outs:
            rec = records.get(out.request_id) or records[_external_id(out.request_id)]
            n_new = sum(len(c.token_ids) for c in out.outputs[:1])
            rec.token_times.extend([t_out] * n_new)
            if out.finished:
                rec.finish = t_out
                done += 1
                if free_slots is not None:
                    heapq.heappush(free_slots, rec.finish)
                if progress:
                    progress(done, n, clock.now)

        if clock.now == before:
            stalled += 1
            t = next_event()
            if t is not None and stalled > 2:
                # Nothing runnable: let the next request in (also when async
                # scheduling deferred it behind a step that did not happen).
                prev_start = None
                clock.set(max(clock.now, t))
            elif stalled > max_stalled_steps:
                raise RuntimeError("simulation stalled: the scheduler cannot make "
                                   "progress (request larger than KV capacity?)")
        else:
            stalled = 0
            prev_start = before

    return {
        "records": records,
        "sim_duration": max((r.finish or 0.0) for r in records.values()) if records else 0.0,
        "wall_seconds": _wall.perf_counter() - wall_start,
    }

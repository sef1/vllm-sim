# Copyright (c) 2025 The vLLM-Sim authors
# SPDX-License-Identifier: GPL-3.0-only
"""Turn a simulation into `vllm bench serve`-compatible results + telemetry."""
from __future__ import annotations

import math
from dataclasses import asdict

import numpy as np

from vllm_sim.cost_model import STEP_GROUPS
from vllm_sim.recorder import Recorder

DEFAULT_PERCENTILES = (50.0, 90.0, 95.0, 99.0)
SERIES_BINS = 400


def _bench_metrics(records, dur_s, percentiles, goodput):
    from vllm.benchmarks.datasets import SampleRequest
    from vllm.benchmarks.lib.endpoint_request_func import RequestFuncOutput
    from vllm.benchmarks.serve import calculate_metrics

    inputs, outputs = [], []
    for r in records:
        inputs.append(SampleRequest(prompt="", prompt_len=r.prompt_len,
                                    expected_output_len=r.output_len))
        ok = r.finish is not None and bool(r.token_times)
        outputs.append(RequestFuncOutput(
            success=ok, latency=r.latency, output_tokens=len(r.token_times),
            ttft=r.ttft, itl=r.itl, prompt_len=r.prompt_len, start_time=r.arrival,
            error="" if ok else "not finished"))
    metrics, _ = calculate_metrics(
        input_requests=inputs, outputs=outputs, dur_s=dur_s, tokenizer=None,
        selected_percentiles=list(percentiles), goodput_config_dict=goodput or {})
    m = asdict(metrics)
    # Flatten percentile lists the way `vllm bench serve` saves them.
    for key in [k for k in m if k.startswith("percentiles_")]:
        metric = key[len("percentiles_"):]
        for p, v in m.pop(key):
            m[f"p{p:g}_{metric}"] = v
    m["duration"] = dur_s
    return m


def _bucketize(steps: list[dict], sched: list[dict], dur: float,
               n_bins: int = SERIES_BINS) -> list[dict]:
    """Aggregate per-step telemetry into fixed time bins over [0, dur]."""
    if dur <= 0:
        return []
    width = dur / n_bins
    bins = [{"t": (k + 0.5) * width, "busy": 0.0, "prefill_tokens": 0,
             "decode_tokens": 0, "gen_tokens": 0, "preempted": 0, "finished": 0,
             "running": 0.0, "waiting": 0.0, "kv_usage": 0.0, "_n": 0,
             "prefix_queries": 0, "prefix_hits": 0,
             **{g: 0.0 for g in STEP_GROUPS}} for k in range(n_bins)]
    idx = lambda t: min(max(int(t / width), 0), n_bins - 1)  # noqa: E731

    def spread(t0: float, t1: float):
        """(bin, fraction) pairs splitting the interval [t0, t1] by overlap.

        A step or sample can be longer than a bin; counting it all in one bin
        leaves its neighbours empty, so rates alternate between 0 and spikes.
        """
        t0 = max(t0, 0.0)
        if t1 <= t0:
            yield idx(t1), 1.0
            return
        for k in range(idx(t0), idx(t1) + 1):
            hi = (k + 1) * width if k < n_bins - 1 else math.inf
            ov = min(t1, hi) - max(t0, k * width)
            if ov > 0:
                yield k, ov / (t1 - t0)

    for s in steps:
        for k, f in spread(s["t"], s["t"] + s["dt"]):
            b = bins[k]
            b["busy"] += s["dt"] * f
            b["prefill_tokens"] += s["prefill_tokens"] * f
            b["decode_tokens"] += s["decode_tokens"] * f
            for g in STEP_GROUPS:
                b[g] += s["groups"][g] * f
    prev_t = None
    for r in sched:
        # Generated tokens accrued since the row's interval start: the model
        # step it closes (sim) or the previous poll (real server).
        t0 = r.get("t0", r["t"] if prev_t is None else prev_t)
        prev_t = r["t"]
        for k, f in spread(t0, r["t"]):
            bins[k]["gen_tokens"] += r.get("gen_tokens", 0) * f
        b = bins[idx(r["t"])]
        for k in ("preempted", "finished", "prefix_queries", "prefix_hits"):
            b[k] += r.get(k, 0)
        if "kv_usage" not in r:  # iteration-only row: carries no scheduler levels
            continue
        b["running"] += r.get("running", 0)
        b["waiting"] += r.get("waiting", 0)
        b["kv_usage"] = max(b["kv_usage"], r["kv_usage"])
        b["_n"] += 1
    last = {"running": 0.0, "waiting": 0.0, "kv_usage": 0.0}
    for b in bins:
        n = b.pop("_n")
        if n:
            b["running"] /= n
            b["waiting"] /= n
            last = {"running": b["running"], "waiting": b["waiting"],
                    "kv_usage": b["kv_usage"]}
        else:  # no scheduler stats in this bin: hold the last level
            b.update(last)
        b["gen_throughput"] = b["gen_tokens"] / width
        b["utilization"] = b["busy"] / width
    return bins


def summarize(sim: dict, recorder: Recorder, percentiles=DEFAULT_PERCENTILES,
              goodput: dict | None = None) -> dict:
    records = sorted(sim["records"].values(), key=lambda r: r.arrival)
    dur = sim["sim_duration"] or 1e-9
    metrics = _bench_metrics(records, dur, percentiles, goodput)

    # Per-request details (vLLM's own phase stats, measured on virtual time).
    requests = []
    for r in records:
        f = recorder.finished.get(r.request_id) or next(
            (v for k, v in recorder.finished.items()
             if k.rsplit("-", 1)[0] == r.request_id), {})
        requests.append({
            "id": r.request_id, "arrival": r.arrival, "prompt_len": r.prompt_len,
            "output_len": len(r.token_times), "ttft": r.ttft, "latency": r.latency,
            "tpot": (r.latency - r.ttft) / (len(r.token_times) - 1)
            if len(r.token_times) > 1 else 0.0,
            "first_token": r.token_times[0] if r.token_times else None,
            "finish": r.finish,
            "queued_time": f.get("queued_time"), "prefill_time": f.get("prefill_time"),
            "decode_time": f.get("decode_time"),
            "num_preemptions": f.get("num_preemptions", 0),
            "num_cached_tokens": f.get("num_cached_tokens", 0),
        })
    itls = [x for r in records for x in r.itl]

    # Engine-side means, same names as real runs (vllm_sim.real.server_latency).
    # (No server TTFT here: the real one starts before tokenization, which the
    # simulator only knows as part of the frontend delay.)
    def _mean(key):
        vals = [q[key] for q in requests if q.get(key) is not None]
        return float(np.mean(vals)) * 1000 if vals else None
    for short, key in (("queue", "queued_time"),
                       ("prefill", "prefill_time"), ("decode", "decode_time")):
        v = _mean(key)
        if v is not None:
            metrics[f"server_mean_{short}_ms"] = v

    # Cost breakdown totals.
    steps = recorder.steps
    totals = {g: sum(s["groups"][g] for s in steps) for g in STEP_GROUPS}
    bound = {b: sum(s["bound"][b] for s in steps) for b in ("compute", "memory")}
    busy = sum(s["dt"] for s in steps)

    sched = recorder.sched
    prefix_q = sum(r.get("prefix_queries", 0) for r in sched)
    prefix_h = sum(r.get("prefix_hits", 0) for r in sched)

    return {
        "metrics": metrics,
        "summary": {
            "sim_duration_s": sim["sim_duration"],
            "wall_seconds": sim["wall_seconds"],
            "speedup_vs_realtime": sim["sim_duration"] / max(sim["wall_seconds"], 1e-9),
            "num_steps": len(steps),
            "busy_fraction": busy / dur,
            "num_preemptions": sum(r.get("preempted", 0) for r in sched),
            "prefix_cache_hit_rate": prefix_h / prefix_q if prefix_q else 0.0,
            "peak_kv_usage": max((r.get("kv_usage", 0.0) for r in sched), default=0.0),
            "peak_running": max((r.get("running", 0) for r in sched), default=0),
            "peak_waiting": max((r.get("waiting", 0) for r in sched), default=0),
        },
        "cost": {"totals": totals, "bound": bound, "busy_seconds": busy},
        "requests": requests,
        "itl": itls if len(itls) <= 50_000 else
        list(np.random.default_rng(0).choice(itls, 50_000, replace=False)),
        "series": _bucketize(steps, sched, dur),
    }

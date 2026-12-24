# Copyright (c) 2025 The vLLM-Sim authors
# SPDX-License-Identifier: GPL-3.0-only
"""Benchmark a *real* vLLM server and save the result in the PredSim run format.

The run file is loadable by the UI (``ui/app.py``) next to simulated runs, so
the two can be compared in the Compare tab. It runs ``vllm bench serve``
against a live server and, while it runs, samples the server's Prometheus
``/metrics`` endpoint for scheduler telemetry (running / waiting requests, KV
usage, preemptions, prefix-cache hits).

    vllm serve Qwen/Qwen2.5-1.5B-Instruct --port 8000 ...
    python -m vllm_sim.real --base-url http://localhost:8000 \\
        --model Qwen/Qwen2.5-1.5B-Instruct --device-name "RTX A6000" \\
        --dataset-name random --random-input-len 256 --random-output-len 64 \\
        --num-prompts 200 --request-rate 4 --seed 0

Unknown options are passed through to ``vllm bench serve``.
Not available from a real server: the per-op cost breakdown (zeros in the
file) and per-request queue/prefill split.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import re
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import uuid
from pathlib import Path

_METRICS = {
    "vllm:num_requests_running": "running",
    "vllm:num_requests_waiting": "waiting",
    "vllm:kv_cache_usage_perc": "kv_usage",
    "vllm:num_preemptions_total": "preempt_total",
    "vllm:prefix_cache_queries_total": "pq_total",
    "vllm:prefix_cache_hits_total": "ph_total",
    "vllm:generation_tokens_total": "gen_total",
    "vllm:request_success_total": "success_total",
}
# Server-side latency histograms (seconds). Their mean over the benchmark is
# (sum_after - sum_before) / (count_after - count_before).
_HISTOGRAMS = {
    "vllm:time_to_first_token_seconds": "ttft",
    "vllm:request_queue_time_seconds": "queue",
    "vllm:request_prefill_time_seconds": "prefill",
    "vllm:request_decode_time_seconds": "decode",
    "vllm:inter_token_latency_seconds": "itl",
    "vllm:e2e_request_latency_seconds": "e2el",
}
_LINE = re.compile(r"^([A-Za-z_:][A-Za-z0-9_:]*)(\{[^}]*\})?\s+([^\s]+)")


def parse_metrics(text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for line in text.splitlines():
        m = _LINE.match(line)
        if m and m.group(1) in _METRICS:
            try:
                out[_METRICS[m.group(1)]] = out.get(_METRICS[m.group(1)], 0.0) + float(m.group(3))
            except ValueError:
                pass
    return out


def parse_histograms(text: str) -> dict[str, float]:
    """``{"<short>_sum": s, "<short>_count": n}`` for the histograms above."""
    out: dict[str, float] = {}
    for line in text.splitlines():
        m = _LINE.match(line)
        if not m:
            continue
        name = m.group(1)
        for suffix in ("_sum", "_count"):
            base = name[: -len(suffix)]
            if name.endswith(suffix) and base in _HISTOGRAMS:
                key = _HISTOGRAMS[base] + suffix
                try:
                    out[key] = out.get(key, 0.0) + float(m.group(3))
                except ValueError:
                    pass
    return out


def scrape(base_url: str) -> str:
    try:
        with urllib.request.urlopen(base_url.rstrip("/") + "/metrics", timeout=5) as r:
            return r.read().decode()
    except OSError:
        return ""


def server_latency(before: dict, after: dict) -> dict[str, float]:
    """Mean server-side latencies (ms) for the requests of this benchmark."""
    out = {}
    for short in _HISTOGRAMS.values():
        n = after.get(short + "_count", 0.0) - before.get(short + "_count", 0.0)
        if n > 0:
            s = after.get(short + "_sum", 0.0) - before.get(short + "_sum", 0.0)
            out[f"server_mean_{short}_ms"] = s / n * 1000
    return out


def cache_config(text: str) -> dict:
    for line in text.splitlines():
        if line.startswith("vllm:cache_config_info"):
            return dict(re.findall(r'(\w+)="([^"]*)"', line))
    return {}


class MetricsPoller(threading.Thread):
    """Samples ``/metrics`` every ``interval`` seconds until stopped."""

    def __init__(self, base_url: str, interval: float = 0.25, progress_total: int = 0):
        super().__init__(daemon=True)
        self.url = base_url.rstrip("/") + "/metrics"
        self.interval = interval
        self.rows: list[dict] = []
        self.cache_info: dict = {}
        self.progress_total = progress_total  # >0: print "PROGRESS done/total" lines
        self._halt = threading.Event()

    def run(self) -> None:
        while not self._halt.is_set():
            try:
                with urllib.request.urlopen(self.url, timeout=2) as r:
                    text = r.read().decode()
                row = parse_metrics(text)
                row["wall"] = time.time()
                self.rows.append(row)
                if not self.cache_info:
                    self.cache_info = cache_config(text)
                if self.progress_total:
                    self._progress(row)
            except OSError:
                pass
            self._halt.wait(self.interval)

    _last_done = -1

    def _progress(self, row: dict) -> None:
        done = int(row.get("success_total", 0) - self.rows[0].get("success_total", 0))
        done = max(0, min(done, self.progress_total))
        if done != self._last_done:
            self._last_done = done
            print(f"PROGRESS {done}/{self.progress_total}", flush=True)

    def stop(self) -> None:
        self._halt.set()
        self.join(timeout=5)


def reset_prefix_cache(base_url: str) -> bool:
    """Empty the server's prefix cache (needs ``VLLM_SERVER_DEV_MODE=1`` on the server)."""
    req = urllib.request.Request(base_url.rstrip("/") + "/reset_prefix_cache", method="POST")
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status == 200
    except OSError:
        return False


def _sched_rows(polls: list[dict], dur: float) -> list[dict]:
    """Turn raw samples into the per-iteration rows ``_bucketize`` expects."""
    if not polls:
        return []
    base = polls[0]
    start = next((p["wall"] for p in polls
                  if p.get("running", 0) > 0 or p.get("gen_total", 0) > base.get("gen_total", 0)),
                 base["wall"])
    rows, prev = [], base
    for p in polls:
        t = p["wall"] - start
        if t < 0:
            prev = p
            continue
        if t > dur:
            break
        d = lambda k: max(0.0, p.get(k, 0.0) - prev.get(k, 0.0))  # noqa: E731
        rows.append({"t": t, "running": p.get("running", 0), "waiting": p.get("waiting", 0),
                     "kv_usage": p.get("kv_usage", 0.0), "gen_tokens": d("gen_total"),
                     "preempted": d("preempt_total"), "prefix_queries": d("pq_total"),
                     "prefix_hits": d("ph_total")})
        prev = p
    return rows


def convert(bench: dict, polls: list[dict], cache_info: dict, *, label: str,
            device_name: str, tp: int, pp: int, model: str, dataset: str,
            request_rate: float | None, seed: int,
            server: dict | None = None) -> dict:
    """``vllm bench serve --save-detailed`` JSON + telemetry -> PredSim run dict."""
    from vllm_sim.calibration import local_cpu, local_host_profile
    from vllm_sim.cost_model import STEP_GROUPS
    from vllm_sim.metrics import _bucketize

    per_req = {"input_lens", "output_lens", "ttfts", "itls", "start_times", "errors",
               "generated_texts", "response_texts", "request_ids"}
    metrics = {k: v for k, v in bench.items() if k not in per_req
               and isinstance(v, (int, float)) and not isinstance(v, bool)}
    dur = float(bench.get("duration") or 1e-9)

    starts = bench["start_times"]
    t0 = min(starts) if starts else 0.0
    requests = []
    for i, st in enumerate(starts):
        ttft = bench["ttfts"][i] or 0.0
        itl = bench["itls"][i] or []
        ok = not bench["errors"][i] and ttft > 0
        arrival = st - t0
        finish = arrival + ttft + sum(itl)
        n_out = bench["output_lens"][i]
        requests.append({
            "id": f"r{i}", "arrival": arrival, "prompt_len": bench["input_lens"][i],
            "output_len": n_out, "ttft": ttft, "latency": finish - arrival if ok else 0.0,
            "tpot": (sum(itl) / (n_out - 1)) if n_out > 1 else 0.0,
            "first_token": arrival + ttft if ok else None,
            "finish": finish if ok else None,
            "queued_time": None, "prefill_time": None, "decode_time": None,
            "num_preemptions": 0, "num_cached_tokens": 0,
        })
    requests.sort(key=lambda r: r["arrival"])
    lat = [r["latency"] * 1000 for r in requests if r["finish"] is not None]
    if lat and "mean_e2el_ms" not in metrics:  # not saved by `vllm bench serve`
        import numpy as np
        metrics.update(mean_e2el_ms=float(np.mean(lat)), median_e2el_ms=float(np.median(lat)),
                       std_e2el_ms=float(np.std(lat)))
        for q in (50, 90, 95, 99):
            metrics[f"p{q}_e2el_ms"] = float(np.percentile(lat, q))
    itls = [x for itl in bench["itls"] for x in (itl or [])]

    # Engine-side view of the same requests (from vLLM's Prometheus histograms):
    # client TTFT - server TTFT = HTTP / SSE / client overhead outside the engine.
    metrics.update(server or {})

    sched = _sched_rows(polls, dur)
    series = _bucketize([], sched, dur)
    pq = sum(r["prefix_queries"] for r in sched)
    ph = sum(r["prefix_hits"] for r in sched)
    run_id = _dt.datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
    block = int(cache_info["block_size"]) if cache_info.get("block_size") else None
    blocks = int(cache_info["num_gpu_blocks"]) if cache_info.get("num_gpu_blocks") else None
    return {
        "id": run_id, "source": "real", "label": label,
        "created": _dt.datetime.now().isoformat(timespec="seconds"), "sweep": None,
        "metrics": metrics,
        "summary": {
            "sim_duration_s": dur, "wall_seconds": dur, "speedup_vs_realtime": 1.0,
            "num_steps": 0, "busy_fraction": 0.0,
            "num_preemptions": int(sum(r["preempted"] for r in sched)),
            "prefix_cache_hit_rate": ph / pq if pq else 0.0,
            "peak_kv_usage": max((r["kv_usage"] for r in sched), default=0.0),
            "peak_running": max((r["running"] for r in sched), default=0),
            "peak_waiting": max((r["waiting"] for r in sched), default=0),
        },
        "cost": {"totals": {g: 0.0 for g in STEP_GROUPS},
                 "bound": {"compute": 0.0, "memory": 0.0}, "busy_seconds": 0.0},
        "requests": requests,
        "itl": itls[:50_000],
        "series": series,
        "config": {
            "model": model, "dataset_name": dataset, "num_prompts": len(starts),
            "request_rate": request_rate, "burstiness": 1.0, "seed": seed,
            "settings": {"device": device_name, "tp": tp, "pp": pp,
                         "host_profile": local_host_profile() or ""},
            "host_cpu": local_cpu(),
            "max_num_seqs": None, "max_num_batched_tokens": None,
            "block_size": block, "num_gpu_blocks": blocks,
            "kv_capacity_tokens": (block or 0) * (blocks or 0),
            "gpu_memory_utilization": float(cache_info["gpu_memory_utilization"])
            if cache_info.get("gpu_memory_utilization") else None,
            "prefix_caching": cache_info.get("enable_prefix_caching") == "True" or None,
        },
    }


def _scrub(o):
    if isinstance(o, float) and not math.isfinite(o):
        return None
    if isinstance(o, dict):
        return {k: _scrub(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_scrub(v) for v in o]
    return o


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base-url", default="http://localhost:8000")
    p.add_argument("--model", required=True)
    p.add_argument("--device-name", default="real GPU", help="shown in the UI")
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--pp", type=int, default=1)
    p.add_argument("--label", default=None)
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--poll-interval", type=float, default=0.25)
    p.add_argument("--reset-prefix-cache", action="store_true",
                   help="empty the server's prefix cache first (server needs VLLM_SERVER_DEV_MODE=1)")
    p.add_argument("--progress", action="store_true",
                   help="print 'PROGRESS done/total' lines (for the UI)")
    args, passthrough = p.parse_known_args(argv)

    def opt(name, default, cast=str):
        for i, a in enumerate(passthrough):
            if a == name and i + 1 < len(passthrough):
                return cast(passthrough[i + 1])
            if a.startswith(name + "="):
                return cast(a.split("=", 1)[1])
        return default

    rate = opt("--request-rate", None, float)
    seed = opt("--seed", 0, int)
    dataset = opt("--dataset-name", "random")
    num_prompts = opt("--num-prompts", 1000, int)

    if args.reset_prefix_cache:
        if reset_prefix_cache(args.base_url):
            print("Prefix cache reset.", flush=True)
        else:
            print("WARNING: could not reset the prefix cache (start the server with "
                  "VLLM_SERVER_DEV_MODE=1); repeated prompts may hit the cache.", flush=True)

    with tempfile.TemporaryDirectory() as tmp:
        vllm_bin = Path(sys.executable).parent / "vllm"
        cmd = [str(vllm_bin) if vllm_bin.exists() else "vllm", "bench", "serve",
               "--backend", "vllm", "--base-url", args.base_url, "--model", args.model,
               "--ignore-eos", "--save-result", "--save-detailed", "--disable-tqdm",
               "--result-dir", tmp, "--result-filename", "real.json", *passthrough]
        hist_before = parse_histograms(scrape(args.base_url))
        poller = MetricsPoller(args.base_url, args.poll_interval,
                               progress_total=num_prompts if args.progress else 0)
        poller.start()
        try:
            proc = subprocess.run(cmd)
        finally:
            poller.stop()
        time.sleep(0.5)  # let the last requests' stats reach /metrics
        server = server_latency(hist_before, parse_histograms(scrape(args.base_url)))
        if proc.returncode != 0:
            sys.exit(f"vllm bench serve failed (exit {proc.returncode})")
        bench = json.loads((Path(tmp) / "real.json").read_text())

    label = args.label or (f"REAL {args.model.split('/')[-1]} {args.device_name} "
                           f"tp{args.tp} rate={rate if rate is not None else 'inf'}")
    run = _scrub(convert(bench, poller.rows, poller.cache_info, label=label,
                         device_name=args.device_name, tp=args.tp, pp=args.pp,
                         model=args.model, dataset=dataset,
                         request_rate=rate if rate and math.isfinite(rate) else None,
                         seed=seed, server=server))
    out = Path(args.runs_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{run['id']}.json").write_text(json.dumps(run, allow_nan=False))
    m = run["metrics"]
    print(f"Real run: {m.get('completed')} ok / {m.get('failed')} failed in "
          f"{run['summary']['sim_duration_s']:.2f}s; telemetry samples: {len(poller.rows)}")
    if server:
        print("Server-side means (ms): " + ", ".join(
            f"{k[len('server_mean_'):-3]}={v:.2f}" for k, v in server.items()))
    print(f"Saved: {out / (run['id'] + '.json')}")
    print(f"RUN_ID {run['id']}", flush=True)


if __name__ == "__main__":
    main()

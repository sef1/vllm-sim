# Copyright (c) 2025 The vLLM-Sim authors
# SPDX-License-Identifier: GPL-3.0-only
"""`vllm-sim` command line: `bench` (one simulation) and `sweep`."""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import sys
import uuid
from pathlib import Path

from vllm_sim import driver  # noqa: F401  (sets env before vLLM is imported)
from vllm_sim.arrivals import arrival_times
from vllm_sim.driver import EngineOptions, SimRequest, build_engine, simulate
from vllm_sim.calibration import (AUTO, GPU_KEYS, HOST_KEYS, NONE, gpu_calibration,
                                  gpu_profiles, host_calibration, host_profiles)
from vllm_sim.hw_config import DeviceType
from vllm_sim.settings import SimSettings

# Parameters that can be swept without rebuilding the engine.
WORKLOAD_PARAMS = {"request_rate", "burstiness", "num_prompts", "seed"}
SWEEPABLE = WORKLOAD_PARAMS | {
    "tp", "pp", "device", "max_num_seqs", "max_num_batched_tokens",
    "gpu_memory_utilization", "compute_util", "mem_bw_util", "attn_bw_util", "npus_per_rank",
    "frontend_in_ms", "frontend_in_us_per_token", "frontend_out_ms",
    "frontend_service_ms", "frontend_service_us_per_token",
    "frontend_us_per_output_token", "step_overhead_ms", "step_overhead_us_per_seq",
    "step_overhead_max_seqs",
    "idle_wakeup_floor_ms", "host_profile", "intra_node_gbps", "inter_node_gbps",
    "intra_node_latency_us", "inter_node_latency_us",
}
STR_PARAMS = {"device", "host_profile"}


def _add_common_args(p: argparse.ArgumentParser) -> None:
    from vllm.benchmarks.datasets import add_dataset_parser

    g = p.add_argument_group("model / engine")
    g.add_argument("--model", required=True)
    g.add_argument("--tokenizer", default=None)
    g.add_argument("--dtype", default="auto")
    g.add_argument("--max-model-len", type=int, default=None)
    g.add_argument("--max-num-batched-tokens", type=int, default=None)
    g.add_argument("--max-num-seqs", type=int, default=None)
    g.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    g.add_argument("--block-size", type=int, default=None)
    g.add_argument("--kv-cache-memory-bytes", type=int, default=None)
    g.add_argument("--no-prefix-caching", action="store_true")
    g.add_argument("--no-chunked-prefill", action="store_true")

    h = p.add_argument_group("simulated hardware")
    h.add_argument("--device", default=DeviceType.NVidiaH800.value,
                   choices=[d.value for d in DeviceType])
    h.add_argument("--number-of-ranks", type=int, default=1, help="nodes")
    h.add_argument("--npus-per-rank", type=int, default=8, help="devices per node")
    h.add_argument("--tp", type=int, default=1, help="simulated tensor parallelism")
    h.add_argument("--pp", type=int, default=1, help="simulated pipeline parallelism")
    h.add_argument("--compute-util", type=float, default=None,
                   help="achievable fraction of peak FLOPs (default: the device's GPU profile)")
    h.add_argument("--mem-bw-util", type=float, default=None,
                   help="achievable fraction of peak memory bandwidth (default: GPU profile)")
    h.add_argument("--attn-bw-util", type=float, default=None,
                   help="bandwidth efficiency of attention KV reads (0: = --mem-bw-util; "
                        "default: GPU profile)")

    v = p.add_argument_group(
        "serving overheads on the host CPU (default: the --host-profile values; "
        "each flag below overrides one value)")
    v.add_argument("--host-profile", default=NONE, metavar="NAME",
                   help=f"host CPU profile (API-server overheads): {AUTO} = this machine, "
                        "measured without a GPU on first use (~4 min, then cached), "
                        + ", ".join(sorted(host_profiles()))
                        + f" (default: {NONE} = no overheads; see `vllm-sim profiles`)")
    v.add_argument("--frontend-in-ms", type=float, default=None,
                   help="client send -> request queued in the engine (fixed part)")
    v.add_argument("--frontend-in-us-per-token", type=float, default=None,
                   help="client send -> engine, per prompt token (tokenize, IPC)")
    v.add_argument("--frontend-service-ms", type=float, default=None,
                   help="API-server CPU time per request (FIFO server; bursts queue)")
    v.add_argument("--frontend-service-us-per-token", type=float, default=None,
                   help="API-server CPU time per prompt token")
    v.add_argument("--frontend-us-per-output-token", type=float, default=None,
                   help="API-server CPU time per streamed output token")
    v.add_argument("--step-overhead-ms", type=float, default=None,
                   help="engine CPU time per step not hidden by async scheduling")
    v.add_argument("--step-overhead-us-per-seq", type=float, default=None,
                   help="engine CPU/sampling time per scheduled sequence per step")
    v.add_argument("--step-overhead-max-seqs", type=int, default=None,
                   help="cap on the sequences counted by --step-overhead-us-per-seq (0: none)")
    v.add_argument("--frontend-out-ms", type=float, default=None,
                   help="engine output -> client (IPC, detokenize, SSE)")
    v.add_argument("--idle-wakeup-floor-ms", type=float, default=None,
                   help="host wake-up after idle: the first step after an idle gap g "
                        "lasts max(cost, min(cost+g, floor))")
    v.add_argument("--async-scheduling", action="store_true",
                   help="emulate vLLM async scheduling (one-step scheduling lookahead)")
    h.add_argument("--intra-node-gbps", type=float, default=0.0,
                   help="what-if: one device's intra-node link, GB/s each way (0: datasheet)")
    h.add_argument("--inter-node-gbps", type=float, default=0.0,
                   help="what-if: one device's inter-node (network) link, GB/s each way "
                        "(0: datasheet; 400 Gb/s NIC = 50)")
    h.add_argument("--intra-node-latency-us", type=float, default=0.0,
                   help="what-if: start-up latency per intra-node collective (0: default)")
    h.add_argument("--inter-node-latency-us", type=float, default=0.0,
                   help="what-if: start-up latency per inter-node collective (0: default)")
    h.add_argument("--enable-expert-parallel", action="store_true",
                   help="MoE: place whole experts on TP ranks (EP size = tp)")

    a = p.add_argument_group("arrivals")
    a.add_argument("--request-rate", type=float, default=math.inf)
    a.add_argument("--burstiness", type=float, default=1.0)
    a.add_argument("--max-concurrency", type=int, default=None,
                   help="closed-loop client: at most N requests in flight")
    a.add_argument("--ramp-up-strategy", choices=["linear", "exponential"], default=None)
    a.add_argument("--ramp-up-start-rps", type=float, default=None)
    a.add_argument("--ramp-up-end-rps", type=float, default=None)

    o = p.add_argument_group("output")
    o.add_argument("--percentile-metrics", default="ttft,tpot,itl,e2el")
    o.add_argument("--metric-percentiles", default="50,90,95,99")
    o.add_argument("--goodput", nargs="+", default=None,
                   help='SLOs as KEY:MS pairs, e.g. "ttft:500 tpot:50"')
    o.add_argument("--runs-dir", default="runs")
    o.add_argument("--label", default=None)
    o.add_argument("--quiet", action="store_true")

    add_dataset_parser(p)  # --dataset-name/--num-prompts/--random-*/--seed ...
    # Handled before parsing (workloads.expand_argv); listed here for --help.
    w = p.add_argument_group("workload shortcut")
    w.add_argument("--workload", metavar="NAME",
                   help="a common workload instead of the --dataset-* options; "
                        "see `vllm-sim workloads`")
    w.add_argument("--download", action="store_true",
                   help="with --workload: download it first if it is not on this machine")


def _settings(args) -> SimSettings:
    """Settings from the device's GPU profile and the host profile; flags given
    explicitly override single values."""
    if args.host_profile == AUTO:  # this machine's profile; measured on first use
        from vllm_sim.calibrate_serving import ensure_auto_profile
        args.host_profile = ensure_auto_profile(args.model, args.device)
    cal = {**gpu_calibration(args.device), **host_calibration(args.host_profile)}
    for k in (*GPU_KEYS, *HOST_KEYS):
        if getattr(args, k, None) is not None:
            cal[k] = getattr(args, k)
    return SimSettings(device=args.device, number_of_ranks=args.number_of_ranks,
                       npus_per_rank=args.npus_per_rank, tp=args.tp, pp=args.pp,
                       async_scheduling=args.async_scheduling,
                       expert_parallel=args.enable_expert_parallel,
                       intra_node_gbps=args.intra_node_gbps, inter_node_gbps=args.inter_node_gbps,
                       intra_node_latency_us=args.intra_node_latency_us,
                       inter_node_latency_us=args.inter_node_latency_us,
                       gpu_profile=args.device if args.device in gpu_profiles() else "",
                       host_profile=args.host_profile or NONE, **cal)


def _engine_options(args) -> EngineOptions:
    return EngineOptions(
        model=args.model, tokenizer=args.tokenizer, dtype=args.dtype,
        max_model_len=args.max_model_len,
        max_num_batched_tokens=args.max_num_batched_tokens,
        max_num_seqs=args.max_num_seqs,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enable_prefix_caching=not args.no_prefix_caching,
        enable_chunked_prefill=False if args.no_chunked_prefill else None,
        block_size=args.block_size, kv_cache_memory_bytes=args.kv_cache_memory_bytes,
        trust_remote_code=getattr(args, "trust_remote_code", False), seed=args.seed)


def _requests(args, tokenizer) -> list[SimRequest]:
    from vllm.benchmarks.datasets import get_samples

    for name, default in (("backend", "vllm"), ("endpoint_type", "vllm"),
                          ("request_id_prefix", "")):
        if not hasattr(args, name):
            setattr(args, name, default)
    samples = get_samples(args, tokenizer)
    times = arrival_times(
        len(samples), args.request_rate, args.burstiness, seed=args.seed,
        ramp_up_strategy=args.ramp_up_strategy,
        ramp_up_start_rps=args.ramp_up_start_rps, ramp_up_end_rps=args.ramp_up_end_rps,
        timestamps=[s.timestamp for s in samples]
        if all(getattr(s, "timestamp", None) is not None for s in samples) else None)
    return [SimRequest(request_id=f"r{i}", prompt=s.prompt, prompt_len=s.prompt_len,
                       output_len=max(1, int(s.expected_output_len)), arrival=t)
            for i, (s, t) in enumerate(zip(samples, times))]


def _goodput(args) -> dict:
    out = {}
    for item in args.goodput or []:
        k, v = item.split(":")
        out[k.strip()] = float(v)
    return out


def _tokenizer(engine):
    for name in ("get_tokenizer", "tokenizer"):
        tok = getattr(engine, name, None)
        if tok is not None:
            return tok() if callable(tok) else tok
    raise RuntimeError("cannot obtain tokenizer from engine")


def _placement_summary(vllm_config, settings: SimSettings) -> dict:
    from vllm_sim.model_spec import ModelSpec
    from vllm_sim.placement import Placement
    spec = ModelSpec.from_vllm_model_config(vllm_config.model_config)
    pl = Placement(spec, settings.topology(), tp=settings.tp, pp=settings.pp,
                   expert_parallel=settings.expert_parallel)
    cc = vllm_config.cache_config
    out = pl.summary(cc.gpu_memory_utilization, settings.activation_reserve_bytes,
                     cc.kv_cache_memory_bytes)
    out["model"] = vllm_config.model_config.model
    out["max_model_len"] = vllm_config.model_config.max_model_len
    return out


def run_one(args, engine=None, sweep: dict | None = None) -> tuple[dict, object]:
    from vllm_sim.metrics import summarize
    from vllm_sim.recorder import get_recorder

    settings = _settings(args)
    if engine is None:
        engine = build_engine(_engine_options(args), settings)
    else:
        engine.reset_prefix_cache()
    reqs = _requests(args, _tokenizer(engine))

    def progress(done, n, t):
        if not args.quiet and (done == n or done % max(1, n // 20) == 0):
            print(f"PROGRESS {done}/{n} sim_t={t:.3f}s", flush=True)

    sim = simulate(engine, reqs, progress=progress,
                   max_concurrency=getattr(args, "max_concurrency", None))
    pct = [float(x) for x in args.metric_percentiles.split(",")]
    result = summarize(sim, get_recorder(), percentiles=pct, goodput=_goodput(args))
    run_id = _dt.datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
    vc = engine.vllm_config
    result = _scrub(result)
    result.update({
        "id": run_id,
        "label": args.label or f"{args.model.split('/')[-1]} {args.device} "
                               f"tp{args.tp} pp{args.pp} rate={args.request_rate:g}",
        "created": _dt.datetime.now().isoformat(timespec="seconds"),
        "sweep": sweep,
        "config": {
            "model": args.model, "dataset_name": args.dataset_name,
            "num_prompts": len(reqs),
            "request_rate": args.request_rate if math.isfinite(args.request_rate) else None,
            "burstiness": args.burstiness, "seed": args.seed,
            "max_concurrency": getattr(args, "max_concurrency", None),
            "settings": settings.to_dict(),
            "placement": _placement_summary(vc, settings),
            "max_num_seqs": vc.scheduler_config.max_num_seqs,
            "max_num_batched_tokens": vc.scheduler_config.max_num_batched_tokens,
            "block_size": vc.cache_config.block_size,
            "num_gpu_blocks": vc.cache_config.num_gpu_blocks,
            "kv_capacity_tokens": (vc.cache_config.num_gpu_blocks or 0)
            * vc.cache_config.block_size,
            "gpu_memory_utilization": vc.cache_config.gpu_memory_utilization,
            "prefix_caching": vc.cache_config.enable_prefix_caching,
        },
    })
    runs = Path(args.runs_dir)
    runs.mkdir(parents=True, exist_ok=True)
    (runs / f"{run_id}.json").write_text(json.dumps(result, allow_nan=False, default=_json_safe))
    result["_path"] = str(runs / f"{run_id}.json")
    return result, engine


def _json_safe(o):
    return None


def _scrub(o):
    """Replace NaN/inf (not valid JSON) with None."""
    if isinstance(o, float) and not math.isfinite(o):
        return None
    if isinstance(o, dict):
        return {k: _scrub(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_scrub(v) for v in o]
    return o


def _print(result: dict) -> None:
    m, s = result["metrics"], result["summary"]
    print("=" * 16 + " PredSim result (simulated time) " + "=" * 16)
    rows = [("Requests completed", m["completed"]),
            ("Simulated duration (s)", f"{s['sim_duration_s']:.3f}"),
            ("Wall time (s)", f"{s['wall_seconds']:.2f}"),
            ("Request throughput (req/s)", f"{m['request_throughput']:.2f}"),
            ("Output throughput (tok/s)", f"{m['output_throughput']:.1f}"),
            ("Total token throughput (tok/s)", f"{m['total_token_throughput']:.1f}")]
    num = lambda v: "-" if v is None else f"{v:.2f}"  # noqa: E731
    for k in ("ttft", "tpot", "itl", "e2el"):
        rows.append((f"Mean / p99 {k.upper()} (ms)",
                     f"{num(m.get(f'mean_{k}_ms'))} / {num(m.get(f'p99_{k}_ms'))}"))
    rows += [("Preemptions", s["num_preemptions"]),
             ("Peak KV usage", f"{s['peak_kv_usage']:.1%}"),
             ("Prefix cache hit rate", f"{s['prefix_cache_hit_rate']:.1%}")]
    for k, v in rows:
        print(f"{k:<34}{v}")
    print(f"Saved: {result['_path']}")


def cmd_bench(args) -> None:
    result, _ = run_one(args)
    _print(result)
    print(f"RUN_ID {result['id']}", flush=True)


def cmd_sweep(args) -> None:
    if args.param not in SWEEPABLE:
        sys.exit(f"--param must be one of {sorted(SWEEPABLE)}")
    values = [v.strip() for v in args.values.split(",") if v.strip()]
    sweep_id = "sweep-" + _dt.datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4]
    engine, run_ids = None, []
    for v in values:
        cur = getattr(args, args.param)
        setattr(args, args.param, type(cur)(v) if cur is not None and not isinstance(cur, str)
                else (float(v) if args.param not in STR_PARAMS else v))
        if args.param not in WORKLOAD_PARAMS:
            engine = None  # engine-level change: rebuild
        print(f"SWEEP {args.param}={v}", flush=True)
        args.label = f"{args.param}={v}"
        result, engine = run_one(args, engine=engine if args.param in WORKLOAD_PARAMS
                                 else None, sweep={"id": sweep_id, "param": args.param,
                                                   "value": v})
        _print(result)
        run_ids.append(result["id"])
    index = {"id": sweep_id, "param": args.param, "values": values, "runs": run_ids,
             "created": _dt.datetime.now().isoformat(timespec="seconds")}
    Path(args.runs_dir, f"{sweep_id}.sweep.json").write_text(json.dumps(index))
    print(f"SWEEP_ID {sweep_id}", flush=True)


def cmd_profiles(args) -> None:
    from vllm_sim.calibration import local_cpu, local_host_profile
    print("GPU profiles (model execution, by --device; unlisted devices use "
          "compute 0.6 / memory 0.8, no overheads):")
    for dev, p in sorted(gpu_profiles().items()):
        v = p["values"]
        print(f"  {dev:<18} compute {v.get('compute_util')}  memory {v.get('mem_bw_util')}  "
              f"attention {v.get('attn_bw_util')}  step {v.get('step_overhead_ms', 0)} ms  "
              f"{p.get('description', '')}")
    print("Host profiles (--host-profile):")
    for name, p in sorted(host_profiles().items()):
        print(f"  {name:<18} {p.get('cpu') or '-'}: {p.get('description', '')}")
    here = local_host_profile()
    print(f"This machine: {local_cpu() or 'unknown CPU'} -> "
          f"{here or 'not measured yet (--host-profile auto measures it)'}")


def cmd_workloads(args) -> None:
    from vllm_sim import workloads as wl

    if args.action == "download":
        for name in args.names or []:
            w = wl.get(name)
            print(f"Downloading {w.key} ({w.size or 'small'}) ...", flush=True)
            wl.download(w.key)
            print(f"  {w.key}: ready")
        return
    print(f"Workloads (--workload NAME); downloads go to {wl.dataset_dir()} "
          "or the Hugging Face cache:")
    for w in wl.catalog():
        state = "ready" if w["available"] else f"not downloaded ({w['size']})"
        print(f"  {w['key']:<15} {state:<30} {w['description']}")


def main(argv=None) -> None:
    from vllm.utils.argparse_utils import FlexibleArgumentParser
    from vllm_sim.workloads import expand_argv

    parser = FlexibleArgumentParser(prog="vllm-sim",
                                    description="Simulate vLLM serving on modeled hardware.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bench", help="run one simulation")
    _add_common_args(b)
    b.set_defaults(func=cmd_bench)
    s = sub.add_parser("sweep", help="run a parameter sweep")
    _add_common_args(s)
    s.add_argument("--param", required=True, help=f"one of {sorted(SWEEPABLE)}")
    s.add_argument("--values", required=True, help="comma-separated values")
    s.set_defaults(func=cmd_sweep)
    pr = sub.add_parser("profiles", help="list GPU and host CPU profiles")
    pr.set_defaults(func=cmd_profiles)
    wk = sub.add_parser("workloads", help="list common workloads, or download them")
    wk.add_argument("action", nargs="?", choices=["list", "download"], default="list")
    wk.add_argument("names", nargs="*", help="workloads to download")
    wk.set_defaults(func=cmd_workloads)
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in ("bench", "sweep"):
        argv = expand_argv(argv)
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()

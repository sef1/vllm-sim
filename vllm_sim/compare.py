# Copyright (c) 2025 The vLLM-Sim authors
# SPDX-License-Identifier: GPL-3.0-only
"""Run the same workload on the simulator and on a real vLLM server, then compare.

    # 1. start the real server (separate terminal), e.g.
    #    CUDA_VISIBLE_DEVICES=0 vllm serve Qwen/Qwen2.5-1.5B-Instruct --port 8000 \\
    #        --max-num-seqs 256 --max-num-batched-tokens 8192 --max-model-len 4096
    # 2. run both sides and print the table
    python -m vllm_sim.compare --model Qwen/Qwen2.5-1.5B-Instruct \\
        --device Nvidia_A6000 --device-name "RTX A6000" \\
        --max-num-seqs 256 --max-num-batched-tokens 8192 --max-model-len 4096 \\
        --dataset-name random --random-input-len 256 --random-output-len 64 \\
        --num-prompts 200 --request-rate 4 --seed 0 --goodput ttft:500 tpot:50

    # or compare two runs that already exist in runs/
    python -m vllm_sim.compare --sim-run <id> --real-run <id>

Options not listed below (dataset, --num-prompts, --request-rate, --seed,
--goodput, ...) go to both sides. Engine options (--max-num-seqs, ...) go to the
simulator only: the real server must be started with the same values.
Both runs are saved in --runs-dir and appear in the UI.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROWS = [
    ("Requests completed", "completed", "{:.0f}"),
    ("Duration (s)", "duration", "{:.2f}"),
    ("Request throughput (req/s)", "request_throughput", "{:.2f}"),
    ("Output throughput (tok/s)", "output_throughput", "{:.1f}"),
    ("Total throughput (tok/s)", "total_token_throughput", "{:.1f}"),
    ("Goodput (req/s)", "request_goodput", "{:.2f}"),
    ("TTFT mean (ms)", "mean_ttft_ms", "{:.2f}"),
    ("TTFT p50 (ms)", "median_ttft_ms", "{:.2f}"),
    ("TTFT p99 (ms)", "p99_ttft_ms", "{:.2f}"),
    ("TPOT mean (ms)", "mean_tpot_ms", "{:.3f}"),
    ("TPOT p50 (ms)", "median_tpot_ms", "{:.3f}"),
    ("TPOT p99 (ms)", "p99_tpot_ms", "{:.3f}"),
    ("ITL mean (ms)", "mean_itl_ms", "{:.3f}"),
    ("ITL p99 (ms)", "p99_itl_ms", "{:.3f}"),
    ("E2EL mean (ms)", "mean_e2el_ms", "{:.2f}"),
    ("E2EL p99 (ms)", "p99_e2el_ms", "{:.2f}"),
    # vLLM stamps QUEUED when the engine core adds the request to the scheduler,
    # so on a real server waiting for the running step shows up before "queue";
    # queue + prefill (QUEUED -> first token) is the comparable quantity.
    ("Engine queue+prefill mean (ms)", "server_mean_queue_prefill_ms", "{:.2f}"),
    ("Engine decode mean (ms)", "server_mean_decode_ms", "{:.2f}"),
]
SUMMARY_ROWS = [
    ("Peak running reqs", "peak_running", "{:.0f}"),
    ("Peak waiting reqs", "peak_waiting", "{:.0f}"),
    ("Peak KV usage (%)", "peak_kv_usage", "{:.1f}", 100),
    ("Preemptions", "num_preemptions", "{:.0f}"),
]


def _run(cmd: list[str]) -> str:
    """Run a child process, echo its output, return the RUN_ID it printed."""
    print("$", " ".join(cmd), flush=True)
    run_id = None
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, bufsize=1) as p:
        for line in p.stdout:
            if line.startswith("RUN_ID "):
                run_id = line.split()[1]
            elif not line.startswith("PROGRESS "):
                print(line, end="")
    if p.returncode != 0 or not run_id:
        sys.exit(f"command failed (exit {p.returncode})")
    return run_id


def _fmt(v, f, scale=1):
    return "-" if v is None else f.format(v * scale)


def _delta(sim, real):
    if sim is None or real is None or real == 0:
        return "-"
    return f"{(sim - real) / abs(real) * 100:+.1f}%"


def _derived(m: dict) -> dict:
    m = dict(m)
    q, pf = m.get("server_mean_queue_ms"), m.get("server_mean_prefill_ms")
    if q is not None and pf is not None:
        m["server_mean_queue_prefill_ms"] = q + pf
    return m


def table(sim: dict, real: dict) -> str:
    lines = [f"{'metric':<30}{'simulated':>14}{'real':>14}{'sim vs real':>14}",
             "-" * 72]

    def add(name, a, b, f, scale=1):
        lines.append(f"{name:<30}{_fmt(a, f, scale):>14}{_fmt(b, f, scale):>14}"
                     f"{_delta(a, b):>14}")

    sm, rm = _derived(sim["metrics"]), _derived(real["metrics"])
    for name, key, f in ROWS:
        add(name, sm.get(key), rm.get(key), f)
    for name, key, f, *scale in SUMMARY_ROWS:
        add(name, sim["summary"].get(key), real["summary"].get(key), f, *scale)
    return "\n".join(lines)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--sim-run", help="existing simulated run id (skips running)")
    p.add_argument("--real-run", help="existing real run id (skips running)")
    p.add_argument("--model")
    p.add_argument("--base-url", default="http://localhost:8000", help="real vLLM server")
    p.add_argument("--device", default="Nvidia_A6000", help="simulated device type")
    p.add_argument("--device-name", default="real GPU", help="label of the real GPU")
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--pp", type=int, default=1)
    p.add_argument("--compute-util", type=float, default=None)
    p.add_argument("--mem-bw-util", type=float, default=None)
    p.add_argument("--attn-bw-util", type=float, default=None)
    for flag in ("--max-num-seqs", "--max-num-batched-tokens", "--max-model-len",
                 "--gpu-memory-utilization"):
        p.add_argument(flag, default=None)
    p.add_argument("--no-prefix-caching", action="store_true")
    for flag in ("--frontend-in-ms", "--frontend-in-us-per-token", "--frontend-out-ms",
                 "--frontend-service-ms", "--frontend-service-us-per-token",
                 "--frontend-us-per-output-token", "--step-overhead-ms",
                 "--step-overhead-us-per-seq", "--step-overhead-max-seqs",
                 "--idle-wakeup-floor-ms"):
        p.add_argument(flag, default=None, help="simulator only")
    p.add_argument("--async-scheduling", action="store_true",
                   help="simulator only: emulate the server's async scheduling")
    p.add_argument("--json-out", help="also write the comparison as JSON")
    args, shared = p.parse_known_args(argv)

    runs = Path(args.runs_dir)
    if not args.sim_run:
        if not args.model:
            sys.exit("--model is required unless --sim-run/--real-run are given")
        sim_cmd = [sys.executable, "-m", "vllm_sim.cli", "bench", "--model", args.model,
                   "--device", args.device, "--tp", str(args.tp), "--pp", str(args.pp),
                   "--runs-dir", str(runs), *shared]
        for flag in ("compute_util", "mem_bw_util", "attn_bw_util", "max_num_seqs",
                     "max_num_batched_tokens", "max_model_len", "gpu_memory_utilization",
                     "frontend_in_ms", "frontend_in_us_per_token", "frontend_out_ms",
                     "frontend_service_ms", "frontend_service_us_per_token",
                     "frontend_us_per_output_token", "step_overhead_ms",
                     "step_overhead_us_per_seq", "step_overhead_max_seqs",
                     "idle_wakeup_floor_ms"):
            if getattr(args, flag) is not None:
                sim_cmd += [f"--{flag.replace('_', '-')}", str(getattr(args, flag))]
        if args.no_prefix_caching:
            sim_cmd.append("--no-prefix-caching")
        if args.async_scheduling:
            sim_cmd.append("--async-scheduling")
        args.sim_run = _run(sim_cmd)
    if not args.real_run:
        if not args.model:
            sys.exit("--model is required unless --sim-run/--real-run are given")
        args.real_run = _run([sys.executable, "-m", "vllm_sim.real", "--model", args.model,
                              "--base-url", args.base_url, "--device-name", args.device_name,
                              "--tp", str(args.tp), "--pp", str(args.pp),
                              "--runs-dir", str(runs), *shared])

    sim = json.loads((runs / f"{args.sim_run}.json").read_text())
    real = json.loads((runs / f"{args.real_run}.json").read_text())
    print("\n" + table(sim, real))
    print(f"\nsim run:  {args.sim_run}\nreal run: {args.real_run}")
    print("(positive = the simulator predicts a higher value than the real server)")
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(
            {"sim": args.sim_run, "real": args.real_run,
             "metrics": {k: {"sim": sim["metrics"].get(k), "real": real["metrics"].get(k)}
                         for _, k, _ in ROWS}}, indent=2))


if __name__ == "__main__":
    main()

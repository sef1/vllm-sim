# Copyright (c) 2025 The vLLM-Sim authors
# SPDX-License-Identifier: GPL-3.0-only
"""Fit simulator profiles (GPU efficiency + host CPU overheads) to `vllm serve`.

Two kinds of server are probed with the same request patterns:

* ``--server real``: a normal `vllm serve` on this machine's GPU (model execution
  + CPU control plane);
* ``--server noop``: `vllm serve` with the PredSim worker in no-op mode: the
  real API server, tokenizer, scheduler, KV-cache manager and output path, but
  every model step returns at once. It needs no GPU and measures the CPU
  control plane alone (frontend + engine loop).

Usage (one model per probe call; fit on two or more model sizes so the
per-step overhead separates from weight streaming)::

    python -m vllm_sim.calibrate_serving probe --server real --gpus 3 \\
        --model Qwen/Qwen2.5-3B --out calib_a100
    python -m vllm_sim.calibrate_serving probe --server noop --model Qwen/Qwen2.5-7B \\
        --device Nvidia_A100 --out calib_a100
    python -m vllm_sim.calibrate_serving fit --out calib_a100 --device Nvidia_A100 \\
        --host-name xeon-gold-5320t
    python -m vllm_sim.calibrate_serving auto --model Qwen/Qwen2.5-7B   # host only, no GPU

``probe`` writes ``<out>/probes.jsonl`` (one line per probe run) and the run
files under ``<out>/runs``. ``fit`` reads them, fits the profiles with the cost
model and the simulator, and writes ``<out>/fit_report.json`` plus the two
profile files (``gpu-<device>.json``, ``host-<name>.json``), ready to copy
into ``vllm_sim/profiles/``.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import platform
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

# name -> request pattern. input/output: tokens; conc: closed-loop client
# (max concurrency, rate inf); rate: open-loop Poisson rate (req/s).
PROBES: dict[str, dict] = {
    # discarded: first requests after start-up pay one-off costs
    "warmup": dict(input=256, output=32, prompts=16, conc=4),
    # one request at a time: frontend latency vs prompt length; prefill step
    # cost after an idle engine (compute efficiency, wake-up)
    "serial_32": dict(input=32, output=16, prompts=16, conc=1),
    "serial_512": dict(input=512, output=16, prompts=16, conc=1),
    "serial_2048": dict(input=2048, output=16, prompts=16, conc=1),
    # decode steps at several batch sizes: weight streaming vs per-step and
    # per-sequence overhead (median ITL = one decode step)
    "decode_c1": dict(input=128, output=256, prompts=6, conc=1),
    "decode_c8": dict(input=128, output=256, prompts=16, conc=8),
    "decode_c32": dict(input=128, output=256, prompts=64, conc=32),
    "decode_c96": dict(input=128, output=256, prompts=192, conc=96),
    # long context: KV-read (attention) bandwidth
    "decode_long_c16": dict(input=3072, output=128, prompts=32, conc=16),
    # every request at once: the API server as a FIFO queue (per-request cost)
    "burst_64": dict(input=64, output=4, prompts=64, rate=float("inf")),
    "burst_1024": dict(input=1024, output=4, prompts=64, rate=float("inf")),
    # open-loop load with streaming: per-output-token cost on the API server
    "load_r4": dict(input=256, output=256, prompts=120, rate=4.0),
}
FIT_PROBES = [p for p in PROBES if p != "warmup"]

# `auto`: the host (API-server) side only, on a no-op server that busy-waits
# the priced step time (no GPU); about four minutes.
AUTO_PROBES: dict[str, dict] = {
    "warmup": dict(input=256, output=32, prompts=8, conc=4),
    "serial_32": dict(input=32, output=16, prompts=10, conc=1),
    "serial_512": dict(input=512, output=16, prompts=10, conc=1),
    "serial_2048": dict(input=2048, output=16, prompts=10, conc=1),
    "burst_64": PROBES["burst_64"],
    "burst_1024": PROBES["burst_1024"],
    "decode_c32": dict(input=128, output=256, prompts=32, conc=32),
    # many streams at once: bounds the per-output-token cost (TPOT must not
    # be slowed by a saturated API server unless the measurement is)
    "decode_c96": dict(input=128, output=256, prompts=96, conc=96),
    "load_r4": dict(input=256, output=256, prompts=60, rate=4.0),
}


# --------------------------------------------------------------------- host
def cpu_model() -> str:
    from vllm_sim.calibration import local_cpu
    return local_cpu() or platform.processor() or "unknown"


def cpu_governor() -> str | None:
    try:
        return Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor").read_text().strip()
    except OSError:
        return None


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("", 0))
        return s.getsockname()[1]


def _healthy(base: str) -> bool:
    try:
        with urllib.request.urlopen(base + "/health", timeout=2) as r:
            return r.status == 200
    except OSError:
        return False


def _vllm_bin() -> str:
    b = Path(sys.executable).parent / "vllm"
    return str(b) if b.exists() else "vllm"


def clean_env() -> dict:
    """Environment for child processes: no simulator switches inherited from a
    process that imported the simulator (which sets them for itself)."""
    env = {k: v for k, v in os.environ.items()
           if k not in ("PREDSIM_ENABLE", "PREDSIM_DEVICE", "VLLM_ENABLE_V1_MULTIPROCESSING")}
    # This interpreter's bin first: JIT builds (FlashInfer) need its `ninja`.
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
    return env


class Server:
    """`vllm serve` in its own process group, stopped on exit."""

    def __init__(self, kind: str, model: str, gpus: str | None, device: str,
                 log_path: Path, extra: list[str]):
        port = _free_port()
        self.base = f"http://localhost:{port}"
        cmd = [_vllm_bin(), "serve", model, "--port", str(port), *extra]
        env = clean_env()
        env.update(VLLM_SERVER_DEV_MODE="1", PYTHONUNBUFFERED="1")
        if kind in ("noop", "noop-spin"):
            from vllm_sim.calibration import gpu_calibration
            env.update(PREDSIM_ENABLE="1", CUDA_VISIBLE_DEVICES="")
            cfg = {"device": device, "noop": True, "noop_spin": kind == "noop-spin",
                   **gpu_calibration(device)}
            cmd += ["--additional-config", json.dumps({"predsim": cfg})]
        else:
            env["CUDA_VISIBLE_DEVICES"] = gpus or "0"
        self.cmd, self.log_path = cmd, log_path
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log = open(log_path, "w")
        self.log.write("$ " + " ".join(cmd) + "\n")
        self.log.flush()
        self.proc = subprocess.Popen(cmd, stdout=self.log, stderr=subprocess.STDOUT, env=env,
                                     start_new_session=True)

    def wait_ready(self, timeout: float = 1200) -> None:
        t0 = time.time()
        while not _healthy(self.base):
            if self.proc.poll() is not None:
                raise RuntimeError(f"vllm serve exited ({self.proc.returncode}); see {self.log_path}")
            if time.time() - t0 > timeout:
                raise RuntimeError(f"vllm serve not ready after {timeout:.0f} s; see {self.log_path}")
            time.sleep(2)
        print(f"server ready in {time.time() - t0:.0f} s at {self.base}", flush=True)

    def stop(self) -> None:
        if self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, signal.SIGINT)
                self.proc.wait(timeout=60)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                try:
                    os.killpg(self.proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        self.log.close()


# --------------------------------------------------------------------- probe
def probe_argv(p: dict, seed: int) -> list[str]:
    a = ["--dataset-name", "random", "--random-input-len", str(p["input"]),
         "--random-output-len", str(p["output"]), "--random-range-ratio", "0",
         "--num-prompts", str(p["prompts"]), "--seed", str(seed)]
    if p.get("conc"):
        a += ["--max-concurrency", str(p["conc"]), "--request-rate", "inf"]
    else:
        a += ["--request-rate", str(p["rate"])]
    return a


def run_probe(base: str, model: str, name: str, p: dict, seed: int, runs_dir: Path,
              device_name: str) -> dict:
    cmd = [sys.executable, "-m", "vllm_sim.real", "--base-url", base, "--model", model,
           "--device-name", device_name, "--runs-dir", str(runs_dir),
           "--reset-prefix-cache", "--label", f"probe {name} {model.split('/')[-1]}",
           *probe_argv(p, seed)]
    out = subprocess.run(cmd, capture_output=True, text=True, env=clean_env())
    run_id = next((ln.split()[1] for ln in out.stdout.splitlines() if ln.startswith("RUN_ID")),
                  None)
    if out.returncode != 0 or run_id is None:
        raise RuntimeError(f"probe {name} failed:\n{out.stdout[-2000:]}\n{out.stderr[-2000:]}")
    run = json.loads((runs_dir / f"{run_id}.json").read_text())
    return {"run_id": run_id, "metrics": run["metrics"], "summary": run["summary"]}


def probe(out: Path, server_kind: str, model: str, device: str, *, gpus: str | None = None,
          base_url: str | None = None, serve_args: str = "", names: list[str] | None = None,
          patterns: dict[str, dict] = PROBES, seed: int = 1000, log=print,
          progress: bool = False) -> None:
    """Run probe patterns against a server (started here unless ``base_url``) and
    append them to ``<out>/probes.jsonl``."""
    runs_dir = out / "runs"
    names = names or list(patterns)
    if "warmup" not in names:
        names = ["warmup", *names]
    meta = {"server": server_kind, "model": model, "device": device,
            "gpus": gpus, "cpu": cpu_model(), "governor": cpu_governor(),
            "host": socket.gethostname(), "vllm": _vllm_version(),
            "created": _dt.datetime.now().isoformat(timespec="seconds"),
            "serve_args": serve_args}
    base, server = base_url, None
    if base is None:
        logf = out / "logs" / f"serve_{server_kind}_{model.split('/')[-1]}.log"
        server = Server(server_kind, model, gpus, device, logf,
                        serve_args.split() if serve_args else [])
    try:
        if server:
            server.wait_ready()
            base = server.base
        for i, name in enumerate(names):
            p = patterns[name]
            t0 = time.time()
            res = run_probe(base, model, name, p, seed + i, runs_dir,
                            device if server_kind == "real" else f"{server_kind} ({device})")
            m = res["metrics"]
            log(f"{name:<16} {time.time() - t0:5.0f} s  ttft {m.get('mean_ttft_ms', 0):8.2f}  "
                f"tpot {m.get('mean_tpot_ms', 0):7.2f}  itl50 {m.get('median_itl_ms', 0):7.2f}  "
                f"prefill(srv) {m.get('server_mean_prefill_ms', float('nan')):7.2f}")
            if progress:
                log(f"PROGRESS {i + 1}/{len(names) + 1}")
            if name == "warmup":
                continue
            with open(out / "probes.jsonl", "a") as f:
                f.write(json.dumps({**meta, "probe": name, "pattern": p, **res},
                                   default=lambda o: None) + "\n")
    finally:
        if server:
            server.stop()


def cmd_probe(args) -> None:
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))
    probe(Path(args.out), args.server, args.model, args.device, gpus=args.gpus,
          base_url=args.base_url, serve_args=args.serve_args,
          names=args.probes.split(",") if args.probes else None, seed=args.seed,
          log=lambda s: print(s, flush=True))


def measure_host(model: str, device: str, log=print) -> dict:
    """Measure this machine's host profile (no GPU) and store it in the profile
    cache as ``auto-<hostname>``. Returns the profile."""
    from vllm_sim.calibration import cache_dir
    out = cache_dir() / "measurements" / _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    log(f"Measuring this machine's serving overhead ({cpu_model()}): no-op vLLM server "
        f"with {model}, no GPU needed, about 4 minutes. Data: {out}")
    probe(out, "noop-spin", model, device, serve_args="--generation-config=vllm",
          patterns=AUTO_PROBES, log=log, progress=True)
    log("Fitting the host profile...")
    from vllm_sim.calibration_fit import fit_auto
    return fit_auto(out, device, log=log)


def ensure_auto_profile(model: str, device: str, force: bool = False) -> str:
    """Name of this machine's measured host profile; measures it first (in a
    child process, output streamed) when missing, stale or ``force``."""
    from vllm_sim.calibration import auto_profile_name, clear_cache
    name = None if force else auto_profile_name()
    if name:
        return name
    cmd = [sys.executable, "-m", "vllm_sim.calibrate_serving", "auto", "--model", model,
           "--device", device, "--force"]
    if subprocess.run(cmd, env=clean_env()).returncode != 0:
        raise RuntimeError("measuring the host profile failed (see the output above)")
    clear_cache()
    name = auto_profile_name()
    if not name:
        raise RuntimeError("the host profile was measured but cannot be found")
    return name


def cmd_auto(args) -> None:
    from vllm_sim.calibration import auto_profile_name
    if not args.force and auto_profile_name():
        print(f"{auto_profile_name()} already measured on this machine (use --force to redo)")
        return
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))
    prof = measure_host(args.model, args.device, log=lambda s: print(s, flush=True))
    print("HOST_PROFILE " + prof["name"], flush=True)


def _vllm_version() -> str:
    try:
        from importlib.metadata import version
        return version("vllm")
    except Exception:  # noqa: BLE001
        return "unknown"


# --------------------------------------------------------------------- main
def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("probe", help="run the probe set against a server")
    p.add_argument("--server", choices=["real", "noop", "noop-spin"], required=True,
                   help="real: vllm serve on a GPU; noop: no-op model steps (CPU control "
                        "plane only); noop-spin: no-op steps that busy-wait the priced step "
                        "time (real-serving timing, no GPU)")
    p.add_argument("--model", required=True)
    p.add_argument("--device", default="Nvidia_A100",
                   help="simulated device type of the GPU (noop: device the worker models)")
    p.add_argument("--gpus", default=None, help="CUDA_VISIBLE_DEVICES for --server real")
    p.add_argument("--base-url", default=None,
                   help="probe an already running server instead of starting one")
    p.add_argument("--serve-args", default="", help="extra `vllm serve` arguments")
    p.add_argument("--probes", default=None, help=f"comma list (default: all of {list(PROBES)})")
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_probe)
    f = sub.add_parser("fit", help="fit GPU + host profiles to the probes")
    f.add_argument("--out", required=True, help="directory written by `probe`")
    f.add_argument("--device", required=True)
    f.add_argument("--host-name", required=True, help="name of the host profile to write")
    f.add_argument("--validate", nargs="*", default=[],
                   help="extra real run files (random dataset, probed model) to check the fit on")
    f.set_defaults(func=lambda a: cmd_fit(a))
    a = sub.add_parser("auto", help="measure this machine's host (CPU) profile, no GPU needed")
    a.add_argument("--model", default="Qwen/Qwen2.5-7B",
                   help="model whose tokenizer / config the no-op server uses")
    a.add_argument("--device", default="Nvidia_A100",
                   help="GPU whose step times the no-op server reproduces (any device works)")
    a.add_argument("--force", action="store_true", help="measure again")
    a.set_defaults(func=cmd_auto)
    args = ap.parse_args(argv)
    args.func(args)


def cmd_fit(args) -> None:
    from vllm_sim.calibration_fit import fit
    fit(Path(args.out), args.device, args.host_name, args.validate)


if __name__ == "__main__":
    main()

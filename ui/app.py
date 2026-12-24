# Copyright (c) 2025 The vLLM-Sim authors
# SPDX-License-Identifier: GPL-3.0-only
"""PredSim UI: configure simulations, browse runs, compare and sweep.

    pip install -e .[ui]
    python ui/app.py            # http://localhost:5000

Simulations run as `vllm-sim` subprocesses; results are the JSON run files
in RUNS_DIR (default ./runs), which the browser loads on demand.
"""
from __future__ import annotations

import atexit
import json
import math
import os
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from functools import lru_cache
from pathlib import Path

from flask import Flask, abort, jsonify, render_template, request
from flask_socketio import SocketIO

from vllm_sim.calibration import (AUTO, GPU_DEFAULT, GPU_KEYS, HOST_KEYS, NONE, auto_name,
                                  auto_profile_name, calibration, clear_cache, device_type_of,
                                  gpu_profiles, host_profiles, local_cpu, local_host_profile)
from vllm_sim import workloads
from vllm_sim.hw_config import DeviceType, HWConf

ROOT = Path(__file__).resolve().parent
RUNS_DIR = Path(os.environ.get("PREDSIM_RUNS_DIR", ROOT.parent / "runs")).resolve()

MODELS = [
    "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "Qwen/Qwen2.5-1.5B-Instruct",
    "Qwen/Qwen2.5-7B-Instruct",
    "meta-llama/Meta-Llama-3-8B-Instruct",
    "meta-llama/Meta-Llama-3-70B-Instruct",
    "Qwen/Qwen2.5-72B-Instruct",
]

app = Flask(__name__, template_folder=str(ROOT / "templates"),
            static_folder=str(ROOT / "static"))
socketio = SocketIO(app, cors_allowed_origins="*", async_mode="threading")
_job_lock = threading.Lock()
_job: dict = {"proc": None, "kind": None, "cancelled": False}
LOG_DIR = Path(os.environ.get("PREDSIM_LOG_DIR", tempfile.gettempdir())) / "predsim_ui"


# ---------------------------------------------------------------- options
@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/options")
def options():
    devices = []
    for d in DeviceType:
        hw = HWConf.create(d)
        devices.append({
            "value": d.value, "memory_gb": hw.npu_memory / 1e9,
            "tflops_fp16": hw.npu_flops_fp16 / 1e12,
            "hbm_gbps": hw.local_memory_bandwidth / 1e9,
            "intra_gbps": hw.intra_node_bandwidth / 1e9,
            "inter_gbps": hw.inter_node_bandwidth / 1e9,
        })
    return jsonify({"devices": devices, "models": MODELS,
                    "workloads": _workload_list(), "gpus": _gpus(),
                    **_profile_options()})


def _profile_options() -> dict:
    clear_cache()  # pick up a profile measured since the last request
    return {"gpu_profiles": gpu_profiles(), "gpu_default": GPU_DEFAULT,
            "host_profiles": host_profiles(), "local_cpu": local_cpu(),
            "local_host_profile": local_host_profile(), "auto_profile": auto_profile_name(),
            "auto_name": auto_name()}


@app.get("/api/profiles")
def profiles():
    return jsonify(_profile_options())


# ---------------------------------------------------------------- runs
def _load(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


@app.get("/api/runs")
def list_runs():
    out = []
    for p in sorted(RUNS_DIR.glob("*.json"), reverse=True):
        if p.name.endswith(".sweep.json"):
            continue
        try:
            r = _load(p)
        except (OSError, json.JSONDecodeError):
            continue
        m, s = r["metrics"], r["summary"]
        out.append({
            "id": r["id"], "label": r["label"], "created": r["created"],
            "source": r.get("source", "sim"),
            "sweep": r.get("sweep"), "config": r["config"],
            "kpi": {k: m.get(k) for k in (
                "completed", "request_throughput", "output_throughput",
                "mean_ttft_ms", "p99_ttft_ms", "mean_tpot_ms", "p99_tpot_ms",
                "mean_e2el_ms", "request_goodput")},
            "wall_seconds": s["wall_seconds"],
        })
    return jsonify(out)


@app.get("/api/runs/<run_id>")
def get_run(run_id: str):
    path = RUNS_DIR / f"{Path(run_id).name}.json"
    if not path.exists():
        abort(404)
    return jsonify(_load(path))


@app.delete("/api/runs/<run_id>")
def delete_run(run_id: str):
    path = RUNS_DIR / f"{Path(run_id).name}.json"
    if path.exists():
        path.unlink()
    return jsonify({"ok": True})


@app.get("/api/sweeps")
def list_sweeps():
    out = []
    for p in sorted(RUNS_DIR.glob("*.sweep.json"), reverse=True):
        s = _load(p)
        runs = []
        for rid in s["runs"]:
            rp = RUNS_DIR / f"{rid}.json"
            if rp.exists():
                r = _load(rp)
                runs.append({"id": rid, "value": r["sweep"]["value"],
                             "metrics": r["metrics"], "summary": r["summary"]})
        out.append({**s, "points": runs})
    return jsonify(out)


# ---------------------------------------------------------------- launching
SIM_KNOBS = GPU_KEYS + HOST_KEYS  # simulator calibration (form key -> CLI flag)


def _workload_args(cfg: dict) -> list[str]:
    """Arguments shared by the simulator and `vllm bench serve` (via real.py)."""
    a = ["--num-prompts", str(cfg.get("num_prompts", 200)),
         "--seed", str(cfg.get("seed", 0))]
    rate = float(cfg.get("request_rate") or 0)
    a += ["--request-rate", str(rate) if rate > 0 else "inf",
          "--burstiness", str(cfg.get("burstiness", 1.0))]
    if cfg.get("max_concurrency"):
        a += ["--max-concurrency", str(int(cfg["max_concurrency"]))]
    if workloads.get(cfg.get("dataset") or "random").kind == "random":
        a += ["--dataset-name", "random",
              "--random-input-len", str(cfg.get("input_len", 512)),
              "--random-output-len", str(cfg.get("output_len", 128)),
              "--random-range-ratio", str(cfg.get("range_ratio", 0.0))]
        if cfg.get("prefix_len"):
            a += ["--random-prefix-len", str(int(cfg["prefix_len"]))]
    else:
        a += workloads.bench_args(cfg["dataset"], cfg.get("output_len"))
    slo = [f"{k}:{cfg[f'slo_{k}']}" for k in ("ttft", "tpot", "e2el")
           if cfg.get(f"slo_{k}")]
    if slo:
        a += ["--goodput", *slo]
    return a


def _label(cfg: dict, side: str) -> list[str]:
    if not cfg.get("label"):
        return []
    return ["--label", f"{cfg['label']} ({side})" if cfg.get("mode") == "both" else cfg["label"]]


def _cli_args(cfg: dict, profile_defaults: tuple[str, ...] = ()) -> list[str]:
    """``profile_defaults``: calibration keys left to the profiles (not passed), so a
    sweep over ``device`` / ``host_profile`` picks up each value's own profile."""
    # GPU profile of the device + host CPU profile (both editable in the form's
    # calibration section; every value is passed explicitly).
    host = cfg.get("host_profile") or NONE
    if host == AUTO:  # this machine's measured profile (``_measure_first`` measures it)
        host = auto_profile_name() or NONE
    if host not in host_profiles():
        host = NONE
    cal = calibration(cfg["device"], host)
    cal.update({k: cfg[k] for k in cal if cfg.get(k) not in (None, "")})
    a = ["--model", cfg["model"], "--device", cfg["device"], "--host-profile", host,
         "--number-of-ranks", str(cfg.get("nodes", 1)),
         "--npus-per-rank", str(cfg.get("npus_per_node", 8)),
         "--tp", str(cfg.get("tp", 1)), "--pp", str(cfg.get("pp", 1)),
         "--gpu-memory-utilization", str(cfg.get("gpu_memory_utilization", 0.9)),
         "--runs-dir", str(RUNS_DIR)]
    for key, flag in (("max_num_batched_tokens", "--max-num-batched-tokens"),
                      ("max_num_seqs", "--max-num-seqs"),
                      ("max_model_len", "--max-model-len")):
        if cfg.get(key):
            a += [flag, str(int(cfg[key]))]
    if not cfg.get("prefix_caching", True):
        a.append("--no-prefix-caching")
    if cfg.get("expert_parallel"):
        a.append("--enable-expert-parallel")
    for key in SIM_KNOBS:
        if key not in profile_defaults:
            a += [f"--{key.replace('_', '-')}", str(cal[key])]
    if cfg.get("async_scheduling", True):
        a.append("--async-scheduling")
    return a + _workload_args(cfg) + _label(cfg, "sim")


def _measure_argv(cfg: dict, force: bool = False) -> list[str]:
    return ["vllm_sim.calibrate_serving", "auto", "--model", cfg["model"],
            "--device", cfg["device"], *(["--force"] if force else [])]


def _measure_first(cfg: dict, sim_step: tuple) -> list:
    """With the ``auto`` host profile not measured yet: a measuring step, then the
    simulation, whose arguments are built only after the measurement."""
    if cfg.get("host_profile") != AUTO or auto_profile_name():
        return [(sim_step[0], sim_step[1]())]
    def after(emit, cancelled):
        clear_cache()
        return sim_step[1]()
    return [("measure", _measure_argv(cfg)), (sim_step[0], after)]


# ---------------------------------------------------------------- real vLLM server
# A server nobody used for this long is stopped, so it does not hold GPU memory on a
# shared machine (0 disables). Kept warm in between: the next run starts at once.
SERVER_IDLE_STOP_S = float(os.environ.get("PREDSIM_SERVER_IDLE_MIN", 10)) * 60


class ServerManager:
    """One `vllm serve` process started by the UI, reused while its config is unchanged.
    It is stopped after ``SERVER_IDLE_STOP_S`` without a run using it."""

    def __init__(self):
        self.proc: subprocess.Popen | None = None
        self.key: dict | None = None
        self.log_path: Path | None = None
        self.base_url: str | None = None
        self.lock = threading.Lock()
        self.in_use = False  # a run is starting or benchmarking it
        self.last_used = time.time()
        self.idle_stopped = False  # the last server was stopped for being idle

    @staticmethod
    def key_of(cfg: dict) -> dict:
        return {"model": cfg["model"], "gpus": str(cfg["real_gpus"]).replace(" ", ""),
                "async_scheduling": bool(cfg.get("async_scheduling", True)),
                "tp": int(cfg.get("tp") or 1), "pp": int(cfg.get("pp") or 1),
                "gpu_memory_utilization": float(cfg.get("gpu_memory_utilization") or 0.9),
                "max_num_seqs": cfg.get("max_num_seqs"),
                "max_num_batched_tokens": cfg.get("max_num_batched_tokens"),
                "max_model_len": cfg.get("max_model_len"),
                "prefix_caching": bool(cfg.get("prefix_caching", True)),
                "expert_parallel": bool(cfg.get("expert_parallel"))}

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def release(self) -> None:
        """A run that used the server ended: the idle timer starts now."""
        with self.lock:
            if self.in_use:
                self.in_use, self.last_used = False, time.time()

    def idle_stop_in(self) -> float | None:
        """Seconds until the idle stop, or None (no server, in use, or disabled)."""
        if not SERVER_IDLE_STOP_S or not self.alive() or self.in_use:
            return None
        return max(0.0, self.last_used + SERVER_IDLE_STOP_S - time.time())

    def stop_if_idle(self) -> bool:
        with self.lock:
            left = self.idle_stop_in()
            if left is None or left > 0:
                return False
            proc, self.proc, self.key = self.proc, None, None
            self.idle_stopped = True
        self._kill(proc)
        return True

    def status(self) -> dict:
        left = self.idle_stop_in()
        return {"running": self.alive(), "config": self.key if self.alive() else None,
                "idle_stop_in": None if left is None else round(left),
                "idle_stopped": self.idle_stopped and not self.alive(),
                "base_url": self.base_url if self.alive() else None,
                "pid": self.proc.pid if self.alive() else None,
                "log": str(self.log_path) if self.log_path else None,
                "log_tail": self.tail(15)}

    def tail(self, n: int = 40) -> str:
        if not self.log_path or not self.log_path.exists():
            return ""
        with open(self.log_path, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 16384))
            return "\n".join(f.read().decode(errors="replace").splitlines()[-n:])

    def stop(self) -> None:
        with self.lock:
            proc, self.proc, self.key = self.proc, None, None
            self.in_use = False
        self._kill(proc)

    @staticmethod
    def _kill(proc: subprocess.Popen | None) -> None:
        if proc is None or proc.poll() is not None:
            return
        try:  # the server runs in its own session: stop its whole process group (only ours)
            os.killpg(proc.pid, signal.SIGINT)
            proc.wait(timeout=30)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

    def ensure(self, cfg: dict, emit, cancelled) -> str:
        """Start (or reuse) a server for ``cfg``; return its base URL."""
        key = self.key_of(cfg)
        with self.lock:  # from here the idle stop leaves it alone, until release()
            self.in_use, self.idle_stopped = True, False
        if self.alive() and self.key == key and _healthy(self.base_url):
            emit(f"Reusing the vLLM server on GPU {key['gpus']} (pid {self.proc.pid}).")
            return self.base_url
        if self.alive():
            emit("Settings changed: restarting the vLLM server…")
            self.stop()
        port = _free_port()
        base = f"http://localhost:{port}"
        vllm_bin = Path(sys.executable).parent / "vllm"
        cmd = [str(vllm_bin) if vllm_bin.exists() else "vllm", "serve", key["model"],
               "--port", str(port), "--tensor-parallel-size", str(key["tp"]),
               "--pipeline-parallel-size", str(key["pp"]),
               "--gpu-memory-utilization", str(key["gpu_memory_utilization"])]
        for k in ("max_num_seqs", "max_num_batched_tokens", "max_model_len"):
            if key[k]:
                cmd += [f"--{k.replace('_', '-')}", str(int(key[k]))]
        if not key["prefix_caching"]:
            cmd.append("--disable-prefix-caching")
        cmd.append("--async-scheduling" if key["async_scheduling"] else "--no-async-scheduling")
        if key["expert_parallel"]:
            cmd.append("--enable-expert-parallel")
        env = {k: v for k, v in os.environ.items() if k != "PREDSIM_ENABLE"}
        env.update(CUDA_VISIBLE_DEVICES=key["gpus"], VLLM_SERVER_DEV_MODE="1",
                   PYTHONUNBUFFERED="1")
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        self.log_path = LOG_DIR / f"vllm_serve_{port}.log"
        with open(self.log_path, "w") as log:
            log.write("$ CUDA_VISIBLE_DEVICES=%s %s\n" % (key["gpus"], " ".join(cmd)))
            log.flush()
            proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env,
                                    start_new_session=True)
        with self.lock:
            self.proc, self.key, self.base_url = proc, key, base
            self.in_use = True
        t0 = time.time()
        while not _healthy(base):
            if cancelled():
                self.stop()
                raise RuntimeError("cancelled")
            if proc.poll() is not None:
                with self.lock:
                    self.proc, self.key = None, None
                raise RuntimeError(f"vllm serve exited with code {proc.returncode}:\n"
                                   + self.tail())
            if time.time() - t0 > 1200:
                self.stop()
                raise RuntimeError("vllm serve did not become ready in 20 min:\n" + self.tail())
            last = self.tail(1).strip()
            emit(f"Starting vLLM server on GPU {key['gpus']} ({time.time() - t0:.0f} s): "
                 f"{last[-160:]}")
            time.sleep(2)
        emit(f"vLLM server ready in {time.time() - t0:.0f} s.")
        return base


def _healthy(base: str) -> bool:
    try:
        with urllib.request.urlopen(base + "/health", timeout=2) as r:
            return r.status == 200
    except OSError:
        return False


def _free_port(start: int = 8100) -> int:
    for port in range(start, start + 200):
        with socket.socket() as sk:
            if sk.connect_ex(("127.0.0.1", port)) != 0:
                return port
    raise RuntimeError("no free port for the vLLM server")


SERVER = ServerManager()


def _idle_watchdog() -> None:
    while True:
        time.sleep(15)
        try:
            if SERVER.stop_if_idle():
                print(f"Stopped the idle vLLM server ({SERVER_IDLE_STOP_S / 60:g} min unused).",
                      flush=True)
                socketio.emit("server", SERVER.status())
        except Exception as e:  # noqa: BLE001 - keep the watchdog alive
            print(f"idle watchdog: {e}", flush=True)


def _shutdown() -> None:
    proc = _job.get("proc")
    if proc is not None and proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    SERVER.stop()


atexit.register(_shutdown)


def _gpus() -> list[dict]:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,utilization.gpu",
             "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    rows = []
    for line in out.strip().splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) == 5:
            i, name, used, total, util = parts
            rows.append({"index": int(i), "name": name, "device": device_type_of(name),
                         "mem_used_mb": float(used),
                         "mem_total_mb": float(total), "util": float(util)})
    return rows


def _real_args(cfg: dict, base_url: str) -> list[str]:
    # Same device name as the simulated run (``_prepare_real`` checked that these GPUs
    # are of this type). Every run starts from an empty prefix cache, like a fresh
    # simulated engine.
    return ["--model", cfg["model"], "--base-url", base_url, "--device-name", cfg["device"],
            "--tp", str(cfg.get("tp", 1)), "--pp", str(cfg.get("pp", 1)),
            "--runs-dir", str(RUNS_DIR), "--progress", "--reset-prefix-cache",
            *_workload_args(cfg), *_label(cfg, "real")]


def _prepare_real(cfg: dict) -> str | None:
    """Check that the form's hardware exists on this machine; pick the GPUs.
    Returns an error message, or None (and sets ``cfg["real_gpus"]``)."""
    local = [g for g in _gpus() if device_type_of(g["name"]) == cfg["device"]]
    if not local:
        have = sorted({g["name"].replace("NVIDIA ", "") for g in _gpus()}) or ["no GPUs"]
        return (f"{cfg['device']} is not available on this machine ({', '.join(have)}): "
                "it can only be simulated.")
    n = int(cfg.get("tp") or 1) * int(cfg.get("pp") or 1)
    if int(cfg.get("nodes") or 1) != 1:
        return "A real run uses this machine only: set Nodes to 1."
    if n > len(local):
        return f"TP × PP = {n} devices, but this machine has {len(local)} {cfg['device']}."
    if int(cfg.get("npus_per_node") or 8) != len(local):
        return (f"This machine has {len(local)} devices per node: set Devices / node to "
                f"{len(local)} so the simulator models the same topology.")
    chosen = [int(x) for x in str(cfg.get("real_gpus") or "").split(",") if x.strip().isdigit()]
    if not chosen:  # least-loaded GPUs of the right type
        chosen = sorted(g["index"] for g in sorted(local, key=lambda g: g["mem_used_mb"])[:n])
    idx = {g["index"] for g in local}
    if len(chosen) != n or not set(chosen) <= idx:
        return f"Pick exactly {n} {cfg['device']} GPU(s) for TP {cfg.get('tp', 1)} × PP {cfg.get('pp', 1)}."
    # vLLM refuses to start unless gpu_memory_utilization × total is free on every GPU;
    # check now instead of failing a minute into startup. Memory held by our own server
    # does not count: it is stopped before a new one starts.
    ours = set(SERVER.key["gpus"].split(",")) if SERVER.alive() and SERVER.key else set()
    gmu = float(cfg.get("gpu_memory_utilization") or 0.9)
    by_idx = {g["index"]: g for g in local}
    short = [f"GPU {i}: {(by_idx[i]['mem_total_mb'] - by_idx[i]['mem_used_mb']) / 1024:.1f} GB free"
             for i in chosen if str(i) not in ours
             and by_idx[i]["mem_total_mb"] - by_idx[i]["mem_used_mb"] < gmu * by_idx[i]["mem_total_mb"]]
    if short:
        return (f"Not enough free GPU memory for GPU memory utilization {gmu} "
                f"({gmu * by_idx[chosen[0]]['mem_total_mb'] / 1024:.1f} GB needed per GPU): "
                + "; ".join(short) + ". Pick other GPUs, lower GPU memory utilization, "
                "or stop the process using them (see nvidia-smi).")
    cfg["real_gpus"] = ",".join(map(str, chosen))
    return None


def _launch(kind: str, steps: list, mode: str = "sim"):
    """Run ``steps`` in a background thread. A step is ``(phase, argv)`` for a
    child process (``python -m <argv>``) or ``(phase, callable)``; a callable
    returns the argv of the next step, or None."""
    if not _job_lock.acquire(blocking=False):
        return jsonify({"error": "a job is already running"}), 409
    _job.update(kind=kind, cancelled=False)

    def emit_log(text):
        socketio.emit("log", {"text": text})

    def run_child(phase: str, argv: list[str], result: dict) -> None:
        cmd = [sys.executable, "-m", *argv]
        env = {**os.environ, "PYTHONUNBUFFERED": "1"}
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                bufsize=1, env=env, start_new_session=True)
        _job["proc"] = proc
        tail: list[str] = []
        for line in proc.stdout:
            line = line.rstrip()
            tail = (tail + [line])[-40:]
            if phase == "measure" and not line.startswith(("PROGRESS ", "(", "W1", "INFO", "tip:")):
                emit_log(line)
            if line.startswith("PROGRESS "):
                done, total = line.split()[1].split("/")
                socketio.emit("progress", {"done": int(done), "total": int(total),
                                           "phase": phase, "text": line})
            elif line.startswith("SWEEP ") or line.startswith(("WARNING", "Prefix cache")):
                emit_log(line)
            elif line.startswith(("RUN_ID ", "SWEEP_ID ")):
                result["ids"][phase] = result["id"] = line.split()[1]
        proc.wait()
        _job["proc"] = None
        if _job["cancelled"]:
            raise RuntimeError("cancelled")
        if proc.returncode != 0:
            raise RuntimeError(f"{phase} failed (exit {proc.returncode}):\n" + "\n".join(tail))

    def pump():
        result = {"kind": kind, "mode": mode, "ok": False, "id": None, "ids": {}}
        try:
            pending = list(steps)
            while pending:
                phase, step = pending.pop(0)
                if _job["cancelled"]:
                    raise RuntimeError("cancelled")
                socketio.emit("phase", {"phase": phase})
                if callable(step):
                    nxt = step(emit_log, lambda: _job["cancelled"])
                    if nxt:
                        pending.insert(0, (phase, nxt))
                else:
                    run_child(phase, step, result)
            result["ok"] = True
        except Exception as e:  # noqa: BLE001 - reported to the browser
            result["error"] = str(e)
        finally:
            if mode in ("real", "both"):
                SERVER.release()
            _job.update(proc=None, kind=None)
            _job_lock.release()
            socketio.emit("finished", result)

    threading.Thread(target=pump, daemon=True).start()
    return jsonify({"started": kind, "mode": mode})


def _real_step(cfg: dict):
    def step(emit, cancelled):
        base = SERVER.ensure(cfg, emit, cancelled)
        return ["vllm_sim.real", *_real_args(cfg, base)]
    return step


# ---------------------------------------------------------------- workloads
_downloads: dict[str, str] = {}  # workload -> "downloading" | error message
_downloads_lock = threading.Lock()


def _workload_list() -> list[dict]:
    with _downloads_lock:
        state = dict(_downloads)
    return [{**w, "downloading": state.get(w["key"]) == "downloading",
             "error": None if state.get(w["key"]) in (None, "downloading") else state[w["key"]]}
            for w in workloads.catalog()]


@app.get("/api/workloads")
def list_workloads():
    return jsonify(_workload_list())


@app.post("/api/workloads/<key>/download")
def download_workload(key: str):
    """Download a workload to this machine in the background; poll /api/workloads."""
    try:
        w = workloads.get(key)
    except KeyError as exc:
        return jsonify({"error": exc.args[0]}), 404
    with _downloads_lock:
        if _downloads.get(w.key) == "downloading" or workloads.is_available(w.key):
            return jsonify({"ok": True})
        _downloads[w.key] = "downloading"

    def work():
        try:
            workloads.download(w.key)
            result = None
        except Exception as exc:  # noqa: BLE001  (reported to the browser)
            result = f"download failed: {exc}"
        with _downloads_lock:
            if result:
                _downloads[w.key] = result
            else:
                _downloads.pop(w.key, None)

    threading.Thread(target=work, name=f"download-{w.key}", daemon=True).start()
    return jsonify({"ok": True})


def _workload_error(cfg: dict) -> str | None:
    try:
        w = workloads.get(cfg.get("dataset") or "random")
    except KeyError as exc:
        return exc.args[0]
    if not workloads.is_available(w.key):
        return f"Workload {w.label} is not downloaded yet ({w.size}). Download it first."
    return None


@app.post("/api/run")
def run():
    cfg = request.get_json()
    mode = cfg.get("mode", "sim")
    err = _workload_error(cfg)
    if err:
        return jsonify({"error": err}), 409
    if mode in ("real", "both"):
        err = _prepare_real(cfg)
        if err:
            return jsonify({"error": err}), 400
    steps = []
    if mode in ("sim", "both"):
        steps += _measure_first(cfg, ("sim", lambda: ["vllm_sim.cli", "bench", *_cli_args(cfg)]))
    if mode in ("real", "both"):
        steps.append(("real", _real_step(cfg)))
    if not steps:
        return jsonify({"error": f"unknown mode {mode!r}"}), 400
    return _launch("run", steps, mode)


@app.post("/api/sweep")
def sweep():
    cfg = request.get_json()
    err = _workload_error(cfg)
    if err:
        return jsonify({"error": err}), 409
    keep = {"device": GPU_KEYS, "host_profile": HOST_KEYS}.get(cfg.get("sweep_param"), ())
    return _launch("sweep", _measure_first(cfg, ("sim", lambda: [
        "vllm_sim.cli", "sweep", *_cli_args(cfg, keep), "--param", cfg["sweep_param"],
        "--values", cfg["sweep_values"]])))


@app.post("/api/measure-host")
def measure_host():
    """Measure (again) this machine's host profile: no-op vLLM server, no GPU."""
    cfg = request.get_json()
    return _launch("measure", [("measure", _measure_argv(cfg, force=True))])


@app.post("/api/cancel")
def cancel():
    _job["cancelled"] = True
    proc = _job.get("proc")
    if proc is not None and proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    return jsonify({"ok": True})


@app.get("/api/gpus")
def gpus():
    return jsonify(_gpus())


@app.get("/api/server")
def server_status():
    return jsonify(SERVER.status())


@app.post("/api/server/stop")
def server_stop():
    if _job.get("kind"):
        return jsonify({"error": "a job is running"}), 409
    SERVER.stop()
    return jsonify(SERVER.status())


# ---------------------------------------------------------------- placement
# transformers' lazy top-level module is not thread-safe while it is first
# imported: concurrent requests (the Configure form fires /api/placement and
# /api/estimate from Flask's request threads) can see a half-initialised module
# and fail with "cannot import name 'AutoConfig'". Serialise the import and the
# config loads, and warm the import up at start-up (see _warm_up).
_hf_lock = threading.Lock()


def _auto_config():
    with _hf_lock:
        from transformers import AutoConfig
    return AutoConfig


def _warm_up() -> None:
    try:
        _auto_config()
    except Exception as e:  # noqa: BLE001 - surfaced again on first use
        print(f"PredSim UI: transformers import failed: {e}", file=sys.stderr)


@lru_cache(maxsize=32)
def _model_spec(model: str):
    """ModelSpec from the model's HF config (weights are never downloaded)."""
    from vllm_sim.model_spec import ModelSpec
    AutoConfig = _auto_config()
    try:
        with _hf_lock:
            hf = AutoConfig.from_pretrained(model)
    except Exception as e:  # noqa: BLE001 - unknown / gated / offline model
        raise ValueError(f"Cannot load the config of {model!r}: {e}") from e
    text = getattr(hf, "get_text_config", lambda: hf)()
    q = getattr(hf, "quantization_config", None) or {}
    method = str(q.get("quant_method", "") if isinstance(q, dict)
                 else getattr(q, "quant_method", "")).lower()
    spec = ModelSpec.from_hf_config(text)
    bits = q.get("bits", None) if isinstance(q, dict) else getattr(q, "bits", None)
    if method in ("awq", "gptq", "mxfp4", "nvfp4", "bitsandbytes") or bits == 4:
        spec = __import__("dataclasses").replace(spec, weight_bytes=0.5)
    elif method:
        spec = __import__("dataclasses").replace(spec, weight_bytes=1)
    return spec


def _sim_settings(cfg: dict):
    from vllm_sim.settings import SimSettings
    return SimSettings(device=cfg["device"], number_of_ranks=int(cfg.get("nodes") or 1),
                       npus_per_rank=int(cfg.get("npus_per_node") or 8),
                       tp=int(cfg.get("tp") or 1), pp=int(cfg.get("pp") or 1),
                       compute_util=float(cfg.get("compute_util") or 0.6),
                       mem_bw_util=float(cfg.get("mem_bw_util") or 0.8),
                       expert_parallel=bool(cfg.get("expert_parallel")))


@app.post("/api/placement")
def placement():
    """Device/node layout and per-device memory for the Configure form."""
    from vllm_sim.hw_config import HardwareTopology
    from vllm_sim.placement import Placement, parallelism_errors

    cfg = request.get_json()
    try:
        spec = _model_spec(cfg["model"])
    except ValueError as e:
        return jsonify({"errors": [str(e)]})
    try:
        tp, pp = int(cfg.get("tp") or 1), int(cfg.get("pp") or 1)
        topo = HardwareTopology.create(int(cfg.get("nodes") or 1),
                                       int(cfg.get("npus_per_node") or 8),
                                       device_type=DeviceType(cfg["device"]))
    except (ValueError, KeyError) as e:
        return jsonify({"errors": [str(e)]})
    ep = bool(cfg.get("expert_parallel"))
    errors = parallelism_errors(spec, topo, tp, pp, ep)
    if errors:
        return jsonify({"errors": errors, "invalid_layout": True})
    from vllm_sim.settings import SimSettings
    out = Placement(spec, topo, tp=tp, pp=pp, expert_parallel=ep).summary(
        float(cfg.get("gpu_memory_utilization") or 0.9),
        SimSettings.activation_reserve_bytes)
    out["model"] = cfg["model"]
    out["params_b"] = spec.num_params() / 1e9
    out["weight_bytes"] = spec.weight_bytes
    out["max_model_len"] = int(cfg.get("max_model_len") or spec.max_model_len)
    return jsonify(out)


# ---------------------------------------------------------------- quick estimate
@app.post("/api/estimate")
def estimate():
    """Closed-form TTFT/TBT estimate (no scheduler), for quick what-ifs."""
    from vllm_sim.cost_model import ChunkContext, CostModel

    cfg = request.get_json()
    try:
        spec = _model_spec(cfg["model"])
        st = _sim_settings(cfg)
        cm = CostModel(spec, st.topology(), tp=st.tp, pp=st.pp,
                       expert_parallel=st.expert_parallel,
                       chunk_size=int(cfg.get("max_num_batched_tokens") or 8192))
        cm.placement.kv_capacity_tokens(float(cfg.get("gpu_memory_utilization") or 0.9),
                                        st.activation_reserve_bytes)
    except ValueError as e:  # invalid TP/PP layout or model does not fit
        return jsonify({"error": str(e)}), 400
    rows = []
    for bs in (1, 8, 32, 128):
        r = cm.estimate_cost_of(ChunkContext(
            stage="None", batch_size=bs, chunk_size_act=int(cfg.get("input_len", 512)),
            output_length=int(cfg.get("output_len", 128))))
        rows.append({"batch_size": bs, **{k: (None if isinstance(v, float) and
                                               not math.isfinite(v) else v)
                                          for k, v in r.items()}})
    return jsonify(rows)


if __name__ == "__main__":
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))  # run atexit: stop our vLLM server
    if SERVER_IDLE_STOP_S:
        threading.Thread(target=_idle_watchdog, daemon=True).start()
    port = int(os.environ.get("PORT", 5000))
    # Local only by default: the UI can start `vllm serve` on this machine's
    # GPUs and has no authentication. Set HOST=0.0.0.0 to listen on all
    # interfaces, only on a trusted network.
    host = os.environ.get("HOST", "127.0.0.1")
    print(f"PredSim UI on http://{host}:{port}  (runs: {RUNS_DIR})")
    threading.Thread(target=_warm_up, name="warm-up", daemon=True).start()
    socketio.run(app, host=host, port=port, allow_unsafe_werkzeug=True)

# Copyright (c) 2025 The vLLM-Sim authors
# SPDX-License-Identifier: GPL-3.0-only
"""Simulator calibration: a GPU profile and a host (CPU) profile.

These are not run parameters: they describe how the simulator models the
hardware and the serving stack around it. They come in two independent parts
so any simulated device can be combined with any host CPU:

* **GPU profile** (per device type, ``profiles/gpu/<device>.json``): model
  execution. Achievable fraction of the datasheet roofline (``compute_util``,
  ``mem_bw_util``, ``attn_bw_util``), the per-step cost of the GPU worker that
  async scheduling does not hide (``step_overhead_*``: input preparation,
  sampling, launches; optionally measured per decoder layer, the
  ``worker_overhead`` section, see ``gpu_worker_overhead``), the slow first step after an idle period
  (``idle_wakeup_floor_ms``) and, optionally, measured collective / PP-transfer
  times of the machine (``comm``, see ``gpu_comm``). Measuring these needs the GPU.
* **Host profile** (per CPU, ``profiles/host/<name>.json``): vLLM's API server
  on the host CPU (``frontend_*``: HTTP, tokenization, detokenization,
  streaming, as fixed latency and as a FIFO queue). Measured without a GPU by
  ``--host-profile auto`` (``calibrate_serving auto``); the engine's own
  control plane is far smaller (0.15-0.4 ms per step on a Xeon Gold 5320T).

Profiles are fitted with ``python -m vllm_sim.calibrate_serving``. Profiles
measured by ``auto`` are kept in ``~/.cache/vllm_sim/profiles`` (or
``$PREDSIM_PROFILE_CACHE``). Extra profile directories can be listed in
``PREDSIM_PROFILES`` (``os.pathsep`` separated, each with ``gpu/`` and
``host/`` subdirectories); later directories override earlier ones.
"""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

GPU_DEFAULT = {"compute_util": 0.6, "mem_bw_util": 0.8, "attn_bw_util": 0.0,
               "idle_wakeup_floor_ms": 0.0, "step_overhead_ms": 0.0,
               "step_overhead_us_per_seq": 0.0, "step_overhead_max_seqs": 0}
HOST_NONE = {
    "frontend_in_ms": 0.0, "frontend_in_us_per_token": 0.0,
    "frontend_out_ms": 0.0, "frontend_service_ms": 0.0, "frontend_service_us_per_token": 0.0,
    "frontend_us_per_output_token": 0.0,
}
GPU_KEYS = tuple(GPU_DEFAULT)
HOST_KEYS = tuple(HOST_NONE)
NONE = "none"  # built-in host profile: no serving overheads (GPU time only)
AUTO = "auto"  # this machine's host profile, measured on first use

# Kept for callers that want everything at once.
DEFAULT = {**GPU_DEFAULT, **HOST_NONE}

# nvidia-smi product name (substring) -> simulated device type.
GPU_NAMES = {"A6000": "Nvidia_A6000", "A100": "Nvidia_A100", "H800": "Nvidia_H800",
             "H20": "Nvidia_H20"}


def cache_dir() -> Path:
    """Where measured (``auto``) profiles are written."""
    return Path(os.environ.get("PREDSIM_PROFILE_CACHE")
                or Path.home() / ".cache" / "vllm_sim" / "profiles")


def _dirs() -> list[Path]:
    dirs = [Path(__file__).parent / "profiles", cache_dir()]
    dirs += [Path(p) for p in os.environ.get("PREDSIM_PROFILES", "").split(os.pathsep) if p]
    return dirs


def clear_cache() -> None:
    gpu_profiles.cache_clear()
    host_profiles.cache_clear()


def _load(kind: str, key: str) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for d in _dirs():
        for f in sorted((d / kind).glob("*.json")):
            try:
                prof = json.loads(f.read_text())
            except (OSError, json.JSONDecodeError):
                continue
            out[prof.get(key) or f.stem] = prof
    return out


@lru_cache(maxsize=1)
def gpu_profiles() -> dict[str, dict]:
    """device type -> profile ({"device", "description", "fitted", "values"})."""
    return _load("gpu", "device")


@lru_cache(maxsize=1)
def host_profiles() -> dict[str, dict]:
    """profile name -> profile ({"name", "cpu", "description", "fitted", "values"}).
    Always contains the built-in ``none`` profile."""
    profs = {NONE: {"name": NONE, "cpu": None, "values": dict(HOST_NONE),
                    "description": "No serving overheads: GPU time only."}}
    profs.update(_load("host", "name"))
    return profs


def gpu_calibration(device: str) -> dict:
    """compute / memory / attention efficiency for ``device`` (defaults if unfitted)."""
    prof = gpu_profiles().get(device)
    return {**GPU_DEFAULT, **({k: prof["values"][k] for k in GPU_KEYS if k in prof["values"]}
                              if prof else {})}


def gpu_comm(device: str) -> dict | None:
    """Measured collective / send-recv times of ``device``'s machine (the GPU
    profile's ``comm`` section), or None. Used by ``placement.Placement``
    instead of the datasheet link model for groups inside one node.
    ``PREDSIM_COMM_PROFILE=0`` disables it (analytic model)."""
    if os.environ.get("PREDSIM_COMM_PROFILE", "1") in ("0", "false", "no", "off"):
        return None
    prof = gpu_profiles().get(device)
    return (prof or {}).get("comm")


def gpu_worker_overhead(device: str) -> dict | None:
    """Measured fixed per-step cost of the GPU worker (the GPU profile's
    ``worker_overhead`` section: ``{"layer_us", "step_ms"}``), or None. It
    replaces ``step_overhead_ms`` with ``step_ms + layer_us * layers``: a cost
    per decoder layer per step, the same at every TP size (fitted and tested
    on held-out models).
    ``PREDSIM_WORKER_PROFILE=0`` disables it."""
    if os.environ.get("PREDSIM_WORKER_PROFILE", "1") in ("0", "false", "no", "off"):
        return None
    prof = gpu_profiles().get(device)
    return (prof or {}).get("worker_overhead")


def worker_fixed_ms(table: dict, layers: int) -> float:
    """Fixed per-step worker cost (ms) of a model with `layers` decoder layers."""
    return table.get("step_ms", 0.0) + table["layer_us"] * layers / 1e3


def host_calibration(name: str | None) -> dict:
    """Serving-overhead values of host profile ``name`` (``none``/None: all zero;
    ``auto``: this machine's measured profile, which must exist)."""
    if not name or name == NONE:
        return dict(HOST_NONE)
    if name == AUTO:
        name = auto_profile_name()
        if name is None:
            raise KeyError("no measured host profile for this machine yet: run "
                           "`python -m vllm_sim.calibrate_serving auto --model <model>`")
    profs = host_profiles()
    if name not in profs:
        raise KeyError(f"unknown host profile {name!r}; known: {sorted(profs)}")
    vals = profs[name]["values"]
    return {**HOST_NONE, **{k: vals[k] for k in HOST_KEYS if k in vals}}


def calibration(device: str, host: str | None = None) -> dict:
    """GPU profile of ``device`` + host profile ``host`` as one flat dict."""
    return {**gpu_calibration(device), **host_calibration(host)}


def device_type_of(gpu_name: str) -> str | None:
    return next((d for k, d in GPU_NAMES.items() if k in gpu_name), None)


def local_cpu() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return ""


def auto_name() -> str:
    """Name of this machine's measured profile."""
    import socket
    return "auto-" + socket.gethostname()


def auto_profile_name() -> str | None:
    """This machine's measured profile, if it was measured on this CPU with the
    installed vLLM; else None (measure again)."""
    prof = host_profiles().get(auto_name())
    if not prof or prof.get("cpu") != local_cpu():
        return None
    if (prof.get("fitted") or {}).get("vllm") != _vllm_version():
        return None
    return prof["name"]


def _vllm_version() -> str:
    try:
        from importlib.metadata import version
        return version("vllm")
    except Exception:  # noqa: BLE001
        return "unknown"


def local_host_profile() -> str | None:
    """The host profile fitted on this machine's CPU model (or, for profiles that
    do not record one, on this host name), if any."""
    import socket

    cpu, host = local_cpu(), socket.gethostname()
    profs = host_profiles()
    return (next((n for n, p in profs.items()
                  if cpu and p.get("cpu") == cpu and not n.startswith("auto-")), None)
            or auto_profile_name()
            or next((n for n, p in profs.items()
                     if not p.get("cpu") and (p.get("fitted") or {}).get("host") == host), None))

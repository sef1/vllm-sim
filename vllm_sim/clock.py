# Copyright (c) 2025 The vLLM-Sim authors
# SPDX-License-Identifier: GPL-3.0-only
"""Virtual clock for discrete-event simulation of vLLM.

vLLM v1 records request timing with ``time.time()`` / ``time.monotonic()``
looked up through the module attribute ``time`` in a fixed set of modules.
``install()`` replaces that attribute in those modules (only) with a proxy
whose ``time()``/``monotonic()`` return simulated seconds. The global ``time``
module is untouched, so asyncio, threads and logging keep real time.
"""
from __future__ import annotations

import importlib
import time as _real_time
import types

# Modules whose request-timing clock calls must read simulated time.
VLLM_TIMED_MODULES = (
    "vllm.v1.engine",                    # EngineCoreEvent / EngineCoreOutputs timestamps
    "vllm.v1.core.sched.scheduler",      # SCHEDULED / PREEMPTED timestamps
    "vllm.v1.request",                   # Request.arrival_time default
    "vllm.v1.engine.input_processor",    # arrival_time default
    "vllm.v1.metrics.stats",             # IterationStats.iteration_timestamp
    "vllm.v1.engine.llm_engine",         # stats log interval
    "vllm.v1.metrics.loggers",           # throughput windows
    "vllm.v1.spec_decode.metrics",       # spec-decode log window
    "vllm.v1.core.kv_cache_metrics",     # KV block lifetime metrics
    "vllm.v1.engine.core",               # iteration elapsed_ms
)


class VirtualClock:
    """Drop-in for the ``time`` module with a settable notion of "now"."""

    def __init__(self, start: float = 0.0):
        self.now = float(start)
        # Seconds the engine sat idle before the next step (set by the driver,
        # consumed by SimWorker for the host wake-up penalty); None = busy.
        self.idle_gap: float | None = None

    # --- clock functions read by vLLM ---
    def time(self) -> float:
        return self.now

    def monotonic(self) -> float:
        return self.now

    def monotonic_ns(self) -> int:
        return int(self.now * 1e9)

    def time_ns(self) -> int:
        return int(self.now * 1e9)

    # --- simulation control ---
    def advance(self, seconds: float) -> None:
        if seconds < 0:
            raise ValueError(f"cannot advance clock by {seconds}")
        self.now += seconds

    def set(self, t: float) -> None:
        self.now = float(t)

    def __getattr__(self, name):
        # sleep, perf_counter, strftime, ... -> real time module
        return getattr(_real_time, name)


_CLOCK = VirtualClock()
_installed: dict[str, object] = {}


def get_clock() -> VirtualClock:
    return _CLOCK


def install(clock: VirtualClock | None = None) -> VirtualClock:
    """Point the vLLM timing modules at the virtual clock (idempotent)."""
    global _CLOCK
    if clock is not None:
        _CLOCK = clock
    for name in VLLM_TIMED_MODULES:
        mod = importlib.import_module(name)
        current = getattr(mod, "time", None)
        if name not in _installed:
            if not isinstance(current, types.ModuleType) or current is not _real_time:
                raise RuntimeError(
                    f"{name} no longer uses the `time` module as a module attribute "
                    f"(found {current!r}); the virtual clock cannot be installed. "
                    "Update vllm_sim.clock.VLLM_TIMED_MODULES for this vLLM version.")
            _installed[name] = current
        mod.time = _CLOCK
    return _CLOCK


def uninstall() -> None:
    for name, original in list(_installed.items()):
        importlib.import_module(name).time = original
        del _installed[name]

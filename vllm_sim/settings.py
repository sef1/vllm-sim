# Copyright (c) 2025 The vLLM-Sim authors
# SPDX-License-Identifier: GPL-3.0-only
"""Simulation settings, passed to vLLM via ``additional_config["predsim"]``."""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass, fields

from vllm_sim.hw_config import DeviceType, HardwareTopology

ENV_ENABLE = "PREDSIM_ENABLE"   # "1" activates the platform plugin
ENV_DEVICE = "PREDSIM_DEVICE"   # device for classmethods that run before config
CONFIG_KEY = "predsim"


@dataclass
class SimSettings:
    device: str = DeviceType.NVidiaH800.value
    number_of_ranks: int = 1
    npus_per_rank: int = 8
    tp: int = 1
    pp: int = 1
    compute_util: float = 0.6
    mem_bw_util: float = 0.8
    # Bandwidth efficiency of attention KV-cache reads (0 = same as mem_bw_util).
    attn_bw_util: float = 0.0
    # MoE: distribute whole experts over the TP group (vLLM
    # --enable-expert-parallel with DP=1, so EP size = tp) instead of
    # sharding every expert's intermediate dim.
    expert_parallel: bool = False
    # Interconnect what-ifs (0 = the device's datasheet value): bandwidth of
    # one device's link, each way, in GB/s, and the start-up latency of one
    # collective / transfer in microseconds.
    intra_node_gbps: float = 0.0
    inter_node_gbps: float = 0.0
    intra_node_latency_us: float = 0.0
    inter_node_latency_us: float = 0.0
    # Bytes reserved per device for activations/workspace (not KV cache).
    activation_reserve_bytes: float = 2e9
    # ---- serving overheads outside the GPU (driver.py); defaults = none ----
    # Client send -> request queued in the engine core: HTTP, JSON, rendering /
    # tokenization, frontend -> engine-core IPC. Fixed part + part per prompt token.
    frontend_in_ms: float = 0.0
    frontend_in_us_per_token: float = 0.0
    # API server as a FIFO server (one event loop): CPU time per new request
    # (fixed + per prompt token) and per streamed output token. Bursts queue
    # there; streaming load delays new requests and token delivery.
    frontend_service_ms: float = 0.0
    frontend_service_us_per_token: float = 0.0
    frontend_us_per_output_token: float = 0.0
    # Engine CPU work per step not hidden by async scheduling (scheduler,
    # input prep, sampling): fixed + per scheduled sequence.
    step_overhead_ms: float = 0.0
    step_overhead_us_per_seq: float = 0.0
    # The per-sequence term stops growing beyond this many sequences (0 = no
    # cap): measured per-step cost saturates at large batch.
    step_overhead_max_seqs: int = 0
    # Engine output -> client receives the token (IPC back, detokenize, SSE).
    # Shifts every token time: changes TTFT / E2EL, not ITL / TPOT.
    frontend_out_ms: float = 0.0
    # Host wake-up after idle (CPU power management, e.g. the `powersave`
    # governor): after the engine was idle for g seconds, its first step lasts
    # max(cost, min(cost + g, floor)). The CPU-side delay overlaps long GPU
    # work, so it matters for short prefills at low load. 0 = off.
    idle_wakeup_floor_ms: float = 0.0
    # Emulate vLLM's async scheduling (default on in `vllm serve`): step k is
    # scheduled while step k-1 runs, so a request that arrives during step k-1
    # can only join step k+1.
    async_scheduling: bool = False
    # Names of the profiles the values above came from (provenance only).
    gpu_profile: str = ""
    host_profile: str = ""
    # `vllm serve` with this worker as a no-op executor (steps return at once,
    # nothing is priced): measures vLLM's CPU control plane without a GPU.
    noop: bool = False
    # With noop: busy-wait for each step's priced time instead of returning at
    # once (the GPU's timing without a GPU; see calibrate_serving --server noop).
    noop_spin: bool = False

    def __post_init__(self):
        DeviceType(self.device)  # validate early
        if self.tp < 1 or self.pp < 1:
            raise ValueError("tp and pp must be >= 1")
        if self.tp * self.pp > self.number_of_ranks * self.npus_per_rank:
            raise ValueError(
                f"tp*pp={self.tp * self.pp} exceeds the "
                f"{self.number_of_ranks}x{self.npus_per_rank} simulated devices")

    def topology(self) -> HardwareTopology:
        topo = HardwareTopology.create(
            number_of_ranks=self.number_of_ranks,
            npus_per_rank=self.npus_per_rank,
            device_type=DeviceType(self.device),
            compute_util=self.compute_util,
            mem_bw_util=self.mem_bw_util,
        )
        hw = topo.hw_conf  # HWConf keeps bidirectional bandwidths (see link_bw)
        if self.intra_node_gbps > 0:
            hw.intra_node_bandwidth = 2 * self.intra_node_gbps * 1e9
        if self.inter_node_gbps > 0:
            hw.inter_node_bandwidth = 2 * self.inter_node_gbps * 1e9
        if self.intra_node_latency_us > 0:
            hw.intra_node_latency = self.intra_node_latency_us * 1e-6
        if self.inter_node_latency_us > 0:
            hw.inter_node_latency = self.inter_node_latency_us * 1e-6
        return topo

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict | None) -> "SimSettings":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in (d or {}).items() if k in names})

    @classmethod
    def from_vllm_config(cls, vllm_config) -> "SimSettings":
        extra = vllm_config.additional_config or {}
        if isinstance(extra, dict) and CONFIG_KEY in extra:
            return cls.from_dict(extra[CONFIG_KEY])
        return cls(device=os.environ.get(ENV_DEVICE, cls.device))

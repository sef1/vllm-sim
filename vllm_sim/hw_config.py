# Copyright (c) 2025 The vLLM-Sim authors
# SPDX-License-Identifier: GPL-3.0-only

from dataclasses import dataclass
from typing import Optional
from enum import Enum


class DeviceType(Enum):
    ASCEND910B2_376T_64G = "Ascend_910b2"
    ASCEND910B4 = "Ascend_910b4"
    ASCEND910B3_313T_64G = "Ascend_910b3"
    ASCEND910C = "Ascend_910c"
    NVidiaA100 = "Nvidia_A100"
    NVidiaA6000 = "Nvidia_A6000"
    NVidiaH800 = "Nvidia_H800"
    NVidiaH20 = "Nvidia_H20"


@dataclass
class HWConf:
    npu_memory: float
    npu_flops_fp16: float
    npu_flops_int8: float
    vec_flops: float
    # Interconnect bandwidths are datasheet figures, i.e. bidirectional
    # aggregates per device (e.g. H800 NVLink 400 GB/s = 200 GB/s each way).
    # The cost model uses one direction: see `link_bw()`.
    intra_node_bandwidth: float  # bytes/s
    inter_node_bandwidth: float  # bytes/s
    local_memory_bandwidth: float  # bytes/s (HBM)
    onchip_buffer_size: float
    # Fixed start-up latency per collective / point-to-point transfer (s).
    # Rough defaults (NCCL/HCCL small-message latency); calibrate per cluster.
    intra_node_latency: float = 5e-6
    inter_node_latency: float = 15e-6
    # Devices behind one PCIe switch share its uplink (servers without NVLink):
    # the uplink's bandwidth (bidirectional convention, 0 = no shared fabric)
    # and how many devices sit behind each switch.
    intra_node_shared_bandwidth: float = 0.0
    npus_per_switch: int = 0

    def link_bw(self, inter_node: bool) -> float:
        """One-direction bandwidth of a device's link (bytes/s)."""
        bw = self.inter_node_bandwidth if inter_node else self.intra_node_bandwidth
        return bw / 2.0

    def intra_bw(self, group: int) -> float:
        """One-direction intra-node bandwidth per device when `group` devices of
        a collective communicate at once: the device link, or its share of a
        PCIe switch uplink shared with the group's other devices on that switch."""
        bw = self.link_bw(False)
        if self.intra_node_shared_bandwidth > 0:
            k = max(1, min(group, self.npus_per_switch or group))
            bw = min(bw, self.intra_node_shared_bandwidth / 2.0 / k)
        return bw

    def link_latency(self, inter_node: bool) -> float:
        return self.inter_node_latency if inter_node else self.intra_node_latency

    @classmethod
    def create(cls, device_type: DeviceType) -> 'HWConf':
        def cfg(**kwargs):
            return kwargs

        # e9, e12, e3, e6 = 1e9, 1e12, 1e3, 1e6
        # Peak compute (FLOP/s) = clock * ops per cycle per core * cores.
        # vec_flops: the vector unit (element-wise and reduction ops).
        configs = {
            DeviceType.ASCEND910B4: cfg(
                npu_memory=32e9, npu_flops_fp16=280e12, npu_flops_int8=560e12, vec_flops = 8e12,
                intra_node_bandwidth=30e9, inter_node_bandwidth=12.5e9,
                local_memory_bandwidth=800e9, onchip_buffer_size=96 * 1024*1024),
            DeviceType.ASCEND910B3_313T_64G: cfg(
                npu_memory=64e9, npu_flops_fp16=313e12, npu_flops_int8=626e12,  vec_flops = 8e12,
                intra_node_bandwidth=400e9, inter_node_bandwidth=90e9,
                local_memory_bandwidth=1200e9, onchip_buffer_size=192e6),
            DeviceType.ASCEND910B2_376T_64G: cfg(
                npu_memory=64e9, npu_flops_fp16=376e12, npu_flops_int8=752e12,  vec_flops = 8e12,
                intra_node_bandwidth=400e9, inter_node_bandwidth=90e9,
                local_memory_bandwidth=1200e9, onchip_buffer_size=192e6),
            DeviceType.ASCEND910C: cfg( # each die is 375TF/s
                npu_memory=128e9, npu_flops_fp16=750e12, npu_flops_int8=1500e12,  vec_flops = 23e12,
                intra_node_bandwidth=196e9, inter_node_bandwidth=50e9,
                local_memory_bandwidth=1600e9, onchip_buffer_size=192*1024*1024), #
            # A100-PCIE-40GB: npu_memory = what CUDA reports as total
            # (42430300160 B = 39.5 GiB; was 40e9: KV cache -11%).
            # No NVLink: GPUs talk over PCIe. Measured with NCCL on an 8 x
            # A100-PCIe server (2 PCIe switches x 4 GPUs, 2 sockets): all-reduce
            # bus bandwidth per GPU, each way, 9.9 GB/s for 2 GPUs on different
            # switches, 7.6 for 2 on one switch, 3.8 for 4 on one switch, 6.5
            # for 2+2: the GPUs of a switch share a ~15 GB/s uplink. Values
            # below use the bidirectional convention (x2); latency 15 us
            # (vLLM's custom all-reduce, not NCCL's ~100 us small-message time).
            # These analytic values are the fallback: if a GPU profile supplies
            # measured `comm` tables (see calibration.gpu_comm), TP groups
            # inside one node use those instead.
            # (Was 600 GB/s: A100-SXM NVLink.)
            DeviceType.NVidiaA100: cfg(
                npu_memory=42430300160, npu_flops_fp16=312e12, npu_flops_int8=624e12,  vec_flops=78e12,
                intra_node_bandwidth=19.8e9, intra_node_latency=15e-6,
                intra_node_shared_bandwidth=30.4e9, npus_per_switch=4, inter_node_bandwidth=64e9,
                local_memory_bandwidth=1555e9, onchip_buffer_size=40960e3),
            # RTX A6000 (GA102): 48 GiB GDDR6 (49140 MiB) @ 768 GB/s, 6 MB L2.
            # npu_memory = what CUDA reports as total (47.4 GiB), which vLLM's
            # gpu_memory_utilization applies to (was 48e9 = 44.7 GiB: KV -10%).
            # Interconnect: PCIe 4.0 x16, no NVLink bridge:
            # ~21 GB/s each way measured (NCCL send/recv), so 42e9 bidirectional.
            # If a GPU profile supplies measured `comm` tables, groups inside
            # one node use those instead.
            DeviceType.NVidiaA6000: cfg(
                npu_memory=47.4 * 2**30, npu_flops_fp16=154.8e12, npu_flops_int8=309.7e12, vec_flops=38.7e12,
                intra_node_bandwidth=42e9, inter_node_bandwidth=42e9,
                intra_node_latency=40e-6, inter_node_latency=40e-6,
                local_memory_bandwidth=768e9, onchip_buffer_size=6 * 1024 * 1024),
            # NVIDIA: dense (non-sparse) tensor-core peaks; vec_flops = non-tensor FP16.
            DeviceType.NVidiaH800: cfg(  # SXM
                npu_memory=80e9, npu_flops_fp16=989e12, npu_flops_int8=1979e12, vec_flops=134e12,
                intra_node_bandwidth=400e9, inter_node_bandwidth=128e9,
                local_memory_bandwidth=3350e9, onchip_buffer_size=51200e3),
            DeviceType.NVidiaH20: cfg(
                npu_memory=96e9, npu_flops_fp16=148e12, npu_flops_int8=296e12, vec_flops=44e12,
                intra_node_bandwidth=900e9, inter_node_bandwidth=128e9,
                local_memory_bandwidth=4000e9, onchip_buffer_size=51200e3),
        }

        if device_type not in configs:
            raise ValueError(f"Unsupported device type: {device_type}")
        return cls(**configs[device_type])


@dataclass
class HardwareTopology:
    number_of_ranks: int
    npus_per_rank: int
    hw_conf: HWConf
    compute_util: float = 1.0
    mem_bw_util: float = 1.0
    # Measured collective / send-recv times inside one node (GPU profile
    # `comm` section, see calibration.gpu_comm); None = analytic link model.
    comm: Optional[dict] = None

    @classmethod
    def create(cls, number_of_ranks: int, npus_per_rank: int,
               device_type: DeviceType = None, compute_util: float = 1.0,
               mem_bw_util: float = 1.0, *, ascend_type: DeviceType = None) -> 'HardwareTopology':
        """`compute_util` / `mem_bw_util` scale the datasheet peaks; they must be
        passed here (setting the attributes afterwards has no effect).
        `ascend_type` is a deprecated alias of `device_type`."""
        device_type = device_type if device_type is not None else ascend_type
        if device_type is None:
            raise ValueError("device_type is required")
        hw_conf = HWConf.create(device_type)
        hw_conf.npu_flops_fp16 *= compute_util
        hw_conf.npu_flops_int8 *= compute_util
        hw_conf.local_memory_bandwidth *= mem_bw_util
        from vllm_sim.calibration import gpu_comm
        comm = gpu_comm(device_type.value)
        if comm and npus_per_rank > comm.get("devices_per_node", npus_per_rank):
            comm = None  # measured on a smaller box: not applicable
        return cls(npus_per_rank=npus_per_rank, number_of_ranks=number_of_ranks,
                   hw_conf=hw_conf, compute_util=compute_util, mem_bw_util=mem_bw_util,
                   comm=comm)


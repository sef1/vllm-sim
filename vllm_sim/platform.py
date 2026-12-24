# Copyright (c) 2025 The vLLM-Sim authors
# SPDX-License-Identifier: GPL-3.0-only
"""vLLM out-of-tree platform for simulation: no device, no kernels, no model."""
from __future__ import annotations

import os
from typing import TYPE_CHECKING

import torch

from vllm.logger import init_logger
from vllm.platforms.interface import Platform, PlatformEnum

from vllm_sim.hw_config import DeviceType, HWConf
from vllm_sim.settings import ENV_DEVICE, SimSettings

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)


def _device() -> DeviceType:
    return DeviceType(os.environ.get(ENV_DEVICE, SimSettings.device))


class SimPlatform(Platform):
    _enum = PlatformEnum.OOT
    # Tensors that exist at all (e.g. sampling metadata) live on the CPU.
    device_name: str = "cpu"
    device_type: str = "cpu"
    dispatch_key: str = "CPU"
    dist_backend: str = "gloo"

    @classmethod
    def get_device_name(cls, device_id: int = 0) -> str:
        return f"PredSim {_device().value}"

    @classmethod
    def get_device_total_memory(cls, device_id: int = 0) -> int:
        return int(HWConf.create(_device()).npu_memory)

    @classmethod
    def get_current_memory_usage(cls, device=None) -> float:
        return 0.0

    @classmethod
    def set_device(cls, device: torch.device) -> None:
        pass

    @classmethod
    def manual_seed_all(cls, seed: int) -> None:
        pass

    @classmethod
    def inference_mode(cls):
        return torch.no_grad()

    @classmethod
    def import_kernels(cls) -> None:
        pass  # no compiled kernels are needed

    @classmethod
    def is_pin_memory_available(cls) -> bool:
        return False

    @classmethod
    def get_device_communicator_cls(cls) -> str:
        return "vllm.distributed.device_communicators.cpu_communicator.CpuCommunicator"

    @classmethod
    def get_attn_backend_cls(cls, selected_backend, attn_selector_config,
                             num_heads=None) -> str:
        raise RuntimeError("PredSim never builds the model; no attention backend.")

    @classmethod
    def check_and_update_config(cls, vllm_config: "VllmConfig") -> None:
        from vllm.config import CompilationMode
        from vllm.config.compilation import CUDAGraphMode

        settings = SimSettings.from_vllm_config(vllm_config)
        os.environ[ENV_DEVICE] = settings.device

        pc = vllm_config.parallel_config
        if pc.tensor_parallel_size != 1 or pc.pipeline_parallel_size != 1:
            raise ValueError(
                "PredSim models TP/PP analytically: keep tensor_parallel_size="
                "pipeline_parallel_size=1 and set the simulated degrees in "
                "additional_config['predsim'] (tp/pp).")
        pc.worker_cls = "vllm_sim.worker.SimWorker"
        pc.distributed_executor_backend = "uni"

        vllm_config.scheduler_config.async_scheduling = False
        cc = vllm_config.compilation_config
        cc.mode = CompilationMode.NONE
        cc.cudagraph_mode = CUDAGraphMode.NONE
        cc.cudagraph_capture_sizes = []

    @classmethod
    def validate_request(cls, processed_inputs, params, *args, **kwargs) -> None:
        if getattr(params, "logprobs", None) or getattr(params, "prompt_logprobs", None):
            raise ValueError("PredSim does not produce logprobs.")

    @classmethod
    def update_block_size_for_backend(cls, vllm_config: "VllmConfig") -> None:
        # No attention backends exist; just make sure a block size is set.
        from vllm.config.cache import CacheConfig

        cache_config = vllm_config.cache_config
        if cache_config.block_size is None:
            cache_config.block_size = CacheConfig.DEFAULT_BLOCK_SIZE

    @classmethod
    def use_custom_allreduce(cls) -> bool:
        return False

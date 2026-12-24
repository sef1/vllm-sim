# Copyright (c) 2025 The vLLM-Sim authors
# SPDX-License-Identifier: GPL-3.0-only
"""SimWorker: a vLLM worker that never builds the model.

Each step is priced by the analytic cost model and advances the virtual
clock; sampled tokens are fake. KV cache capacity is derived from the
simulated hardware, so vLLM's real scheduler, KV-cache manager, prefix
caching and preemption all behave as they would on that hardware.
"""
from __future__ import annotations

import time

import torch

from vllm.logger import init_logger
from vllm.v1.kv_cache_interface import FullAttentionSpec, MLAAttentionSpec
from vllm.v1.outputs import EMPTY_MODEL_RUNNER_OUTPUT, ModelRunnerOutput
from vllm.v1.worker.worker_base import CompilationTimes, WorkerBase

from vllm_sim.clock import get_clock
from vllm_sim.cost_model import CostModel
from vllm_sim.model_spec import ModelSpec
from vllm_sim.placement import Placement
from vllm_sim.recorder import get_recorder
from vllm_sim.settings import SimSettings

logger = init_logger(__name__)

# Token id emitted for every generated token (detokenization is disabled by the
# driver; requests use ignore_eos). Any id inside the vocabulary works.
FAKE_TOKEN_ID = 100


def kv_budget_bytes(placement: Placement, settings: SimSettings,
                    gpu_memory_utilization: float,
                    kv_cache_memory_bytes: int | None = None) -> int:
    """KV-cache bytes to report to vLLM's (single, unsharded) scheduler view.

    Capacity is set by the tightest device: each device of PP stage s holds
    its stage's weight shard and the KV of its layers for its TP rank's KV
    heads (replicated when tp > num_kv_heads; MLA latents are replicated on
    every TP rank). That token capacity is converted back to unsharded bytes
    because the scheduler sees one worker holding every layer and KV head.
    `kv_cache_memory_bytes` is per device, as in vLLM.
    """
    tokens = placement.kv_capacity_tokens(gpu_memory_utilization,
                                          settings.activation_reserve_bytes,
                                          kv_cache_memory_bytes)
    return int(tokens * placement.spec.kv_bytes_per_token)


class SimWorker(WorkerBase):

    def __init__(self, vllm_config, local_rank: int, rank: int,
                 distributed_init_method: str, is_driver_worker: bool = False,
                 **kwargs) -> None:
        super().__init__(vllm_config, local_rank, rank, distributed_init_method,
                         is_driver_worker)
        self.spec = ModelSpec.from_vllm_model_config(self.model_config)
        self.apply_settings(SimSettings.from_vllm_config(vllm_config))
        self.clock = get_clock()
        self.recorder = get_recorder()
        # req_id -> [prompt_len, num_output_tokens]
        self._reqs: dict[str, list[int]] = {}

    def apply_settings(self, settings: SimSettings) -> None:
        """(Re)price with ``settings``. Calibration fits call this between runs on
        one engine; the KV-cache size is fixed at start-up and is not changed."""
        self.settings = settings
        self.cost_model = CostModel(
            self.spec, settings.topology(), tp=settings.tp, pp=settings.pp,
            chunk_size=self.scheduler_config.max_num_batched_tokens,
            expert_parallel=settings.expert_parallel)
        self.placement = self.cost_model.placement
        if settings.attn_bw_util > 0:
            self.cost_model.attn_bw_scale = settings.attn_bw_util / settings.mem_bw_util
        from vllm_sim.calibration import gpu_worker_overhead, worker_fixed_ms
        table = gpu_worker_overhead(settings.device)
        # Fixed per-step worker cost (ms): measured per decoder layer when the
        # GPU profile has it, else the profile's single step_overhead_ms.
        self.fixed_overhead_ms = (worker_fixed_ms(table, self.spec.num_layers)
                                  if table else settings.step_overhead_ms)

    # ---- lifecycle -------------------------------------------------------
    def init_device(self) -> None:
        self.device = torch.device("cpu")

    def load_model(self, *, load_dummy_weights: bool = False) -> None:
        logger.info("PredSim: %s on %d x %s (tp=%d, pp=%d), ~%.2fB params; "
                    "model weights are not materialized. Placement: %s",
                    self.model_config.model, self.settings.tp * self.settings.pp,
                    self.settings.device, self.settings.tp, self.settings.pp,
                    self.spec.num_params() / 1e9, self.placement.summary())

    def compile_or_warm_up_model(self) -> CompilationTimes:
        return CompilationTimes(0.0, 0.0)

    def get_supported_tasks(self):
        return ("generate",)

    def check_health(self) -> None:
        return

    def shutdown(self) -> None:
        return

    def reset_mm_cache(self) -> None:
        return

    def reset_encoder_cache(self) -> None:
        return

    def update_max_model_len(self, max_model_len: int) -> None:
        self.model_config.max_model_len = max_model_len

    def take_draft_token_ids(self):
        return None

    # ---- KV cache --------------------------------------------------------
    def get_kv_cache_spec(self):
        block_size = self.cache_config.block_size
        dtype = self.model_config.dtype
        spec = self.spec
        if spec.is_mla:
            layer_spec = MLAAttentionSpec(
                block_size=block_size, num_kv_heads=1,
                head_size=spec.kv_lora_rank + spec.qk_rope_head_dim, dtype=dtype)
        else:
            layer_spec = FullAttentionSpec(
                block_size=block_size, num_kv_heads=spec.num_kv_heads,
                head_size=spec.head_size, dtype=dtype)
        return {f"model.layers.{i}.self_attn.attn": layer_spec
                for i in range(spec.num_layers)}

    def get_supported_kv_cache_layouts(self) -> list[str]:
        return ["NHD"]

    def determine_available_memory(self) -> int:
        try:
            return kv_budget_bytes(self.placement, self.settings,
                                   self.cache_config.gpu_memory_utilization,
                                   self.cache_config.kv_cache_memory_bytes)
        except ValueError as e:
            raise ValueError(f"{self.model_config.model} on {self.settings.device}: {e}") from e

    def initialize_from_config(self, kv_cache_config) -> None:
        self.kv_cache_config = kv_cache_config  # nothing is allocated

    def get_cache_block_size_bytes(self) -> int:
        return self.spec.kv_bytes_per_token * self.cache_config.block_size

    # ---- execution -------------------------------------------------------
    def execute_model(self, scheduler_output) -> ModelRunnerOutput:
        so = scheduler_output
        for req_id in so.finished_req_ids:
            self._reqs.pop(req_id, None)
        for new in so.scheduled_new_reqs:
            self._reqs[new.req_id] = [len(new.prompt_token_ids or ()), 0]
        cached = so.scheduled_cached_reqs
        for req_id, n_out in zip(cached.req_ids, cached.num_output_tokens):
            if req_id in self._reqs:
                self._reqs[req_id][1] = n_out

        if so.total_num_scheduled_tokens == 0:
            return EMPTY_MODEL_RUNNER_OUTPUT

        computed = {new.req_id: new.num_computed_tokens for new in so.scheduled_new_reqs}
        computed.update(zip(cached.req_ids, cached.num_computed_tokens))

        req_ids = list(so.num_scheduled_tokens.keys())
        workload, sampled = [], []
        pf_tok = dc_tok = pf_req = dc_req = 0
        for req_id in req_ids:
            n_sched = so.num_scheduled_tokens[req_id]
            n_comp = computed.get(req_id, 0)
            prompt_len, n_out = self._reqs[req_id]
            workload.append((n_comp, n_sched))
            if n_comp < prompt_len:
                pf_tok += n_sched
                pf_req += 1
            else:
                dc_tok += n_sched
                dc_req += 1
            # A token is sampled once all known tokens have been processed;
            # partial prefill chunks produce nothing.
            if n_comp + n_sched >= prompt_len + n_out:
                sampled.append([FAKE_TOKEN_ID])
                self._reqs[req_id][1] = n_out + 1
            else:
                sampled.append([])

        st = self.settings
        if st.noop:  # `vllm serve` control-plane benchmark: no model, no clock
            if st.noop_spin:
                # Busy-wait for the priced step time, as the engine core waits
                # on a real GPU: the CPU stays as loaded (and clocked) as in
                # real serving, and outputs reach the API server at a real pace.
                t_end = time.perf_counter() + self.cost_model.step(workload).seconds
                while time.perf_counter() < t_end:
                    pass
            return ModelRunnerOutput(
                req_ids=req_ids,
                req_id_to_index={r: i for i, r in enumerate(req_ids)},
                sampled_token_ids=sampled,
            )
        cost = self.cost_model.step(workload)
        n_seqs = len(req_ids)
        if st.step_overhead_max_seqs > 0:
            n_seqs = min(n_seqs, st.step_overhead_max_seqs)
        overhead = self.fixed_overhead_ms / 1e3 + st.step_overhead_us_per_seq * n_seqs / 1e6
        # Host wake-up penalty for the first step after an idle period.
        gap, self.clock.idle_gap = self.clock.idle_gap, None
        floor = self.settings.idle_wakeup_floor_ms / 1e3
        if gap is not None and floor > 0:
            busy = cost.seconds + overhead
            overhead += max(0.0, min(busy + gap, floor) - busy)
        self.recorder.add_step(self.clock.now, cost, pf_tok, dc_tok, pf_req, dc_req,
                               overhead=overhead)
        self.clock.advance(cost.seconds + overhead)

        return ModelRunnerOutput(
            req_ids=req_ids,
            req_id_to_index={r: i for i, r in enumerate(req_ids)},
            sampled_token_ids=sampled,
        )

    def sample_tokens(self, grammar_output):  # never called: execute_model returns output
        raise RuntimeError("SimWorker returns tokens from execute_model")

# Copyright (c) 2025 The vLLM-Sim authors
# SPDX-License-Identifier: GPL-3.0-only
import itertools
import logging
from types import SimpleNamespace
from typing import Optional, Tuple, Any, Dict, Tuple as Tup
import math
from dataclasses import dataclass
from collections import OrderedDict
from functools import lru_cache

from vllm_sim.hw_config import HardwareTopology
from vllm_sim.model_spec import ModelSpec
from vllm_sim.placement import Placement

logger = logging.getLogger(__name__)

GB = 1e9
BILLION = 1e9
MILISECOND_FACTOR = 1000

# Canonical ops of one standard (Llama-style) decoder layer.
STD_ATTN_PROJ_OPS = ('qkv_proj', 'rotary_emb', 'o_proj')
STD_FFN_OPS = ('gate_up_proj', 'act_fn', 'down_proj')
STD_NORM_OPS = ('attn_norm', 'mlp_norm')
STD_ADD_OPS = ('attn_add', 'mlp_add')
STD_LAYER_OPS = (STD_ATTN_PROJ_OPS + ('flash_attn',) + STD_FFN_OPS +
                 STD_NORM_OPS + STD_ADD_OPS)

# Groups reported in the per-step cost breakdown (seconds).
STEP_GROUPS = ('attn_proj', 'attn_core', 'ffn', 'norms', 'embedding', 'lm_head',
               'tp_comm', 'pp_comm')


@dataclass(frozen=True)
class StepCost:
    """Predicted duration of one engine step and its breakdown."""
    seconds: float
    groups: Dict[str, float]
    bound: Dict[str, float]  # inference time that is compute- vs memory-bound
    num_tokens: int
    num_reqs: int


@dataclass
class ParallelismConfig:
    """Configuration for model parallelism strategies."""
    chunk_size: int
    pp: int = 1  # Pipeline Parallelism Degree
    tp: int = 1  # Tensor Parallelism Degree
    ep: int = 1  # Expert Parallelism Degree
    dp: int = 1  # Data Parallelism Degree


@dataclass
class ChunkContext:
    """Context for processing a single chunk."""
    stage: str  # 'prefill' or 'decode' or other labels
    batch_size: int
    chunk_size_act: int
    chunk_size_kv: Optional[int] = 0
    chunk_idx: Optional[int] = None
    output_length: Optional[int] = 1
    pp_stage_idx: Optional[int] = 0


@dataclass(frozen=True)
class PerformanceMetricsInput:
    """Input metrics for performance analysis of a single operation."""
    ops: float = 0.0
    m_k_n: tuple = (1, 1, 1)
    unit: str = "cube"
    load_weight: float = 0.0
    load_act: float = 0.0
    store_act: float = 0.0
    load_kv_cache: float = 0.0
    store_kv_cache: float = 0.0
    pp_comm_time: float = 0.0
    tp_comm_time: float = 0.0
    ep_comm_time: float = 0.0
    sync_comm_time: float = 0.0


class CostModel:
    """
    Analytic (roofline) cost model for LLM inference on a given accelerator.

    Each op time is max(FLOPs / peak, bytes / memory bandwidth) plus its
    communication time. Tiling uses a fast heuristic (no SciPy), and tiling
    decisions, per-op results and workload timings are cached.

    TP is modeled analytically (see __init__): head counts and intermediate
    sizes are model totals and are divided by self.tp exactly once.
    """

    WORKLOAD_CACHE_SIZE = 65536

    def __init__(self, spec: ModelSpec, hw_topology: HardwareTopology,
                 tp: int = 1, pp: int = 1, chunk_size: int = 8192, dp: int = 1,
                 expert_parallel: bool = False):
        self.spec = spec
        self.hw = hw_topology

        # Parallelism degrees (may be overridden in optimize_parallelism).
        # TP/PP are modeled analytically; the simulator itself runs one process.
        self.pp = max(1, int(pp))
        self.tp = max(1, int(tp))
        self.dp = max(1, int(dp))
        self.expert_parallel = bool(expert_parallel)
        self.chunk_size = chunk_size

        # Cache for higher-level workload queries
        self.workload_timing_cache: "OrderedDict[tuple, float]" = OrderedDict()
        self._layout_cache = None

        # ---- Model constants (totals; analyzers divide by self.tp once) ----
        self.hidden_size = spec.hidden_size
        self.num_layers = spec.num_layers
        self.dtype_size = spec.dtype_bytes      # activations / KV cache
        self.weight_size = spec.weight_bytes    # weights (1 for FP8/INT8 checkpoints)
        self.vocab_size = spec.vocab_size
        self.intermediate_size = spec.intermediate_size
        self.num_heads = spec.num_heads
        self.kv_heads = spec.num_kv_heads
        self.head_size = spec.head_size
        self.n_routed_experts = spec.num_experts
        self.first_k_dense_replace = (spec.first_k_dense_replace if spec.is_moe
                                      else self.num_layers)

        # MoE / DeepSeek-specific constants
        self.q_lora_rank = spec.q_lora_rank
        self.kv_lora_rank = spec.kv_lora_rank
        self.moe_intermediate_size = spec.moe_intermediate_size
        self.qk_nope_head_dim = spec.qk_nope_head_dim
        self.qk_rope_head_dim = spec.qk_rope_head_dim
        self.num_experts_per_tok = spec.num_experts_per_tok

        # Hardware constants
        self.npus_per_rank = self.hw.npus_per_rank
        self.npu_memory = self.hw.hw_conf.npu_memory
        self.intra_bw = float(self.hw.hw_conf.intra_node_bandwidth)
        self.inter_bw = float(self.hw.hw_conf.inter_node_bandwidth)
        self.L2_cache_size = float(self.hw.hw_conf.onchip_buffer_size)
        self.local_mem_bw = float(self.hw.hw_conf.local_memory_bandwidth)
        # Bandwidth multiplier for attention (KV-cache reads), relative to the
        # weight-streaming bandwidth: paged decode attention reaches a lower
        # fraction of peak. Set before the first step() (results are cached).
        self.attn_bw_scale = 1.0
        self.npu_flops_fp16 = float(self.hw.hw_conf.npu_flops_fp16)
        self.npu_flops_int8 = float(self.hw.hw_conf.npu_flops_int8)
        self._placements: Dict[Tup[int, int], Placement] = {}
        self.placement  # validate the layout early

    @property
    def placement(self) -> Placement:
        """Device/node layout for the current (tp, pp); built lazily because
        optimize_parallelism() changes the degrees on the fly."""
        key = (self.tp, self.pp)
        if key not in self._placements:
            self._placements[key] = Placement(self.spec, self.hw, tp=self.tp, pp=self.pp,
                                              expert_parallel=self.expert_parallel)
        return self._placements[key]

    @property
    def ep(self) -> int:
        return self.placement.ep

    # ---------------------------------------------------------------------
    # Public API
    # ---------------------------------------------------------------------

    def estimate_cost_of(self, infer_config: ChunkContext) -> dict:
        """Closed-form TTFT / TBT for `batch_size` identical requests run in
        lock-step (no scheduler): the prompt is prefilled in chunks of
        `self.chunk_size` tokens per request, then `output_length` tokens are
        decoded. Every step is priced by step(), so MoE, MLA and placement are
        handled exactly as in the simulator.

        Prefill chunks are pipelined over PP stages: every chunk but the last
        costs 1/pp of a full pass; the last one traverses all stages.
        """
        b = max(1, int(infer_config.batch_size))
        prompt = int(infer_config.chunk_size_act)
        out = int(infer_config.output_length or 0)
        ctx0 = int(infer_config.chunk_size_kv or 0)
        error = None

        prefill_memory = self._get_model_size_per_device() + self._get_kvcache_size(b, ctx0 + prompt)
        if prefill_memory > self.npu_memory:
            error = "cannot run prefill due to low hardware memory"
        decode_memory = self._get_model_size_per_device() + self._get_kvcache_size(
            b, ctx0 + prompt + out)
        if decode_memory > self.npu_memory:
            error = "cannot run decode due to low hardware memory"

        prefill_time = 0.0
        chunk = max(1, min(prompt, self.chunk_size)) if prompt > 0 else 0
        done = 0
        while chunk and done < prompt:
            act = min(chunk, prompt - done)
            t = self.step([(ctx0 + done, act)] * b).seconds
            done += act
            prefill_time += t if done >= prompt else t / self.pp

        total_decode_time = decode_time_per_token = 0.0
        if out > 0:
            first = self.step([(ctx0 + prompt, 1)] * b).seconds
            last = self.step([(ctx0 + prompt + out - 1, 1)] * b).seconds
            decode_time_per_token = (first + last) / 2.0
            total_decode_time = decode_time_per_token * out

        if error is not None:
            logger.error("Error: %s", error)

        return {
            "error": error,
            "memory_error": "" if error is None else error,
            "prefill_memory": prefill_memory / GB,
            "TTFT": prefill_time * MILISECOND_FACTOR,
            "throughput_prefill": b / prefill_time if prefill_time > 0 else 0,
            "decode_memory": decode_memory / GB,
            "TBT": decode_time_per_token * MILISECOND_FACTOR,
            "decode_time": total_decode_time * MILISECOND_FACTOR,
            "throughput_decode": b / decode_time_per_token if decode_time_per_token > 0 else 0,
        }

    def optimize_parallelism(self, infer_config: ChunkContext, evaluation_mode: bool = False) -> dict:
        """
        Search over pp/tp/chunk_size and choose configuration that minimizes prefill & decode times.
        Optimized to:
        - actually apply pp/tp/chunk_size when evaluating
        - avoid obviously invalid configs early
        """
        available_npus = self.npus_per_rank
        npu_available_mem = self.npu_memory
        size_of_w = self.weight_size
        model_size = self.spec.num_params() * size_of_w

        best_config: Dict[str, Any] = {}
        min_prefill_time = float('inf')
        min_decode_time = float('inf')

        chunk_sizes = [
            size for size in [512, 1024, 2048, 4096, 8192, 16384, 32768]
            if size <= self.spec.max_model_len
        ]
        parallel_degrees = [1, 2, 4, 8]

        # Save original degrees so we can restore
        orig_pp, orig_tp, orig_chunk = self.pp, self.tp, self.chunk_size

        for pp, chunk_size, tp in itertools.product(parallel_degrees, chunk_sizes, parallel_degrees):
            if pp * tp > available_npus:
                continue
            if model_size > npu_available_mem * tp * pp:
                continue

            # Apply candidate configuration
            self.pp = pp
            self.tp = tp
            self.chunk_size = chunk_size
            try:
                self.placement
            except ValueError:
                continue

            result = self._evaluate_parallel_config(infer_config)
            if result['TTFT'] < min_prefill_time:
                min_prefill_time = result['TTFT']
                best_config['prefill'] = result['prefill']
            if result['TBT'] < min_decode_time:
                min_decode_time = result['TBT']
                best_config['decode'] = result['decode']

        # Restore original config
        self.pp, self.tp, self.chunk_size = orig_pp, orig_tp, orig_chunk

        if 'prefill' in best_config and 'decode' in best_config:
            best_config['total_time'] = (
                best_config['prefill']['time'] + best_config['decode']['time']
            )

        best_config.update(infer_config.__dict__)
        return best_config

    # ---------------------------------------------------------------------
    # Parallel config evaluators
    # ---------------------------------------------------------------------

    def _evaluate_parallel_config(self, infer_config: ChunkContext) -> dict:
        result = self.estimate_cost_of(infer_config)

        prefill = {
            "cpp_degree": self.pp,
            "chunk_size": self.chunk_size,
            "tp_degree": self.tp,
            "time": result['TTFT'] / MILISECOND_FACTOR,
            "max_memory": result['prefill_memory'] * GB,
        }

        decode = {
            "cpp_degree": self.pp,
            "tp_degree": self.tp,
            "time_per_token": result['TBT'] / MILISECOND_FACTOR,
            "time": result['decode_time'] / MILISECOND_FACTOR,
            "max_memory": result['decode_memory'] * GB,
        }

        return {
            "TTFT": result['TTFT'],
            "TBT": result['TBT'],
            "prefill": prefill,
            "decode": decode,
        }

    # ---------------------------------------------------------------------
    # Core analytical kernel (optimized)
    # ---------------------------------------------------------------------

    @staticmethod
    @lru_cache(maxsize=1024)
    def _fast_tile(m: int, k: int, n: int,
                   L2_max_size: float, bytes_per_element: int) -> Tup[int, int, int]:
        """
        Fast heuristic for tiling (no SciPy).
        Goal: approximate t_m, t_k, t_n such that:
           m*k/t_m + k*n/t_n + m*n/t_k <= L2_max_size / bytes_per_element.
        Very lightweight, strictly monotonic in matrix sizes.
        """
        if m <= 0 or k <= 0 or n <= 0 or L2_max_size <= 0:
            return 1, 1, 1

        # Total elements for each matrix
        A_elems = m * k
        B_elems = k * n
        C_elems = m * n

        # Convert L2 from bytes to elements for an approximate budget
        L2_elems = L2_max_size / bytes_per_element
        if L2_elems <= 0:
            return 1, 1, 1

        # Heuristic: aim to give each of A,B,C about 1/3 of the L2
        target = max(L2_elems / 3.0, 1.0)

        # Tiles are roughly number_of_tiles = size / target
        t_m = max(1, int(math.ceil(A_elems / target)))
        t_k = max(1, int(math.ceil(C_elems / target)))
        t_n = max(1, int(math.ceil(B_elems / target)))

        return t_m, t_k, t_n

    @lru_cache(maxsize=4096)
    def _analyze_to_results(self, name: str, metrics: PerformanceMetricsInput) -> dict:
        """
        Core performance model for a single operation.
        Optimized:
        - no SciPy
        - uses fast tiling heuristic
        - aggressive caching via lru_cache
        """
        size_of_a = self.dtype_size
        size_of_w = self.weight_size

        # Weight GEMMs of 8-bit checkpoints (FP8/INT8, W8A8) run at the 8-bit
        # peak. 4-bit weights (AWQ/GPTQ) are dequantized and run at the 16-bit
        # peak; attention ('attn') runs on activations at the 16-bit peak.
        if metrics.unit == 'cube':
            npu_flops = self.npu_flops_int8 if size_of_w == 1 else self.npu_flops_fp16
        elif metrics.unit == 'attn':
            npu_flops = self.npu_flops_fp16
        else:
            # Use vector unit performance for non-GEMM ops
            npu_flops = self.hw.hw_conf.vec_flops

        m, k, n = metrics.m_k_n

        # Compute effective memory access with or without tiling
        if metrics.m_k_n != (1, 1, 1) and metrics.load_weight + metrics.load_act + \
           metrics.load_kv_cache + metrics.store_kv_cache + metrics.store_act > 0:

            t_m, t_k, t_n = self._fast_tile(
                m, k, n,
                self.L2_cache_size,
                size_of_a,
            )

            # Three loop orders; a GEMM library picks the one that moves the
            # least data. (Taking the max, as before, re-read decode weights
            # t_n times even though a skinny GEMM streams them exactly once.)
            lw = metrics.load_weight
            la = metrics.load_act + metrics.load_kv_cache
            sa = metrics.store_act + metrics.store_kv_cache

            memory_access_1 = lw * t_n + la * t_m + sa
            memory_access_2 = lw * 1 + la * t_m + sa * t_k
            memory_access_3 = lw * t_n + la * 1 + sa * t_k

            memory_access = min(memory_access_1, memory_access_2, memory_access_3)
        else:
            memory_access = (
                metrics.load_weight +
                metrics.load_act +
                metrics.load_kv_cache +
                metrics.store_kv_cache +
                metrics.store_act
            )

        if memory_access == 0:
            return {
                "total_time": 0.0,
                "OPs": metrics.ops,
                "memory_access": 0.0,
                "arithmetic_intensity": 0.0,
                "performance": 0.0,
                "bound": "memory",
                "inference_time": 0.0,
                "communication_time": 0.0,
            }

        mem_bw = self.local_mem_bw * (self.attn_bw_scale if name == 'flash_attn' else 1.0)
        arithmetic_intensity = metrics.ops / memory_access
        performance = min(arithmetic_intensity * mem_bw, npu_flops)

        if performance > 0:
            inference_time = metrics.ops / performance
        else:
            inference_time = memory_access / mem_bw

        comm_time = (metrics.tp_comm_time +
                     metrics.ep_comm_time +
                     metrics.pp_comm_time +
                     metrics.sync_comm_time)

        return {
            "OPs": metrics.ops,
            "memory_access": memory_access,
            "arithmetic_intensity": arithmetic_intensity,
            "performance": performance,
            "bound": 'compute' if performance == npu_flops else 'memory',
            "inference_time": inference_time,
            "communication_time": comm_time,
            "total_time": inference_time + comm_time,
        }

    # ---------------------------------------------------------------------
    # Model size / KV cache
    # ---------------------------------------------------------------------

    def _get_model_size_per_device(self) -> float:
        """Weight bytes on the most loaded device (per-rank TP shards, PP split)."""
        pl = self.placement
        return max(pl.stage_weight_bytes(st) for st in range(self.pp))

    def _get_kvcache_size(self, batch_size: int, seq_len: int) -> float:
        """KV bytes on the most loaded device for `batch_size` x `seq_len` tokens."""
        pl = self.placement
        total_size = batch_size * seq_len * max(
            pl.stage_kv_bytes_per_token(st) for st in range(self.pp))
        if total_size > 1e18:
            raise ValueError(f"KV cache size {total_size} too large.")
        return total_size

    # ---------------------------------------------------------------------
    # Standard attention projections / core / FFN
    # ---------------------------------------------------------------------

    def _tp_allreduce_time(self, nbytes: float) -> float:
        """Per-layer TP all-reduce of `nbytes` (seconds), averaged over the
        layers of all PP stages; groups that span nodes pay inter-node cost."""
        return self.placement.mean_allreduce_time(nbytes)

    def _analyze_mla_projections(self, ctx) -> dict:
        """MLA (DeepSeek-V2/V3) projections, following vLLM's MLA layer.

        Every token: q_a (replicated) -> q_b (TP-sharded), kv_a (replicated,
        produces the latent + k_rope that go to the cache), o_proj with the TP
        all-reduce. Decode tokens additionally run the absorbed up-projections
        (q_nope @ W_UK^T into latent space, latent output @ W_UV), as batched
        GEMMs on an activation-dtype copy of kv_b_proj. Prefill tokens instead
        expand the cached latents with kv_b_proj (see _analyze_mla_core).
        `ctx.decode_tokens` is the number of decode tokens in the batch.
        """
        T = ctx.batch_size * ctx.chunk_size_act
        D = getattr(ctx, 'decode_tokens', T if ctx.chunk_size_act == 1 else 0)
        h, w, a = self.hidden_size, self.weight_size, self.dtype_size
        n = self.num_heads / self.tp
        nope, rope, v = self.qk_nope_head_dim, self.qk_rope_head_dim, self.spec.v_head_dim
        lora, qlr = self.kv_lora_rank, self.q_lora_rank
        q_params = (h * qlr + qlr * n * (nope + rope)) if qlr else h * n * (nope + rope)
        down_params = q_params + h * (lora + rope)
        res = {
            'qkv_proj': self._analyze_to_results('qkv_proj', PerformanceMetricsInput(
                ops=2 * T * down_params,
                m_k_n=(max(1, T), h, max(1, int(down_params / h))),
                load_weight=w * down_params,
                load_act=a * T * (h + qlr),
                store_act=a * T * (qlr + n * (nope + rope) + lora + rope),
            )),
            'rotary_emb': self._analyze_to_results('rotary_emb', PerformanceMetricsInput(
                ops=3 * T * (n + 1) * rope,
                unit='vector',
                load_act=a * T * (n + 1) * rope,
                store_act=a * T * (n + 1) * rope,
            )),
            'o_proj': self._analyze_to_results('o_proj', PerformanceMetricsInput(
                ops=2 * T * n * v * h,
                m_k_n=(max(1, T), max(1, int(n * v)), h),
                load_weight=w * n * v * h,
                load_act=a * T * n * v,
                store_act=a * T * h,
                tp_comm_time=self._tp_allreduce_time(a * T * h),
            )),
        }
        if D:
            absorb = n * nope * lora + n * lora * v
            res['mla_absorb'] = self._analyze_to_results('mla_absorb', PerformanceMetricsInput(
                ops=2 * D * absorb,
                unit='attn',  # bmm on the activation-dtype W_UK^T / W_UV copies
                load_weight=a * absorb,
                load_act=a * D * n * (nope + lora),
                store_act=a * D * n * (lora + v),
            ))
        return res

    @staticmethod
    def _causal_keys(s_act: int, s_kv: int) -> float:
        """Mean keys a query attends to: the cached context plus, under the
        causal mask, its position within the new chunk."""
        return s_kv + (s_act + 1) / 2.0

    def _kv_read_tokens(self, row_bytes: float, s_act: int, s_kv: int) -> float:
        """Tokens of K/V a FlashAttention-style kernel reads from HBM: once if
        one rank's K/V fits in the on-chip cache, otherwise once per 128-row
        query block (causally truncated)."""
        total = s_kv + s_act
        block_q = 128
        n_qblocks = max(1, math.ceil(s_act / block_q))
        if row_bytes * total <= self.L2_cache_size or n_qblocks == 1:
            return total
        return n_qblocks * s_kv + block_q * (n_qblocks - 1) * n_qblocks / 2 + s_act

    def _analyze_mla_core(self, ctx) -> dict:
        """MLA attention for one request, as vLLM runs it.

        Decode (one new token): absorbed MQA over the latent cache (FlashMLA):
        QK over kv_lora + rope dims, PV over kv_lora dims; the latent cache is
        replicated on every TP rank and read about once per step.

        Prefill / chunked prefill: the cached latents of the context and the
        chunk are up-projected with kv_b_proj into per-head K_nope / V, then
        regular causal MHA runs with head dims (nope + rope) for QK and v for
        PV. This is ~3x fewer attention FLOPs than the absorbed form for
        long prompts, which is why vLLM uses it.
        """
        s_act, s_kv = ctx.chunk_size_act, ctx.chunk_size_kv
        n = self.num_heads / self.tp
        nope, rope, v = self.qk_nope_head_dim, self.qk_rope_head_dim, self.spec.v_head_dim
        lora = self.kv_lora_rank
        d_lat = lora + rope
        a = kv = self.dtype_size
        if s_act == 1:
            keys = s_kv + 1
            return {'flash_attn': self._analyze_to_results('flash_attn', PerformanceMetricsInput(
                ops=2 * n * (d_lat + lora) * keys + 5 * n * keys,
                unit='attn',
                load_act=a * n * d_lat,
                store_act=a * n * lora,
                load_kv_cache=kv * keys * d_lat,
                store_kv_cache=kv * d_lat,
            ))}
        total = s_kv + s_act
        up = lora * n * (nope + v)
        keys = self._causal_keys(s_act, s_kv)
        row = a * (n * (nope + v) + rope)  # expanded K_nope + V per token (+ shared k_rope)
        return {
            'mla_kv_up': self._analyze_to_results('mla_kv_up', PerformanceMetricsInput(
                ops=2 * total * up,
                m_k_n=(max(1, total), lora, max(1, int(n * (nope + v)))),
                load_weight=self.weight_size * up,
                load_kv_cache=kv * total * d_lat,
                store_act=a * total * n * (nope + v),
            )),
            'flash_attn': self._analyze_to_results('flash_attn', PerformanceMetricsInput(
                ops=2 * s_act * n * (nope + rope + v) * keys + 5 * s_act * n * keys,
                unit='attn',
                load_act=a * s_act * n * (nope + rope) + row * self._kv_read_tokens(row, s_act, s_kv),
                store_act=a * s_act * n * v,
                store_kv_cache=kv * s_act * d_lat,
            )),
        }

    def _analyze_std_attention_projections(self, ctx) -> dict:
        """Analyzes Q, K, V, and Output projections for a standard transformer.

        Head counts are model totals; each TP rank holds 1/tp of them (GQA aware).
        """
        if self.spec.is_mla:
            return self._analyze_mla_projections(ctx)
        b, s_act, tp = ctx.batch_size, ctx.chunk_size_act, self.tp
        h = self.hidden_size
        d = self.head_size
        q_out = self.num_heads * d
        # Per-rank QKV width; KV heads are replicated when tp > num_kv_heads.
        kv_heads_rank = self.spec.kv_heads_per_rank(tp)
        qkv_rank = q_out / tp + 2 * kv_heads_rank * d
        w = self.weight_size
        a = self.dtype_size

        tp_comm = self._tp_allreduce_time(a * b * s_act * h)

        analysis = {}

        analysis['qkv_proj'] = self._analyze_to_results('qkv_proj', PerformanceMetricsInput(
            ops=2 * b * s_act * h * qkv_rank,
            m_k_n=(s_act, h, max(1, int(qkv_rank))),
            load_weight=w * h * qkv_rank,
            load_act=a * b * s_act * h,
            store_act=a * b * s_act * qkv_rank,
        ))

        rope_elems = b * s_act * (self.num_heads / tp + kv_heads_rank) * d
        analysis['rotary_emb'] = self._analyze_to_results('rotary_emb', PerformanceMetricsInput(
            ops=3 * rope_elems,
            unit='vector',
            load_weight=2 * w * s_act * d,
            load_act=a * rope_elems,
            store_act=a * rope_elems,
        ))

        analysis['o_proj'] = self._analyze_to_results('o_proj', PerformanceMetricsInput(
            ops=2 * b * s_act * q_out * h / tp,
            m_k_n=(s_act, max(1, q_out // tp), h),
            load_weight=w * q_out * h / tp,
            load_act=a * b * s_act * q_out / tp,
            store_act=a * b * s_act * h,
            tp_comm_time=tp_comm,
        ))

        return analysis

    def _analyze_std_attention_core(self, ctx) -> dict:
        """Analyzes the core attention mechanism (using flash attention)."""
        if self.spec.is_mla:
            return self._analyze_mla_core(ctx)
        b = ctx.batch_size
        s_act = ctx.chunk_size_act
        s_kv = ctx.chunk_size_kv
        n_heads = self.num_heads / self.tp
        kv_heads = self.spec.kv_heads_per_rank(self.tp)
        d = self.head_size
        a = kv = self.dtype_size

        # QK^T and PV over the keys each query can see (causal within the chunk).
        keys = self._causal_keys(s_act, s_kv)
        qk_ops = 2 * b * s_act * n_heads * d * keys
        sv_ops = 2 * b * s_act * n_heads * d * keys
        softmax_ops = 5 * b * s_act * n_heads * keys

        # K and V of the context + this chunk are read from HBM. FlashAttention
        # re-reads them once per query block (causally truncated) unless one
        # rank's K/V fits in the on-chip cache, where re-reads hit L2.
        kv_row = 2 * kv * kv_heads * d  # K+V bytes per token on this rank
        kv_read_tokens = self._kv_read_tokens(b * kv_row, s_act, s_kv)

        analysis = {}
        analysis['flash_attn'] = self._analyze_to_results('flash_attn', PerformanceMetricsInput(
            ops=qk_ops + sv_ops + softmax_ops,
            unit='attn',
            load_act=a * b * s_act * n_heads * d,
            store_act=a * b * s_act * n_heads * d,
            load_kv_cache=b * kv_row * kv_read_tokens,
            store_kv_cache=b * kv_row * s_act,  # new K/V written to the cache
        ))

        return analysis

    def _analyze_std_ffn_layer(self, ctx) -> dict:
        """Analyzes the (gated) FFN layer for a standard transformer.

        `i` is the per-rank intermediate size, so no further /tp is applied.
        """
        b = ctx.batch_size
        s_act = ctx.chunk_size_act
        h = self.hidden_size
        i = self.intermediate_size / self.tp
        w = self.weight_size
        a = self.dtype_size

        ffn_ops = 2 * b * s_act * h * i
        ffn_weight = w * h * i
        tp_comm = self._tp_allreduce_time(a * b * s_act * h)

        analysis = {}

        analysis['gate_up_proj'] = self._analyze_to_results('gate_up_proj', PerformanceMetricsInput(
            ops=2 * ffn_ops,
            load_weight=2 * ffn_weight,
            load_act=a * b * s_act * h,
            store_act=2 * a * b * s_act * i,
        ))

        analysis['down_proj'] = self._analyze_to_results('down_proj', PerformanceMetricsInput(
            ops=ffn_ops,
            load_weight=ffn_weight,
            load_act=a * b * s_act * i,
            store_act=a * b * s_act * h,
            tp_comm_time=tp_comm,
        ))

        # SiLU(gate) * up over the per-rank intermediate activations.
        analysis['act_fn'] = self._analyze_to_results('act_fn', PerformanceMetricsInput(
            ops=4 * b * s_act * i,
            unit='vector',
            load_act=2 * a * b * s_act * i,
            store_act=a * b * s_act * i,
        ))

        return analysis

    # ---------------------------------------------------------------------
    # Shared residuals / norms / lm_head
    # ---------------------------------------------------------------------

    def _analyze_layer_residuals_and_norms(self, chunk_ctx: ChunkContext) -> dict:
        """Analyzes the cost of norms and residual connections."""
        b, s_act = chunk_ctx.batch_size, chunk_ctx.chunk_size_act
        h = self.hidden_size
        a = self.dtype_size

        norm_ops = b * h * s_act * 7
        norm_act = a * b * h * s_act
        metrics_norm = PerformanceMetricsInput(
            ops=norm_ops,
            unit='vector',
            load_act=norm_act,
            store_act=norm_act,
        )

        add_ops = b * h * s_act
        add_act = a * b * h * s_act
        metrics_add = PerformanceMetricsInput(
            ops=add_ops,
            unit='vector',
            load_act=add_act,
            store_act=add_act,
        )

        analysis = {}
        analysis['attn_norm'] = self._analyze_to_results('attn_norm', metrics_norm)
        analysis['mlp_norm'] = self._analyze_to_results('mlp_norm', metrics_norm)
        analysis['attn_add'] = self._analyze_to_results('attn_add', metrics_add)
        analysis['mlp_add'] = self._analyze_to_results('mlp_add', metrics_add)
        return analysis

    def _analyze_lm_head(self, chunk_ctx: ChunkContext) -> dict:
        """Analyzes the LM head (vocab-parallel over TP) and the embedding lookup.

        `batch_size` is the number of sequences that produce logits;
        `chunk_size_act` is the number of tokens embedded.
        """
        b = chunk_ctx.batch_size
        s = chunk_ctx.chunk_size_act
        h = self.hidden_size
        v = self.vocab_size
        tp = self.tp
        w = self.weight_size
        a = self.dtype_size

        last = self.pp - 1
        logits_gather = self.placement.allgather_time(a * b * v, last)

        metrics_lm = PerformanceMetricsInput(
            ops=2 * b * h * v / tp,
            load_weight=w * h * v / tp,
            load_act=a * b * h,
            store_act=a * b * v / tp,
            tp_comm_time=logits_gather,
        )

        metrics_embeddings = PerformanceMetricsInput(
            ops=0.0,
            load_weight=w * s * h,
            load_act=4 * b * s,
            store_act=a * b * s * h,
            tp_comm_time=self.placement.allreduce_time(a * b * s * h, 0),
        )

        return {
            'lm_head': self._analyze_to_results('lm_head', metrics_lm),
            'embedding': self._analyze_to_results('embedding', metrics_embeddings),
        }

    # ---------------------------------------------------------------------
    # Workload-level functions (used by the simulator's mock runner)
    # ---------------------------------------------------------------------

    def _analyze_moe_ffn(self, ctx) -> dict:
        """MoE FFN as vLLM's fused_moe runs it (DP = 1).

        Router (replicated) -> top-k routed experts as grouped GEMMs (w13 =
        gate/up, SiLU-and-mul, w2 = down) -> shared experts (TP-sharded MLP).
        Routed and shared outputs are summed and all-reduced once over the TP
        group.

        * TP (default): every rank holds a 1/tp slice of every expert's
          intermediate dim and processes all T*k (token, expert) pairs.
        * EP (expert_parallel): every rank holds E/ep whole experts and
          processes only the pairs routed to them, ~T*k/ep under uniform
          routing (load imbalance is not modelled).

        Weight bytes read scale with the expected number of distinct local
        experts hit by the T tokens, E_local * (1 - (1 - k/E)^T): a small
        decode batch reads few experts, a prefill chunk reads all of them.
        Each (token, expert) pair reads its token row and writes its output
        row; the top-k outputs are then reduced per token.
        """
        T = ctx.batch_size * ctx.chunk_size_act
        h = self.hidden_size
        E = self.n_routed_experts
        k = self.num_experts_per_tok
        ep = self.ep
        i = self.moe_intermediate_size / (1 if ep > 1 else self.tp)
        w = self.weight_size
        a = self.dtype_size
        n_shared = self.spec.num_shared_experts

        e_local = E / ep
        active = e_local * (1.0 - (1.0 - k / E) ** T) if T > 0 else 0.0
        Tk = T * k / ep
        analysis = {
            'moe_router': self._analyze_to_results('moe_router', PerformanceMetricsInput(
                ops=2 * T * h * E + 5 * T * E,
                load_weight=w * h * E,
                load_act=a * T * h,
                store_act=4 * T * E,  # fp32 logits / top-k
            )),
            'moe_w13': self._analyze_to_results('moe_w13', PerformanceMetricsInput(
                ops=2 * Tk * h * 2 * i,
                load_weight=2 * w * h * i * active,
                load_act=a * Tk * h,          # each pair gathers its token row
                store_act=a * Tk * 2 * i,
            )),
            'moe_act': self._analyze_to_results('moe_act', PerformanceMetricsInput(
                ops=4 * Tk * i, unit='vector',
                load_act=a * Tk * 2 * i, store_act=a * Tk * i,
            )),
            'moe_w2': self._analyze_to_results('moe_w2', PerformanceMetricsInput(
                ops=2 * Tk * i * h,
                load_weight=w * h * i * active,
                load_act=a * Tk * i + a * Tk * h,   # + re-read for the top-k sum
                store_act=a * Tk * h + a * T * h,   # per-pair outputs, then summed rows
                tp_comm_time=self._tp_allreduce_time(a * T * h),
            )),
        }
        if n_shared:
            si = self.moe_intermediate_size / self.tp * n_shared
            analysis['moe_shared'] = self._analyze_to_results('moe_shared', PerformanceMetricsInput(
                ops=2 * 3 * T * h * si + 4 * T * si,
                load_weight=3 * w * h * si,
                load_act=a * T * (h + 3 * si),
                store_act=a * T * (h + 3 * si),
            ))
        return analysis

    # ---------------------------------------------------------------------
    # Simulator API
    # ---------------------------------------------------------------------

    def step(self, workload) -> "StepCost":
        """Cost of one engine step over ALL layers and PP stages.

        `workload`: iterable of (num_computed_tokens, num_scheduled_tokens)
        per scheduled request (extra tuple fields are ignored).
        PP is modeled without micro-batch overlap: the stages run one after
        another, plus (pp - 1) activation sends.
        """
        key = tuple((int(w[0]), int(w[1])) for w in workload)
        cache_key = (self.tp, self.pp, key)  # optimize_parallelism changes tp/pp
        cached = self.workload_timing_cache.get(cache_key)
        if cached is not None:
            self.workload_timing_cache.move_to_end(cache_key)
            return cached

        groups = dict.fromkeys(STEP_GROUPS, 0.0)
        bound = {'compute': 0.0, 'memory': 0.0}
        total_tokens = sum(act for _, act in key)
        if total_tokens <= 0:
            result = StepCost(0.0, groups, bound, 0, len(key))
            self.workload_timing_cache[cache_key] = result
            return result

        L = self.num_layers
        # vLLM treats a request with a 1-token query as decode (MLA: absorbed path).
        decode_tokens = sum(1 for _, act in key if act == 1)
        ctx = SimpleNamespace(batch_size=1, chunk_size_act=total_tokens,
                              chunk_size_kv=0, tp=self.tp, decode_tokens=decode_tokens)

        def add(group, res, weight):
            groups[group] += res['inference_time'] * weight
            groups['tp_comm'] += res['communication_time'] * weight
            bound[res['bound']] += res['inference_time'] * weight

        for res in self._analyze_std_attention_projections(ctx).values():
            add('attn_proj', res, L)
        for kv_len, act_len in key:
            if act_len > 0:
                core = self._analyze_std_attention_core(SimpleNamespace(
                    batch_size=1, chunk_size_act=act_len, chunk_size_kv=kv_len, tp=self.tp))
                for res in core.values():
                    add('attn_core', res, L)

        n_dense = self.spec.num_dense_layers
        if n_dense:
            ffn = self._analyze_std_ffn_layer(ctx)
            for op in STD_FFN_OPS:
                add('ffn', ffn[op], n_dense)
        if L - n_dense > 0:
            for res in self._analyze_moe_ffn(ctx).values():
                add('ffn', res, L - n_dense)

        norms = self._analyze_layer_residuals_and_norms(ctx)
        for op in STD_NORM_OPS + STD_ADD_OPS:
            add('norms', norms[op], L)
        add('norms', norms['attn_norm'], 1)  # final norm

        emb = self._analyze_lm_head(ChunkContext(
            stage='na', batch_size=1, chunk_size_act=total_tokens))
        add('embedding', emb['embedding'], 1)
        # vLLM computes logits at the last scheduled token of every request
        # (partial-prefill samples are discarded).
        head = self._analyze_lm_head(ChunkContext(
            stage='na', batch_size=max(1, len(key)), chunk_size_act=1))
        add('lm_head', head['lm_head'], 1)

        if self.pp > 1:
            # hidden_states + residual sent between consecutive stages
            groups['pp_comm'] = self.placement.pp_send_time(
                2 * self.dtype_size * total_tokens * self.hidden_size)

        result = StepCost(sum(groups.values()), groups, bound, total_tokens, len(key))
        self.workload_timing_cache[cache_key] = result
        if len(self.workload_timing_cache) > self.WORKLOAD_CACHE_SIZE:
            self.workload_timing_cache.popitem(last=False)
        return result

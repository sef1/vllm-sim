# Copyright (c) 2025 The vLLM-Sim authors
# SPDX-License-Identifier: GPL-3.0-only
"""Where the simulated model lives: devices, nodes, layers, and memory.

Devices are numbered node-major (device d sits on node d // npus_per_rank)
and ranks are laid out like vLLM's default: TP innermost, then PP. So
PP stage s, TP rank r uses device s * tp + r. Placement decides:

* which layers each PP stage holds (same split as vLLM's ``get_pp_indices``);
* whether each TP group and each PP boundary stays in one node or crosses
  nodes, and therefore what its collectives / sends cost;
* the per-device weight footprint and the KV-cache capacity it leaves.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field

from vllm_sim.hw_config import HardwareTopology
from vllm_sim.model_spec import ModelSpec


def pp_layer_partition(num_layers: int, pp: int) -> list[int]:
    """Layers per PP stage, matching vllm.distributed.utils.get_pp_indices."""
    env = os.environ.get("VLLM_PP_LAYER_PARTITION")
    if env:
        parts = [int(x) for x in env.split(",")]
        if len(parts) != pp or sum(parts) != num_layers:
            raise ValueError(f"VLLM_PP_LAYER_PARTITION={env} does not match "
                             f"pp={pp}, num_layers={num_layers}")
        return parts
    parts = [num_layers // pp] * pp
    for i in range(2, num_layers % pp + 2):
        parts[-i] += 1
    return parts


def interp_us(table: list, nbytes: float) -> float:
    """Time (s) of a measured [[bytes, microseconds], ...] table at `nbytes`:
    piecewise linear, the smallest entry below the table, the last segment's
    slope above it."""
    if nbytes <= table[0][0]:
        return table[0][1] * 1e-6
    for (b0, t0), (b1, t1) in zip(table, table[1:]):
        if nbytes <= b1:
            return (t0 + (t1 - t0) * (nbytes - b0) / (b1 - b0)) * 1e-6
    (b0, t0), (b1, t1) = table[-2], table[-1]
    return (t1 + (t1 - t0) * (nbytes - b1) / (b1 - b0)) * 1e-6


def link_class(devices, comm: dict) -> str:
    """Topology class of a set of devices of one node, like `nvidia-smi topo`:
    'pix' (one PCIe switch), 'node' (one CPU socket) or 'sys' (both sockets)."""
    local = [d % comm.get("devices_per_node", 8) for d in devices]
    for name, size in (("pix", comm.get("devices_per_switch")),
                       ("node", comm.get("devices_per_socket"))):
        if size and len({d // size for d in local}) == 1:
            return name
    return "sys"


@dataclass(frozen=True)
class TPGroup:
    """One PP stage's TP group as laid out over nodes."""
    nodes: int            # nodes the group spans
    per_node: int         # devices of the group on each node (max)
    link: str = ""        # measured-topology class when in one node (see link_class)


@dataclass
class Placement:
    spec: ModelSpec
    topology: HardwareTopology
    tp: int = 1
    pp: int = 1
    expert_parallel: bool = False
    stage_layers: list[int] = field(init=False)
    stage_first_layer: list[int] = field(init=False)
    tp_groups: list[TPGroup] = field(init=False)
    boundary_inter_node: list[bool] = field(init=False)  # stage s -> s+1
    boundary_link: list[str] = field(init=False)  # measured-topology class of s -> s+1

    def __post_init__(self):
        validate_parallelism(self.spec, self.topology, self.tp, self.pp,
                             self.expert_parallel)
        self.stage_layers = pp_layer_partition(self.spec.num_layers, self.pp)
        self.stage_first_layer = [sum(self.stage_layers[:s]) for s in range(self.pp)]
        npn = self.topology.npus_per_rank
        node = lambda d: d // npn  # noqa: E731
        self.tp_groups = []
        for s in range(self.pp):
            counts: dict[int, int] = {}
            for r in range(self.tp):
                n = node(s * self.tp + r)
                counts[n] = counts.get(n, 0) + 1
            devs = [s * self.tp + r for r in range(self.tp)]
            link = link_class(devs, self.comm) if self.comm and len(counts) == 1 else ""
            self.tp_groups.append(TPGroup(nodes=len(counts), per_node=max(counts.values()),
                                          link=link))
        self.boundary_inter_node = [
            any(node(s * self.tp + r) != node((s + 1) * self.tp + r) for r in range(self.tp))
            for s in range(self.pp - 1)]
        order = ("pix", "node", "sys")
        self.boundary_link = [
            max((link_class([s * self.tp + r, (s + 1) * self.tp + r], self.comm)
                 for r in range(self.tp)), key=order.index)
            if self.comm and not self.boundary_inter_node[s] else ""
            for s in range(self.pp - 1)]

    @property
    def ep(self) -> int:
        """Expert-parallel size (vLLM with DP=1: the TP group)."""
        return self.tp if self.expert_parallel and self.spec.is_moe else 1

    @property
    def hw(self):
        return self.topology.hw_conf

    @property
    def comm(self) -> dict | None:
        """Measured intra-node communication tables (None: analytic model)."""
        return getattr(self.topology, "comm", None)

    def _measured(self, op: str, stage: int, nbytes: float) -> float | None:
        """Measured time of collective `op` over stage `stage`'s TP group, if
        the group is inside one node and its (size, topology) was measured."""
        g = self.tp_groups[stage]
        if not g.link:
            return None
        table = (self.comm.get(op) or {}).get(f"{self.tp}_{g.link}")
        return interp_us(table, nbytes) if table else None

    @property
    def num_nodes_used(self) -> int:
        return math.ceil(self.tp * self.pp / self.topology.npus_per_rank)

    # ---- communication -----------------------------------------------------
    def allreduce_time(self, nbytes: float, stage: int) -> float:
        """All-reduce of `nbytes` over stage `stage`'s TP group (seconds).

        Ring within a node; across nodes, hierarchical: intra-node
        reduce-scatter, inter-node ring all-reduce of each device's 1/g
        share over its own NIC, intra-node all-gather.
        """
        if self.tp <= 1 or nbytes <= 0:
            return 0.0
        measured = self._measured("all_reduce", stage, nbytes)
        if measured is not None:
            return measured
        g = self.tp_groups[stage]
        t = 0.0
        if g.per_node > 1:
            p = g.per_node
            t += self.hw.link_latency(False) + 2 * (p - 1) / p * nbytes / self.hw.intra_bw(p)
        if g.nodes > 1:
            n = g.nodes
            share = nbytes / g.per_node
            t += self.hw.link_latency(True) + 2 * (n - 1) / n * share / self.hw.link_bw(True)
        return t

    def allgather_time(self, total_bytes: float, stage: int) -> float:
        """All-gather whose result is `total_bytes` on every rank (seconds)."""
        if self.tp <= 1 or total_bytes <= 0:
            return 0.0
        measured = self._measured("all_gather", stage, total_bytes)
        if measured is not None:
            return measured
        g = self.tp_groups[stage]
        t = 0.0
        if g.per_node > 1:
            p = g.per_node
            t += self.hw.link_latency(False) + (p - 1) / p * total_bytes / g.nodes \
                / self.hw.intra_bw(p)
        if g.nodes > 1:
            n = g.nodes
            t += self.hw.link_latency(True) + (n - 1) / n * total_bytes / g.per_node \
                / self.hw.link_bw(True)
        return t

    def mean_allreduce_time(self, nbytes: float) -> float:
        """Per-layer all-reduce time averaged over layers (stages may differ)."""
        if self.tp <= 1:
            return 0.0
        L = self.spec.num_layers
        return sum(n * self.allreduce_time(nbytes, s)
                   for s, n in enumerate(self.stage_layers)) / L

    def pp_send_time(self, nbytes: float) -> float:
        """Total time of the (pp-1) stage-to-stage activation sends.

        As in vLLM, each TP rank sends 1/tp of the tensor to its peer in
        the next stage, which all-gathers it over its TP group.
        """
        t = 0.0
        # Measured vLLM boundary (send_tensor_dict + TP all-gather + its CPU
        # metadata exchange, ~0.5-1 ms even for tiny tensors) per TP size.
        pp_tables = (self.comm or {}).get("pp_send", {})
        sizes = [int(k) for k in pp_tables if int(k) <= self.tp]
        pp_table = pp_tables[str(max(sizes))] if sizes else None
        for s, inter in enumerate(self.boundary_inter_node):
            if pp_table and not inter:
                t += interp_us(pp_table, nbytes)
                continue
            table = (self.comm or {}).get("send", {}).get(self.boundary_link[s])
            if table:
                t += interp_us(table, nbytes / self.tp)
            else:
                bw = self.hw.link_bw(True) if inter else self.hw.intra_bw(2)
                t += self.hw.link_latency(inter) + nbytes / self.tp / bw
            t += self.allgather_time(nbytes, s + 1)
        return t

    # ---- memory ------------------------------------------------------------
    def stage_weight_bytes(self, stage: int) -> float:
        """Weight bytes on one device (TP rank) of PP stage `stage`."""
        spec, tp = self.spec, self.tp
        first = self.stage_first_layer[stage]
        n_layers = self.stage_layers[stage]
        params = sum(spec.layer_params_per_rank(i, tp, self.ep)
                     for i in range(first, first + n_layers))
        emb = spec.vocab_size * spec.hidden_size / tp  # vocab-parallel
        if stage == 0:
            params += emb
        if stage == self.pp - 1:
            params += spec.hidden_size  # final norm
            if not (spec.tie_word_embeddings and self.pp == 1):
                params += emb  # lm_head (a copy on the last stage when tied)
        # MLA: activation-dtype W_UK/W_UV copies for the absorbed decode path.
        return params * spec.weight_bytes + n_layers * spec.mla_absorbed_bytes_per_rank(tp)

    def stage_kv_bytes_per_token(self, stage: int) -> float:
        """KV bytes one device of stage `stage` stores per token."""
        return self.stage_layers[stage] * self.spec.kv_bytes_per_token_per_layer_per_rank(self.tp)

    def stage_memory(self, gpu_memory_utilization: float, activation_reserve_bytes: float,
                     kv_cache_memory_bytes: int | None = None) -> list[dict]:
        """Per-device memory of each PP stage (bytes); never raises.

        `kv_bytes` is the KV cache the device gets (0 when it does not fit);
        `error` explains a stage that does not fit.
        """
        hbm = self.hw.npu_memory
        usable = hbm * gpu_memory_utilization
        out = []
        for s in range(self.pp):
            weights = self.stage_weight_bytes(s)
            error = None
            if kv_cache_memory_bytes:
                kv = float(kv_cache_memory_bytes)
                if weights + activation_reserve_bytes + kv > hbm:
                    error = (f"PP stage {s}: weights {weights / 1e9:.2f} GB + activation "
                             f"reserve {activation_reserve_bytes / 1e9:.2f} GB + "
                             f"kv_cache_memory_bytes {kv / 1e9:.2f} GB exceed the "
                             f"{hbm / 1e9:.0f} GB of one device.")
            else:
                kv = usable - activation_reserve_bytes - weights
                if kv <= 0:
                    error = (f"{self.describe()}: PP stage {s} needs {weights / 1e9:.2f} GB of "
                             f"weights + {activation_reserve_bytes / 1e9:.2f} GB activation "
                             f"reserve per device but only {usable / 1e9:.2f} GB is usable "
                             f"({hbm / 1e9:.0f} GB x gpu_memory_utilization="
                             f"{gpu_memory_utilization}). Increase tp/pp or choose another "
                             f"device.")
            kv = max(0.0, kv) if error is None else 0.0
            out.append({"hbm": hbm, "usable": usable, "weights": weights,
                        "reserve": activation_reserve_bytes, "kv": kv,
                        "kv_tokens": int(kv / self.stage_kv_bytes_per_token(s)),
                        "error": error})
        return out

    def kv_capacity_tokens(self, gpu_memory_utilization: float,
                           activation_reserve_bytes: float,
                           kv_cache_memory_bytes: int | None = None) -> int:
        """Tokens of KV cache the deployment can hold (the tightest device).

        Raises if any device cannot hold its weights. `kv_cache_memory_bytes`
        is per device, as in vLLM.
        """
        stages = self.stage_memory(gpu_memory_utilization, activation_reserve_bytes,
                                   kv_cache_memory_bytes)
        for st in stages:
            if st["error"]:
                raise ValueError(st["error"])
        return min(st["kv_tokens"] for st in stages)

    def describe(self) -> str:
        return (f"{self.spec.num_params() / 1e9:.1f}B params on tp={self.tp} x pp={self.pp} "
                f"({self.num_nodes_used} node(s) of {self.topology.npus_per_rank})")

    def summary(self, gpu_memory_utilization: float | None = None,
                activation_reserve_bytes: float = 0.0,
                kv_cache_memory_bytes: int | None = None) -> dict:
        """JSON-friendly description of the layout (used by the UI diagram)."""
        hw = self.hw
        stages = []
        mem = (self.stage_memory(gpu_memory_utilization, activation_reserve_bytes,
                                 kv_cache_memory_bytes)
               if gpu_memory_utilization else [None] * self.pp)
        for s in range(self.pp):
            first = self.stage_first_layer[s]
            g = self.tp_groups[s]
            stages.append({
                "layers": [first, first + self.stage_layers[s] - 1],
                "num_layers": self.stage_layers[s],
                "has_embedding": s == 0, "has_lm_head": s == self.pp - 1,
                "weight_gb": self.stage_weight_bytes(s) / 1e9,
                "tp_nodes": g.nodes, "tp_per_node": g.per_node,
                "memory": None if mem[s] is None else {
                    k: (v / 1e9 if k in ("hbm", "usable", "weights", "reserve", "kv") else v)
                    for k, v in mem[s].items()},
            })
        out = {
            "tp": self.tp, "pp": self.pp,
            "nodes": self.topology.number_of_ranks,
            "npus_per_node": self.topology.npus_per_rank,
            "nodes_used": self.num_nodes_used,
            "hbm_gb": hw.npu_memory / 1e9,
            "intra_gbps": hw.link_bw(False) / 1e9, "inter_gbps": hw.link_bw(True) / 1e9,
            "stages": stages,
            "pp_boundary_inter_node": self.boundary_inter_node,
            "comm_measured": bool(self.comm),
            "tp_links": [g.link for g in self.tp_groups],
            "pp_boundary_links": self.boundary_link,
            "moe": {"experts": self.spec.num_experts, "top_k": self.spec.num_experts_per_tok,
                    "moe_layers": self.spec.num_moe_layers, "ep": self.ep,
                    "experts_per_device": (self.spec.experts_per_rank(self.ep)
                                           if self.ep > 1 else self.spec.num_experts),
                    "expert_slice": self.spec.moe_intermediate_size // (1 if self.ep > 1 else self.tp)}
            if self.spec.is_moe else None,
            # legacy flat keys
            "stage_layers": self.stage_layers,
            "stage_weight_gb": [round(st["weight_gb"], 3) for st in stages],
            "tp_group_nodes": [st["tp_nodes"] for st in stages],
        }
        if gpu_memory_utilization:
            errs = [m["error"] for m in mem if m["error"]]
            out["errors"] = errs
            out["kv_capacity_tokens"] = 0 if errs else min(m["kv_tokens"] for m in mem)
        return out


def parallelism_errors(spec: ModelSpec, topology: HardwareTopology, tp: int, pp: int,
                       expert_parallel: bool = False) -> list[str]:
    """Reasons vLLM (or the hardware) could not run this TP/PP layout."""
    errors = []
    if tp < 1 or pp < 1:
        errors.append("tp and pp must be >= 1")
    total = topology.number_of_ranks * topology.npus_per_rank
    if tp * pp > total:
        errors.append(f"tp*pp={tp * pp} exceeds the {topology.number_of_ranks}x"
                      f"{topology.npus_per_rank}={total} simulated devices")
    npn = topology.npus_per_rank
    if tp > npn and tp % npn:
        errors.append(f"tp={tp} spans nodes, so it must be a multiple of "
                      f"npus_per_rank={npn}")
    if spec.num_heads % tp:
        errors.append(f"num_attention_heads={spec.num_heads} is not divisible by tp={tp}")
    if not spec.is_mla:
        kv = spec.num_kv_heads
        if (tp <= kv and kv % tp) or (tp > kv and tp % kv):
            errors.append(f"num_key_value_heads={kv} and tp={tp}: one must divide the other")
    if spec.intermediate_size % tp and spec.num_dense_layers:
        errors.append(f"intermediate_size={spec.intermediate_size} is not divisible by tp={tp}")
    ep = expert_parallel and spec.is_moe and tp > 1
    if ep and spec.num_experts < tp:
        errors.append(f"expert parallel over tp={tp} ranks needs at least {tp} experts "
                      f"(model has {spec.num_experts})")
    if spec.is_moe and not ep and spec.moe_intermediate_size % tp:
        errors.append(f"moe_intermediate_size={spec.moe_intermediate_size} is not "
                      f"divisible by tp={tp} (expert parallelism avoids this)")
    if ep and spec.num_shared_experts and \
            (spec.moe_intermediate_size * spec.num_shared_experts) % tp:
        errors.append("the shared-expert intermediate size is not divisible by tp")
    if pp > spec.num_layers:
        errors.append(f"pp={pp} exceeds num_hidden_layers={spec.num_layers}")
    return errors


def validate_parallelism(spec: ModelSpec, topology: HardwareTopology, tp: int, pp: int,
                         expert_parallel: bool = False) -> None:
    """Reject TP/PP layouts that vLLM (or the hardware) could not run."""
    errors = parallelism_errors(spec, topology, tp, pp, expert_parallel)
    if errors:
        raise ValueError("Invalid simulated parallelism: " + "; ".join(errors))

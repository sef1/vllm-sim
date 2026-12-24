# Copyright (c) 2025 The vLLM-Sim authors
# SPDX-License-Identifier: GPL-3.0-only
"""Common benchmark workloads, and downloading them to this machine.

Each workload maps to `vllm bench serve` dataset options, so the simulator and
a real benchmark (`vllm_sim.real`) sample the same prompts. Except for
``random``, a workload must be on this machine before it is used:

* ShareGPT is one JSON file, downloaded into the dataset directory
  (``$PREDSIM_DATASET_DIR``, default ``~/.cache/vllm_sim/datasets``).
* Hugging Face datasets are downloaded once into the Hugging Face datasets
  cache and then read with ``--no-stream`` (no network access per run).

    vllm-sim workloads                      # list, with download status
    vllm-sim workloads download sharegpt    # fetch one
    vllm-sim bench --workload sharegpt ...  # use it
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Workload:
    key: str
    label: str
    kind: str                    # "random" | "sharegpt" | "hf"
    description: str
    repo: str = ""               # Hugging Face dataset repo
    filename: str = ""           # sharegpt: file in the repo
    subset: str | None = None    # hf: --hf-subset
    split: str | None = None     # hf: --hf-split
    size: str = ""               # approximate download size, for the prompt


WORKLOADS: dict[str, Workload] = {w.key: w for w in [
    Workload("random", "Random (synthetic)", "random",
             "Synthetic token prompts with the chosen input/output lengths. No download."),
    Workload("sharegpt", "ShareGPT", "sharegpt",
             "Real chat conversations (ShareGPT V3, as used by vLLM's benchmarks).",
             repo="anon8231489123/ShareGPT_Vicuna_unfiltered",
             filename="ShareGPT_V3_unfiltered_cleaned_split.json", size="about 670 MB"),
    Workload("instructcoder", "InstructCoder", "hf",
             "Code-editing instructions.", repo="likaixin/InstructCoder", split="train",
             size="about 150 MB"),
    Workload("mt-bench", "MT-Bench", "hf",
             "Multi-turn chat benchmark questions (first turn).", repo="philschmid/mt-bench",
             split="train", size="under 1 MB"),
    Workload("humaneval", "HumanEval", "hf",
             "Python programming problems.", repo="openai/openai_humaneval", split="test",
             size="under 1 MB"),
    Workload("gsm8k", "GSM8K", "hf",
             "Grade-school math word problems.", repo="openai/gsm8k", subset="main",
             split="test", size="a few MB"),
    Workload("mlperf-llama2", "MLPerf Llama 2", "hf",
             "MLPerf inference prompts for Llama 2 70B.",
             repo="mgoin/mlperf-inference-llama2-data", split="train", size="about 20 MB"),
]}

# Names the UI used before this catalog existed.
ALIASES = {"InstructCoder": "instructcoder", "MT-Bench": "mt-bench",
           "MLPerf-Llama2": "mlperf-llama2"}


class WorkloadMissing(RuntimeError):
    """The workload is not on this machine yet."""


def get(key: str) -> Workload:
    key = ALIASES.get(key, key)
    if key not in WORKLOADS:
        raise KeyError(f"unknown workload {key!r}; known: {', '.join(WORKLOADS)}")
    return WORKLOADS[key]


def dataset_dir() -> Path:
    return Path(os.environ.get("PREDSIM_DATASET_DIR")
                or Path.home() / ".cache" / "vllm_sim" / "datasets")


def _file(w: Workload) -> Path:
    return dataset_dir() / w.key / w.filename


def _marker(w: Workload) -> Path:
    return dataset_dir() / "hf" / (w.repo.replace("/", "__") + ".json")


def is_available(key: str) -> bool:
    w = get(key)
    if w.kind == "random":
        return True
    if w.kind == "sharegpt":
        return _file(w).is_file()
    return _marker(w).is_file()


def download(key: str) -> None:
    """Download workload ``key`` to this machine (no-op if it is already here)."""
    w = get(key)
    if is_available(w.key):
        return
    if w.kind == "sharegpt":
        from huggingface_hub import hf_hub_download

        dest = _file(w).parent
        dest.mkdir(parents=True, exist_ok=True)
        hf_hub_download(w.repo, w.filename, repo_type="dataset", local_dir=dest)
        return
    try:
        from datasets import load_dataset
    except ImportError as exc:  # pragma: no cover - `datasets` is a dependency
        raise RuntimeError("downloading Hugging Face workloads needs the `datasets` "
                           "package: pip install datasets") from exc
    ds = load_dataset(w.repo, name=w.subset, split=w.split)  # fills the HF datasets cache
    m = _marker(w)
    m.parent.mkdir(parents=True, exist_ok=True)
    m.write_text(json.dumps({"repo": w.repo, "subset": w.subset, "split": w.split,
                             "rows": len(ds)}))


def bench_args(key: str, output_len: int | None = None) -> list[str]:
    """`vllm bench serve` dataset options for workload ``key`` (not for
    ``random``'s length options, which the caller adds)."""
    w = get(key)
    if w.kind == "random":
        return ["--dataset-name", "random"]
    if not is_available(w.key):
        raise WorkloadMissing(
            f"workload {w.key!r} is not downloaded ({w.size}); run "
            f"`vllm-sim workloads download {w.key}` or pass --download")
    if w.kind == "sharegpt":
        a = ["--dataset-name", "sharegpt", "--dataset-path", str(_file(w))]
        if output_len:
            a += ["--sharegpt-output-len", str(int(output_len))]
        return a
    a = ["--dataset-name", "hf", "--dataset-path", w.repo, "--no-stream"]
    if w.subset:
        a += ["--hf-subset", w.subset]
    if w.split:
        a += ["--hf-split", w.split]
    if output_len:
        a += ["--hf-output-len", str(int(output_len))]
    return a


def catalog() -> list[dict]:
    """The workloads with their download status (for the UI and `vllm-sim workloads`)."""
    return [{"key": w.key, "label": w.label, "kind": w.kind, "description": w.description,
             "source": w.repo, "size": w.size, "available": is_available(w.key)}
            for w in WORKLOADS.values()]


def expand_argv(argv: list[str]) -> list[str]:
    """Replace ``--workload NAME`` (and ``--download``) with the dataset options.
    With ``--download``, a missing workload is downloaded first."""
    out, name, fetch, i = [], None, False, 0
    while i < len(argv):
        a = argv[i]
        if a == "--workload" and i + 1 < len(argv):
            name, i = argv[i + 1], i + 2
            continue
        if a.startswith("--workload="):
            name, i = a.split("=", 1)[1], i + 1
            continue
        if a == "--download":
            fetch, i = True, i + 1
            continue
        out.append(a)
        i += 1
    if name is None:
        if fetch:
            raise SystemExit("--download needs --workload NAME")
        return out
    if fetch:
        download(name)
    try:
        return out + bench_args(name)
    except (KeyError, WorkloadMissing) as exc:
        raise SystemExit(f"vllm-sim: {exc.args[0]}") from None

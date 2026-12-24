# Copyright (c) 2025 The vLLM-Sim authors
# SPDX-License-Identifier: GPL-3.0-only
"""Workload catalog: dataset options and download status (no network)."""
import json

import pytest

from vllm_sim import workloads as wl


@pytest.fixture
def ddir(monkeypatch, tmp_path):
    monkeypatch.setenv("PREDSIM_DATASET_DIR", str(tmp_path))
    return tmp_path


def test_random_needs_no_download(ddir):
    assert wl.is_available("random")
    assert wl.bench_args("random") == ["--dataset-name", "random"]


def test_missing_workload_is_reported(ddir):
    assert not wl.is_available("sharegpt")
    assert not wl.is_available("mt-bench")
    with pytest.raises(wl.WorkloadMissing, match="vllm-sim workloads download sharegpt"):
        wl.bench_args("sharegpt")


def test_sharegpt_args_point_at_local_file(ddir):
    w = wl.get("sharegpt")
    f = ddir / "sharegpt" / w.filename
    f.parent.mkdir(parents=True)
    f.write_text("[]")
    assert wl.is_available("sharegpt")
    assert wl.bench_args("sharegpt", 64) == ["--dataset-name", "sharegpt", "--dataset-path",
                                             str(f), "--sharegpt-output-len", "64"]


def test_hf_args_read_the_local_copy(ddir):
    w = wl.get("gsm8k")
    m = ddir / "hf" / (w.repo.replace("/", "__") + ".json")
    m.parent.mkdir(parents=True)
    m.write_text(json.dumps({"repo": w.repo}))
    assert wl.is_available("gsm8k")
    assert wl.bench_args("gsm8k", 32) == [
        "--dataset-name", "hf", "--dataset-path", "openai/gsm8k", "--no-stream",
        "--hf-subset", "main", "--hf-split", "test", "--hf-output-len", "32"]


def test_old_ui_names_and_unknown(ddir):
    assert wl.get("MT-Bench").key == "mt-bench"
    with pytest.raises(KeyError):
        wl.get("no-such-workload")


def test_catalog_paths_are_supported_by_vllm():
    """Every Hugging Face workload must be one vLLM's `get_samples` knows."""
    from vllm.benchmarks.datasets import HuggingFaceDataset

    def subclasses(c):
        for s in c.__subclasses__():
            yield s
            yield from subclasses(s)
    known = {p for c in subclasses(HuggingFaceDataset) for p in c.SUPPORTED_DATASET_PATHS}
    for w in wl.WORKLOADS.values():
        if w.kind == "hf":
            assert w.repo in known, w.repo


def test_expand_argv(ddir):
    argv = ["bench", "--model", "m", "--workload", "random", "--num-prompts", "5"]
    assert wl.expand_argv(argv) == ["bench", "--model", "m", "--num-prompts", "5",
                                    "--dataset-name", "random"]
    assert wl.expand_argv(["bench", "--model", "m"]) == ["bench", "--model", "m"]
    with pytest.raises(SystemExit, match="not downloaded"):
        wl.expand_argv(["bench", "--workload=sharegpt"])
    with pytest.raises(SystemExit, match="unknown workload"):
        wl.expand_argv(["bench", "--workload", "nope"])

# Copyright (c) 2025 The vLLM-Sim authors
# SPDX-License-Identifier: GPL-3.0-only
"""End-to-end tests: real vLLM scheduler + SimWorker + virtual clock.

Needs vLLM 0.33 and a locally cached small model (TinyLlama by default).
"""
import os

import pytest

MODEL = os.environ.get("PREDSIM_TEST_MODEL", "TinyLlama/TinyLlama-1.1B-Chat-v1.0")

from vllm_sim.driver import EngineOptions, SimRequest, build_engine, simulate  # noqa: E402
from vllm_sim.settings import SimSettings  # noqa: E402


def _have_model() -> bool:
    try:
        from huggingface_hub import try_to_load_from_cache
        return isinstance(try_to_load_from_cache(MODEL, "config.json"), str)
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _have_model(), reason=f"{MODEL} not cached")

_ENGINES = {}


def engine_for(tp=1, kv_bytes=None):
    key = (tp, kv_bytes)
    if key not in _ENGINES:
        _ENGINES[key] = build_engine(
            EngineOptions(model=MODEL, kv_cache_memory_bytes=kv_bytes,
                          enable_prefix_caching=False),
            SimSettings(device="Nvidia_H800", tp=tp))
    return _ENGINES[key]


def reqs(n, prompt_len=256, out=16, gap=0.0):
    return [SimRequest(f"r{i}", [1000 + (i * 7 + j) % 20000 for j in range(prompt_len)],
                       prompt_len, out, i * gap) for i in range(n)]


def worker_cost_model(engine):
    executor = engine.engine_core.engine_core.model_executor
    return executor.driver_worker.worker.cost_model


def test_single_request_itl_equals_cost_model():
    eng = engine_for()
    sim = simulate(eng, reqs(1, prompt_len=256, out=8))
    rec = sim["records"]["r0"]
    cm = worker_cost_model(eng)
    assert rec.ttft == pytest.approx(cm.step([(0, 256)]).seconds, rel=1e-9)
    expected = [cm.step([(256 + k, 1)]).seconds for k in range(7)]
    assert rec.itl == pytest.approx(expected, rel=1e-9)
    assert len(rec.token_times) == 8


def test_deterministic():
    eng = engine_for()
    a = simulate(eng, reqs(30, gap=0.01))
    b = simulate(eng, reqs(30, gap=0.01))
    ta = {k: v.token_times for k, v in a["records"].items()}
    tb = {k: v.token_times for k, v in b["records"].items()}
    assert ta == tb


def test_tp_reduces_ttft():
    one = simulate(engine_for(tp=1), reqs(1, prompt_len=1024, out=2))
    four = simulate(engine_for(tp=4), reqs(1, prompt_len=1024, out=2))
    assert four["records"]["r0"].ttft < one["records"]["r0"].ttft


def test_preemption_under_kv_pressure():
    from vllm_sim.recorder import get_recorder

    # ~22.5 KB/token for TinyLlama -> room for ~2600 tokens (vLLM requires at
    # least one max_model_len=2048 sequence); 16 x 700 tokens oversubscribe it.
    eng = engine_for(kv_bytes=60_000_000)
    sim = simulate(eng, reqs(16, prompt_len=400, out=300))
    assert all(r.finish is not None for r in sim["records"].values())
    assert sum(row.get("preempted", 0) for row in get_recorder().sched) > 0

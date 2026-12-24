# Copyright (c) 2025 The vLLM-Sim authors
# SPDX-License-Identifier: GPL-3.0-only
"""Measured intra-node communication (GPU profile `comm` tables) and
arrival-schedule parity with `vllm bench serve`."""
import json
import math

import numpy as np
import pytest

from vllm_sim.arrivals import arrival_times
from vllm_sim import calibration as cal
from vllm_sim.calibration import gpu_comm
from vllm_sim.hw_config import DeviceType, HardwareTopology
from vllm_sim.model_spec import ModelSpec
from vllm_sim.placement import Placement, interp_us, link_class

QWEN14B = ModelSpec(hidden_size=5120, num_layers=48, num_heads=40, num_kv_heads=8,
                    head_size=128, intermediate_size=13824, vocab_size=152064)


def a6000(npn=8):
    return HardwareTopology.create(1, npn, device_type=DeviceType.NVidiaA6000)


# Synthetic `comm` tables ([bytes, microseconds]; round numbers, not a
# measurement): 8 PCIe devices, 2 per switch, 4 per CPU socket.
SYNTH_COMM = {
    "devices_per_switch": 2, "devices_per_socket": 4, "devices_per_node": 8,
    "all_reduce": {"2_pix": [[4096, 5.0], [16777216, 800.0]],
                   "8_sys": [[4096, 50.0], [16777216, 8000.0]]},
    "all_gather": {"2_pix": [[4096, 5.0], [16777216, 800.0]],
                   "8_sys": [[4096, 50.0], [16777216, 8000.0]]},
    "pp_send": {"2": [[4096, 500.0], [16777216, 1500.0]]},
}


@pytest.fixture
def synth_comm(monkeypatch, tmp_path):
    """A synthetic Nvidia_A6000 GPU profile with `comm` tables, and no others."""
    (tmp_path / "gpu").mkdir()
    (tmp_path / "gpu" / "a6000.json").write_text(json.dumps(
        {"device": "Nvidia_A6000", "values": {}, "comm": SYNTH_COMM}))
    monkeypatch.setenv("PREDSIM_PROFILES", str(tmp_path))
    monkeypatch.setenv("PREDSIM_PROFILE_CACHE", str(tmp_path / "cache"))
    cal.clear_cache()
    yield SYNTH_COMM
    cal.clear_cache()


def test_interp_us():
    t = [[100, 10.0], [200, 20.0], [400, 30.0]]
    assert interp_us(t, 50) == pytest.approx(10e-6)       # below: first entry
    assert interp_us(t, 150) == pytest.approx(15e-6)      # linear inside
    assert interp_us(t, 600) == pytest.approx(40e-6)      # last slope beyond


def test_link_class_follows_pcie_topology():
    comm = {"devices_per_switch": 2, "devices_per_socket": 4, "devices_per_node": 8}
    assert link_class([0, 1], comm) == "pix"
    assert link_class([2, 3], comm) == "pix"
    assert link_class([0, 2], comm) == "node"
    assert link_class([4, 5, 6, 7], comm) == "node"
    assert link_class([3, 4], comm) == "sys"
    assert link_class(range(8), comm) == "sys"


def test_a6000_uses_measured_tables(synth_comm):
    comm = gpu_comm("Nvidia_A6000")
    assert comm and {"all_reduce", "all_gather", "pp_send"} <= set(comm)
    pl = Placement(QWEN14B, a6000(), tp=8)
    assert pl.tp_groups[0].link == "sys"
    nbytes = 512 * 5120 * 2
    assert pl.allreduce_time(nbytes, 0) == pytest.approx(
        interp_us(comm["all_reduce"]["8_sys"], nbytes))
    pl2 = Placement(QWEN14B, a6000(), tp=2, pp=4)
    assert [g.link for g in pl2.tp_groups] == ["pix"] * 4
    # Each of the 3 PP boundaries uses the measured pp_send table.
    assert pl2.pp_send_time(2 * 2 * 5120) == pytest.approx(
        3 * interp_us(comm["pp_send"]["2"], 2 * 2 * 5120))


def test_comm_profile_can_be_disabled(synth_comm, monkeypatch):
    monkeypatch.setenv("PREDSIM_COMM_PROFILE", "0")
    topo = a6000()
    assert topo.comm is None
    pl = Placement(QWEN14B, topo, tp=8)
    assert pl.tp_groups[0].link == ""


def test_other_devices_unaffected(synth_comm):
    assert HardwareTopology.create(1, 8, device_type=DeviceType.NVidiaH800).comm is None


def test_arrivals_match_vllm_bench_serve():
    """vllm bench serve: np.random.seed(seed); np.random.gamma per request; rescale."""
    n, rate, seed = 200, 4.0, 0
    np.random.seed(seed)
    d = np.cumsum([np.random.gamma(shape=1.0, scale=1.0 / rate) for _ in range(n)])
    d = d * (n / rate) / d[-1]
    assert arrival_times(n, request_rate=rate, seed=seed) == pytest.approx(list(d))
    assert not math.isclose(arrival_times(n, rate, seed=1)[0], d[0])

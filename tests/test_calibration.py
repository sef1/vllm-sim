# Copyright (c) 2025 The vLLM-Sim authors
# SPDX-License-Identifier: GPL-3.0-only
import json

import pytest

from vllm_sim import calibration as cal
from vllm_sim.calibration_fit import _linfit, _nnls2


@pytest.fixture
def fresh(monkeypatch, tmp_path):
    """Profile caches cleared, with an extra profile directory and an empty
    measured-profile cache."""
    (tmp_path / "gpu").mkdir()
    (tmp_path / "host").mkdir()
    monkeypatch.setenv("PREDSIM_PROFILES", str(tmp_path))
    monkeypatch.setenv("PREDSIM_PROFILE_CACHE", str(tmp_path / "cache"))
    cal.gpu_profiles.cache_clear()
    cal.host_profiles.cache_clear()
    yield tmp_path
    cal.gpu_profiles.cache_clear()
    cal.host_profiles.cache_clear()


# Synthetic profiles (round numbers, not measurements): the package ships none.
SYNTH_GPU = {"device": "Nvidia_A6000", "description": "synthetic test profile",
             "values": {"compute_util": 0.7, "mem_bw_util": 0.9, "attn_bw_util": 0.7,
                        "idle_wakeup_floor_ms": 20.0, "step_overhead_ms": 1.0,
                        "step_overhead_us_per_seq": 40.0, "step_overhead_max_seqs": 16}}
SYNTH_HOST = {"name": "test-host", "cpu": None, "description": "synthetic test profile",
              "values": {"frontend_in_ms": 10.0, "frontend_in_us_per_token": 5.0,
                         "frontend_out_ms": 2.0, "frontend_service_ms": 1.0,
                         "frontend_service_us_per_token": 5.0,
                         "frontend_us_per_output_token": 40.0}}


@pytest.fixture
def synth(fresh):
    """``fresh`` plus one synthetic GPU profile and one synthetic host profile."""
    (fresh / "gpu" / "a6000.json").write_text(json.dumps(SYNTH_GPU))
    (fresh / "host" / "test-host.json").write_text(json.dumps(SYNTH_HOST))
    return fresh


def test_gpu_profile_and_defaults(synth):
    assert cal.gpu_calibration("Nvidia_A6000")["mem_bw_util"] == 0.9
    assert cal.gpu_calibration("Nvidia_H20") == cal.GPU_DEFAULT


def test_no_profiles_uses_defaults(fresh):
    assert cal.gpu_calibration("Nvidia_A6000") == cal.GPU_DEFAULT
    assert set(cal.host_profiles()) == {cal.NONE}


def test_host_profiles(synth):
    assert cal.host_calibration("none") == cal.HOST_NONE
    assert cal.host_calibration(None) == cal.HOST_NONE
    assert cal.host_calibration("test-host")["frontend_in_ms"] == 10.0
    assert cal.gpu_calibration("Nvidia_A6000")["step_overhead_ms"] == 1.0
    with pytest.raises(KeyError):
        cal.host_calibration("no-such-cpu")


def test_combined_calibration_keeps_both_parts(synth):
    c = cal.calibration("Nvidia_A6000", "test-host")
    assert c["compute_util"] == 0.7 and c["frontend_in_ms"] == 10.0
    assert set(c) == set(cal.GPU_KEYS) | set(cal.HOST_KEYS)


def test_extra_profile_dir_and_local_match(fresh, monkeypatch):
    (fresh / "host" / "x.json").write_text(json.dumps(
        {"name": "my-cpu", "cpu": "Test CPU 9000", "values": {"frontend_out_ms": 3.0}}))
    (fresh / "gpu" / "y.json").write_text(json.dumps(
        {"device": "Nvidia_H20", "values": {"compute_util": 0.5}}))
    assert cal.host_calibration("my-cpu")["frontend_out_ms"] == 3.0
    assert cal.host_calibration("my-cpu")["frontend_in_ms"] == 0.0  # unset -> 0
    assert cal.gpu_calibration("Nvidia_H20")["compute_util"] == 0.5
    monkeypatch.setattr(cal, "local_cpu", lambda: "Test CPU 9000")
    assert cal.local_host_profile() == "my-cpu"


def test_auto_profile_resolution(fresh, monkeypatch):
    monkeypatch.setattr(cal, "local_cpu", lambda: "Test CPU 9000")
    assert cal.auto_profile_name() is None
    with pytest.raises(KeyError):
        cal.host_calibration("auto")
    d = fresh / "cache" / "host"
    d.mkdir(parents=True)
    prof = {"name": cal.auto_name(), "cpu": "Test CPU 9000", "auto": True,
            "fitted": {"vllm": cal._vllm_version()}, "values": {"frontend_in_ms": 7.0}}
    (d / f"{cal.auto_name()}.json").write_text(json.dumps(prof))
    cal.clear_cache()
    assert cal.auto_profile_name() == cal.auto_name()
    assert cal.host_calibration("auto")["frontend_in_ms"] == 7.0
    assert cal.local_host_profile() == cal.auto_name()
    # measured on another CPU or vLLM version: measure again
    monkeypatch.setattr(cal, "local_cpu", lambda: "Other CPU")
    assert cal.auto_profile_name() is None
    monkeypatch.setattr(cal, "local_cpu", lambda: "Test CPU 9000")
    (d / f"{cal.auto_name()}.json").write_text(json.dumps({**prof, "fitted": {"vllm": "0.0.1"}}))
    cal.clear_cache()
    assert cal.auto_profile_name() is None


def test_cli_settings_profile_with_override(synth):
    from vllm_sim.calibration_fit import _parse_bench
    from vllm_sim.cli import _settings

    args = _parse_bench(["--model", "m", "--device", "Nvidia_A6000", "--host-profile", "test-host",
                         "--step-overhead-ms", "0", "--frontend-in-ms", "1"])
    s = _settings(args)
    assert s.compute_util == 0.7 and s.host_profile == "test-host"
    assert s.step_overhead_ms == 0.0            # explicit flag wins
    assert s.step_overhead_us_per_seq == 40.0   # rest from the GPU profile
    assert s.frontend_in_ms == 1.0 and s.frontend_out_ms == 2.0
    s = _settings(_parse_bench(["--model", "m", "--device", "Nvidia_H20"]))
    assert s.compute_util == 0.6 and s.frontend_in_ms == 0.0 and s.host_profile == "none"


def test_fit_helpers():
    b, a = _linfit([0, 10, 20], [1.0, 2.0, 3.0])
    assert a == pytest.approx(1.0) and b == pytest.approx(0.1)
    # y = 2 + 0.5 * n
    n = [1, 4, 16, 64]
    c = _nnls2([1.0] * 4, n, [2 + 0.5 * x for x in n], [1.0] * 4)
    assert c == pytest.approx([2.0, 0.5])
    # negative slope is clipped to 0
    c = _nnls2([1.0] * 3, [1, 2, 3], [3.0, 2.0, 1.0], [1.0] * 3)
    assert c[1] == 0.0 and c[0] == pytest.approx(2.0)


def test_worker_overhead_per_layer(fresh):
    (fresh / "gpu" / "a.json").write_text(json.dumps(
        {"device": "Nvidia_H20", "values": {"step_overhead_ms": 9.0},
         "worker_overhead": {"layer_us": 50.0, "step_ms": 0.5}}))
    table = cal.gpu_worker_overhead("Nvidia_H20")
    assert cal.worker_fixed_ms(table, 40) == pytest.approx(0.5 + 2.0)
    assert cal.gpu_worker_overhead("Nvidia_H800") is None  # no table: step_overhead_ms

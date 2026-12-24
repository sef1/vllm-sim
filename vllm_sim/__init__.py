# Copyright (c) 2025 The vLLM-Sim authors
# SPDX-License-Identifier: GPL-3.0-only
"""vllm-sim (PredSim): simulate vLLM serving on modeled hardware.

Registered as a vLLM platform plugin; it only activates when the environment
variable ``PREDSIM_ENABLE=1`` is set, so normal vLLM runs are unaffected.
"""
import os

__version__ = "0.2.0"


def register_platform() -> str | None:
    """`vllm.platform_plugins` entry point (must be idempotent)."""
    if os.environ.get("PREDSIM_ENABLE") == "1":
        return "vllm_sim.platform.SimPlatform"
    return None

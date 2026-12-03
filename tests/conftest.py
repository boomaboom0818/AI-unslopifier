"""Ensure AMD RDNA3 Phoenix iGPU override is set before pytest/plugins import torch."""
import os

if os.path.exists("/dev/kfd"):
    os.environ.setdefault("HSA_OVERRIDE_GFX_VERSION", "11.0.2")
    os.environ.setdefault("HSA_ENABLE_SDMA", "0")

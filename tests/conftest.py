"""Disable ROCm SDMA by default before the tests initialize HIP."""
import os

if os.path.exists("/dev/kfd"):
    os.environ.setdefault("HSA_ENABLE_SDMA", "0")

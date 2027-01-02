"""Rendering backends and their process-local scratch space."""

import subprocess
from pathlib import Path

from robocare import paths

RUNTIME_DIR = Path(paths.CACHE)
DEFAULT_LUMEN_CACHE_GIB = 64
DEFAULT_RENDER_CACHE = RUNTIME_DIR / "render-cache"
RENDER_WORK_DIR = RUNTIME_DIR / "render-work"
GPU_GATE = "ROBOCARE_GPU_GATE"


def _request_lumen_rt(gpu):
    """Select the physical NVIDIA adapter, never the first device in the machine."""
    try:
        name = subprocess.check_output(
            ["nvidia-smi", "-i", gpu, "--query-gpu=name", "--format=csv,noheader"], text=True, timeout=10
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return "RTX" in name.upper().split()

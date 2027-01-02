"""Read-only hardware inventory for planning. No model, renderer or asset downloads."""

import ctypes.util
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from robocare import cores
from robocare.harness import batch, devices
from robocare.harness.run_code import landlock
from robocare.render import lumen


def cpu_group(name, allowed):
    """Count allowed logical processors in each hybrid CPU group when Linux identifies it."""
    try:
        cpu_ids = set()
        for item in Path(f"/sys/devices/cpu_{name}/cpus").read_text().strip().split(","):
            lo, _, hi = item.partition("-")
            cpu_ids.update(range(int(lo), int(hi or lo) + 1))
        return len(cpu_ids & allowed)
    except (OSError, ValueError):
        return None


def adapters():
    mask = devices.visible_ids(os.environ.get("CUDA_VISIBLE_DEVICES"))
    for index, (total, free) in batch.gpu_table().items():
        if mask is not None and index not in mask:
            continue
        try:
            adapter = lumen._vulkan_adapter(str(index), lumen.vulkan_environment(str(index)))
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError):
            adapter = None
        hardware = lumen._request_lumen_rt(str(index))
        yield dict(
            index=index,
            total_gib=round(total, 2),
            free_gib=round(free, 2),
            vulkan_adapter=adapter,
            request_hardware_rt=hardware,
            estimated_slots=batch.lumen_capacity(free, hardware=hardware) if adapter is not None else 0,
        )


def report():
    allowed = set(os.sched_getaffinity(0))
    return dict(
        architecture=platform.machine(),
        cpu=dict(
            allowed_logical=len(allowed),
            usable=cores.usable_cores(),
            planning=cores.cores(quiet=True),
            performance_logical=cpu_group("core", allowed),
            efficiency_logical=cpu_group("atom", allowed),
        ),
        host_available_gib=cores.memory_gib(),
        build_jobs=cores.build_jobs(),
        checkout_free_gib=round(shutil.disk_usage(ROOT).free / 2**30, 2),
        sandbox=dict(
            landlock_abi=landlock.abi(),
            minimum_abi=landlock.NETWORK_ABI,
            seccomp_library=bool(ctypes.util.find_library("seccomp")),
        ),
        visible_gpus=list(adapters()),
    )


if __name__ == "__main__":
    try:
        print(json.dumps(report(), indent=2))
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

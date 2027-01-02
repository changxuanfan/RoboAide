"""CPU affinity and quota shared by simulation and scheduling."""

import os

CGROUP_CPU_MAX = "/sys/fs/cgroup/cpu.max"


def cgroup_cpus(path=CGROUP_CPU_MAX):
    """Whole CPUs the cgroup CPU quota allows ("QUOTA PERIOD" in cpu.max; at least 1), or None when no quota is set / readable."""
    try:
        quota, period = open(path).read().split()[:2]
        if quota == "max":
            return None
        return max(1, int(quota) // max(1, int(period)))
    except (OSError, ValueError):
        return None


def usable_cores(affinity=None, quota_path=CGROUP_CPU_MAX):
    """CPUs this process may actually use: its affinity (os.sched_getaffinity(0); `affinity`: a set or count for tests), capped by
    the cgroup quota (cgroup_cpus) when one is set."""
    if affinity is None:
        try:
            affinity = os.sched_getaffinity(0)
        except (AttributeError, OSError):
            affinity = os.cpu_count() or 1
    n = len(affinity) if hasattr(affinity, "__len__") else int(affinity)
    q = cgroup_cpus(quota_path)
    return max(1, min(n, q) if q else n)

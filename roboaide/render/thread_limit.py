"""Thread cap for a bpy process: a render job runs no more threads than the cores it was given.

Blender's task scheduler (TBB: depsgraph evaluation, modifiers, mesh work, Cycles' scene sync, OIDN / Embree on the CPU) runs one
worker thread per CPU of the machine in every bpy process unless told otherwise; Blender's own `-t N` does that with a
tbb::global_control(max_allowed_parallelism, N), and the bpy module has no command line. cap(n) creates the same object on the libtbb
the bpy module loaded (ctypes, the library's exported tbb::detail::r1 entry points) and keeps it for the life of the process. Cycles'
FIXED render threads add their own limit; the lower one holds. No bpy import here (beside blender_worker.py; tested alone).
early(argv) caps BEFORE `import bpy`: it loads the bpy module's own libtbb first (the module then binds to that copy), because
Blender's start-up already runs parallel work (each shard process started about 12 runnable threads at `import bpy`).

DEFAULT thread budget for the scene build and render when nothing sets one: budget() = min(16, usable cores - 1), at
least 1, where usable cores = this process's CPU affinity (os.sched_getaffinity), further capped by the cgroup CPU quota
(/sys/fs/cgroup/cpu.max) when one is set -- never the host's cpu_count. A number given by the caller wins: an explicit setting
(machine.threads, a shard job's "threads", a tool's --threads) first, else the cores a scheduler allotted to the job (passed by the
caller; the engine reads no environment variable). The callers' split of that total (review.py thread_budget: mask pool, render processes;
shards.build: shard builders) is unchanged."""
import ctypes
import importlib.util
import json
import os

DEFAULT_MAX_THREADS = 16           # the default budget's ceiling (min(16, usable - 1))
CGROUP_CPU_MAX = "/sys/fs/cgroup/cpu.max"

_KEEP = []
_LIB = []
MAX_ALLOWED_PARALLELISM = 0       # tbb::global_control::parameter


class _GlobalControl(ctypes.Structure):          # tbb::detail::d1::global_control: value, reserved, parameter
    _fields_ = [("value", ctypes.c_size_t), ("reserved", ctypes.c_ssize_t), ("param", ctypes.c_int)]


def _lib():
    if _LIB:
        return _LIB[0]
    path = None
    try:
        path = next((ln.split()[-1] for ln in open("/proc/self/maps") if "/libtbb.so" in ln), None)
    except OSError:
        pass
    return ctypes.CDLL(path or "libtbb.so.12")


def active():
    """The active max_allowed_parallelism of this process's TBB (its default concurrency when nothing limits it)."""
    f = _lib()._ZN3tbb6detail2r127global_control_active_valueEi
    f.restype, f.argtypes = ctypes.c_size_t, [ctypes.c_int]
    return int(f(MAX_ALLOWED_PARALLELISM))


def cap(n):
    """At most n threads of this process compute at once in TBB. Returns the active limit afterwards."""
    create = _lib()._ZN3tbb6detail2r16createERNS0_2d114global_controlE
    create.argtypes = [ctypes.POINTER(_GlobalControl)]
    gc = _GlobalControl(max(1, int(n)), 0, MAX_ALLOWED_PARALLELISM)
    create(ctypes.byref(gc))
    _KEEP.append(gc)                              # destroying it would lift the limit
    return active()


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


def budget(explicit=None, allotted=None, usable=None):
    """The thread budget of a scene build / render: `explicit` (machine.threads, a --threads argument) when given,
    else `allotted` (the cores a scheduler gave the job, passed by the caller), else the default min(DEFAULT_MAX_THREADS, usable - 1), at least 1, with
    `usable` = usable_cores() unless given."""
    for n in (explicit, allotted):
        if n and int(n) > 0:
            return int(n)
    u = usable_cores() if usable is None else int(usable)
    return max(1, min(DEFAULT_MAX_THREADS, u - 1))


def threads_of(argv):
    """The thread share a worker started as `blender_worker.py SCENE [--shard JOB]` was given: the shard job's "threads", else
    machine.threads of the scene's look (static.json); 0 when none (the worker then uses budget(), the default)."""
    if len(argv) > 3 and argv[2] == "--shard":
        n = int(json.load(open(argv[3])).get("threads") or 0)
        if n:
            return n
    spec = json.load(open(os.path.join(argv[1], "static.json")))
    return int(((spec.get("look") or {}).get("machine") or {}).get("threads") or 0)


def early(argv):
    """Before `import bpy`: load the bpy module's libtbb (bpy/lib/libtbb.so.12) and cap it at threads_of(argv), else at the default
    budget(). Returns a record dict(threads, source=given|default, tbb=active limit) or dict(threads, tbb_error=...)."""
    rec = dict(threads=None)
    try:
        given = threads_of(argv)
        n = budget(explicit=given)
        rec.update(threads=n, source="given" if given > 0 else "default")
        sp = importlib.util.find_spec("bpy")
        path = os.path.join(os.path.dirname(sp.origin), "lib", "libtbb.so.12") if sp and sp.origin else None
        if path and os.path.exists(path):
            _LIB.append(ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL))
        rec["tbb"] = cap(n)
    except Exception as e:                       # the process runs uncapped; reported in the start-up timings
        rec["tbb_error"] = f"{type(e).__name__}: {e}"
    return rec

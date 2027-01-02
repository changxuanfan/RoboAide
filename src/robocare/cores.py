"""CPU planning budget for batch hints and depth rays, not a limit on processes or MuJoCo threads.

    detected   usable_cores(): this process's CPU affinity, capped by the cgroup CPU quota (src/robocare/render/thread_limit.py)
    default    min(DEFAULT_MAX, usable - headroom), headroom = max(2, 10 % of usable rounded up), at least 1
    override   a number given by the caller (`run BATCH.yaml --cores N`) or the environment variable ROBOCARE_CORES,
               clamped to 1 .. usable

choose() returns the number with the reason; cores() returns the number and writes that reason to stderr once per process."""

import os
import sys

from .render.thread_limit import usable_cores

DEFAULT_MAX = 32
ENV = "ROBOCARE_CORES"
_TOLD = set()


def headroom(usable):
    """Cores left free by the default: 10 % of the usable ones (rounded up), at least 2."""
    return max(2, -(-int(usable) // 10))


def choose(explicit=None, usable=None, environ=None):
    """(cores, reason). explicit: a number from the caller (None or 0: none); else ROBOCARE_CORES in `environ` (os.environ when
    None); else the default. usable: the detected count (usable_cores() when None)."""
    u = max(1, int(usable_cores() if usable is None else usable))
    environ = os.environ if environ is None else environ
    for given, where in ((explicit, "given"), (environ.get(ENV), ENV)):
        if given not in (None, "", 0, "0"):
            n = int(given)
            m = max(1, min(n, u))
            return m, f"{where} {n}" + (f", clamped to the {u} usable" if m != n else "") + f" ({u} usable)"
    m = max(1, min(DEFAULT_MAX, u - headroom(u)))
    return m, f"default min({DEFAULT_MAX}, {u} usable - {headroom(u)} headroom)"


def cores(explicit=None, quiet=False):
    """choose()'s number; its reason goes to stderr the first time it is decided in this process (not with quiet)."""
    n, why = choose(explicit)
    if not quiet and why not in _TOLD:
        _TOLD.add(why)
        print(f"robocare: CPU planning budget: {n} core(s): {why}", file=sys.stderr)
    return n


def memory_gib():
    """RAM available to this process, including a container limit when set."""
    from pathlib import Path

    try:
        rows = Path("/proc/meminfo").read_text().splitlines()
        free = next(int(row.split()[1]) for row in rows if row.startswith("MemAvailable:")) * 1024
        limit = Path("/sys/fs/cgroup/memory.max")
        if limit.exists() and (cap := limit.read_text().strip()) != "max":
            free = min(free, int(cap) - int(limit.with_name("memory.current").read_text()))
        return max(0, free) / 2**30
    except (OSError, ValueError, StopIteration, IndexError):
        return None


def parallel_limit(threads):
    """Leave CPU headroom for rendering. Keep a conservative RAM allowance per editor and world."""
    # A single host reading is advisory. Existing jobs and page caches can change during launch.
    ram = memory_gib()
    cap = cores(quiet=True) // threads
    if ram is not None:
        cap = min(cap, int(ram // 12))
    return max(1, cap)


def check_allocation(threads, slots, *, live=True):
    """Fail early on an impossible request. A budget below the hardware limit remains advisory."""
    usable = usable_cores()
    if threads > usable or threads * slots > usable:
        raise ValueError(
            f"{slots} workers × {threads} physics threads exceed {usable} usable logical CPUs. Reduce parallel or threads."
        )
    if live and slots > 1 and (ram := memory_gib()) is not None and slots * 8 > ram:
        raise ValueError(f"Only {ram:.1f} GiB of RAM available for {slots} workers. Reduce parallel.")


def render_threads(slots):
    # UE uses this as a sizing hint, not an affinity mask. The editor is mostly idle between requests.
    return max(1, min(6, cores(quiet=True) // max(1, slots)))


def build_jobs():
    free = memory_gib()
    return max(1, min(12, usable_cores() - 1, int(free // 2) if free is not None else 4))

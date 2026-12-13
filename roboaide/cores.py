"""How many CPU cores RoboAide uses when nothing says otherwise: a fixed ceiling with headroom, never every core it can see.

    detected   usable_cores(): this process's CPU affinity, capped by the cgroup CPU quota (roboaide/render/thread_limit.py)
    default    min(DEFAULT_MAX, usable - headroom), headroom = max(2, 10 % of usable rounded up), at least 1
    override   a number given by the caller (`run BATCH.yaml --cores N`) or the environment variable ROBOAIDE_CORES,
               clamped to 1 .. usable

choose() returns the number with the reason; cores() returns the number and writes that reason to stderr once per process."""
import os
import sys

from .render.thread_limit import usable_cores

DEFAULT_MAX = 32
ENV = "ROBOAIDE_CORES"
_TOLD = set()


def headroom(usable):
    """Cores left free by the default: 10 % of the usable ones (rounded up), at least 2."""
    return max(2, -(-int(usable) // 10))


def choose(explicit=None, usable=None, environ=None):
    """(cores, reason). explicit: a number from the caller (None or 0: none); else ROBOAIDE_CORES in `environ` (os.environ when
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
        print(f"roboaide: using {n} CPU core(s): {why}", file=sys.stderr)
    return n

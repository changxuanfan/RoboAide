"""The default CPU core count (roboaide/cores.py): min(32, usable - headroom), headroom max(2, 10 %), with an override clamped to
the usable cores; usable = affinity capped by the cgroup quota. Fake affinity and quota values, nothing read from this machine.

    PYTHONPATH=. .venv/bin/python tests/unit/test_cores.py
"""
import os
import tempfile

from roboaide import cores
from roboaide.render.thread_limit import usable_cores
from tests.helpers import Check

check = Check("default CPU cores")
ok = check.ok
N = lambda u, **kw: cores.choose(usable=u, environ=kw.pop("environ", {}), **kw)[0]

ok("default: 4 usable -> 2, 16 -> 14, 96 -> 32 (never all of them), 1 -> 1",
   [N(4), N(16), N(96), N(1), N(2), N(3)] == [2, 14, 32, 1, 1, 1], [N(u) for u in (4, 16, 96, 1, 2, 3)])
ok("headroom: at least 2, else 10 % rounded up", [cores.headroom(u) for u in (1, 16, 20, 21, 96)] == [2, 2, 2, 3, 10])
ok("an explicit number wins and is clamped to the usable cores", N(96, explicit=48) == 48 and N(16, explicit=64) == 16 and N(16, explicit=1) == 1)
ok("ROBOAIDE_CORES overrides the default, clamped too; an explicit number wins over it",
   N(96, environ={cores.ENV: "8"}) == 8 and N(4, environ={cores.ENV: "8"}) == 4 and N(96, explicit=6, environ={cores.ENV: "8"}) == 6)
why = cores.choose(usable=96, environ={})[1]
ok("the reason names the rule", "min(32, 96 usable - 10 headroom)" in why, why)
ok("the reason says a clamp", "clamped" in cores.choose(explicit=64, usable=16, environ={})[1])

with tempfile.TemporaryDirectory() as d:
    q = os.path.join(d, "cpu.max")
    open(q, "w").write("800000 100000\n")                    # a quota of 8 CPUs
    ok("cgroup quota caps the affinity: 96 CPUs, quota 8 -> 8 usable -> default 6", usable_cores(96, q) == 8 and N(usable_cores(96, q)) == 6)
    open(q, "w").write("max 100000\n")
    ok("no quota: the affinity counts (a set of 16 CPUs -> 14)", usable_cores(set(range(16)), q) == 16 and N(usable_cores(set(range(16)), q)) == 14)
check.done()

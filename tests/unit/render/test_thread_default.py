"""Default thread budget of the scene build and render (roboaide/render/thread_limit.py budget), no Blender.

budget() = an explicit setting (machine.threads / a --threads argument) when given, else the allotted cores when the caller passes
them, else min(16, usable cores - 1), at least 1; usable cores = the process's CPU affinity capped by the cgroup CPU quota
(/sys/fs/cgroup/cpu.max), not the host's cpu_count.
Checks: 96 host CPUs with a 90-core quota -> 16; an 8-core affinity -> 7; 1 core -> 1; allotted 12 -> 12; explicit 32 -> 32 (also with
12 allotted); cpu.max "max" = no quota; a fractional quota rounds down (at least 1); this process's own budget is within its
affinity; a render worker given no threads caps at the default (thread_limit.early records source=default), one given threads at those.
Run: PYTHONPATH=. .venv/bin/python tests/unit/render/test_thread_default.py"""
import json
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
from roboaide.render import thread_limit
from tests.helpers import Check

C = Check("default thread budget: min(16, usable - 1); explicit, then allotted, win")
tmp = tempfile.mkdtemp(prefix="threads_default_")


def cpu_max(text):
    p = os.path.join(tmp, f"cpu.max.{abs(hash(text))}")
    with open(p, "w") as f:
        f.write(text + "\n")
    return p


no_quota = cpu_max("max 100000")
u96 = thread_limit.usable_cores(affinity=set(range(96)), quota_path=cpu_max("9000000 100000"))
C.ok("96 host CPUs with a 90-core quota: usable 90, budget 16", (u96, thread_limit.budget(usable=u96)) == (90, 16), (u96, thread_limit.budget(usable=u96)))
u8 = thread_limit.usable_cores(affinity=set(range(8)), quota_path=no_quota)
C.ok("an 8-core affinity (no quota): usable 8, budget 7", (u8, thread_limit.budget(usable=u8)) == (8, 7), (u8, thread_limit.budget(usable=u8)))
u1 = thread_limit.usable_cores(affinity={0}, quota_path=no_quota)
C.ok("1 core: budget 1", (u1, thread_limit.budget(usable=u1)) == (1, 1), (u1, thread_limit.budget(usable=u1)))
C.ok("12 allotted: budget 12 (whatever the machine)", thread_limit.budget(allotted=12, usable=90) == 12 and thread_limit.budget(allotted="12", usable=8) == 12)
C.ok("explicit 32: budget 32 (also over 12 allotted)", thread_limit.budget(explicit=32, usable=8) == 32 and thread_limit.budget(explicit=32, allotted=12) == 32)
C.ok("explicit 8 with 12 allotted: 8 (an explicit setting wins)", thread_limit.budget(explicit=8, allotted=12) == 8)
C.ok("a quota narrower than the affinity wins: 4 CPUs of quota on 64 -> usable 4, budget 3",
     thread_limit.usable_cores(affinity=64, quota_path=cpu_max("400000 100000")) == 4 and thread_limit.budget(usable=4) == 3)
C.ok("a fractional quota rounds down, at least 1 (150000/100000 -> 1, 50000/100000 -> 1)",
     thread_limit.cgroup_cpus(cpu_max("150000 100000")) == 1 and thread_limit.cgroup_cpus(cpu_max("50000 100000")) == 1)
C.ok("no / unreadable cpu.max: no quota", thread_limit.cgroup_cpus(no_quota) is None and thread_limit.cgroup_cpus(os.path.join(tmp, "missing")) is None)
own = thread_limit.budget()
aff = len(os.sched_getaffinity(0))
C.ok(f"this process: budget {own} = min(16, usable - 1) within its affinity ({aff} CPUs)",
     1 <= own <= max(1, min(16, aff - 1)) and own == max(1, min(16, thread_limit.usable_cores() - 1)), (own, aff, thread_limit.usable_cores()))

scene = os.path.join(tmp, "scene")
os.makedirs(scene)
json.dump(dict(look=dict(machine={})), open(os.path.join(scene, "static.json"), "w"))
rec = thread_limit.early(["blender_worker.py", scene])
C.ok("a worker given no threads takes the default budget (thread_limit.early: source default)",
     rec.get("threads") == own and rec.get("source") == "default", rec)
json.dump(dict(look=dict(machine=dict(threads=5))), open(os.path.join(scene, "static.json"), "w"))
C.ok("a worker given machine.threads 5 keeps 5 (source given)", thread_limit.threads_of(["w", scene]) == 5 and thread_limit.budget(explicit=5) == 5)
C.done()

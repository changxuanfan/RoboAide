"""Thread cap of the render side (design rule: a job's threads <= the cores the job was given, always).

Regression: a cold whole-home build given 12 cores peaked at 340 runnable threads: every shard build process (12 at once) and the
render process ran Blender's task scheduler (TBB) on one thread per CPU of the host (for example 91 on a 96-core host), whatever
the job was given.
Checks:
  1. roboaide/render/thread_limit.py in a bpy process: the active TBB limit drops to the cap, and a parallel depsgraph evaluation
     (subdivision surface) then runs at most cap + 2 runnable threads (the cap plus this test's main and sampling threads);
     without the cap the same evaluation runs more (on a machine with more than cap + 2 CPUs).
  2. shards.build gives every build process `threads` in its job: procs // processes, so the builders never exceed procs in total
     (1 each when every slot is used; more when fewer jobs than processes are missing).
Run: PYTHONPATH=. .venv/bin/python tests/unit/render/test_thread_limit.py"""
import json
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
from roboaide.render import shards
from roboaide.render.blender import BPY_PYTHON
from tests.helpers import Check

PROBE = r'''
import json, os, sys, threading, time
sys.path.insert(0, sys.argv[2])
import thread_limit
cap = int(sys.argv[1])
early = int(sys.argv[3])
if early and cap:                                  # as blender_worker: capped before bpy starts
    import tempfile
    d = tempfile.mkdtemp()
    json.dump(dict(look=dict(machine=dict(threads=cap))), open(os.path.join(d, "static.json"), "w"))
    rec = thread_limit.early(["worker", d])
import bpy
before = 91 if early and cap else thread_limit.active()
after = thread_limit.active() if early and cap else (thread_limit.cap(cap) if cap else before)
libs = sorted({ln.split()[-1] for ln in open("/proc/self/maps") if "/libtbb.so" in ln})
peak = [0]
stop = [False]
def mon():
    while not stop[0]:
        r = 0
        for t in os.listdir("/proc/self/task"):
            try:
                if open(f"/proc/self/task/{t}/stat").read().rsplit(")", 1)[1].split()[0] == "R":
                    r += 1
            except OSError:
                pass
        peak[0] = max(peak[0], r)
        time.sleep(0.01)
th = threading.Thread(target=mon)
th.start()
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.mesh.primitive_uv_sphere_add(segments=128, ring_count=64)
o = bpy.context.object
m = o.modifiers.new("s", "SUBSURF")
m.levels = m.render_levels = 3
for k in range(3):
    m.levels = 2 + k % 2
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    me = o.evaluated_get(dg).to_mesh()
    o.to_mesh_clear()
stop[0] = True
th.join()
print("PROBE", json.dumps(dict(before=before, after=after, peak=peak[0], libs=libs)))
'''

WORKER = r'''
import json, os, sys
job = json.load(open(sys.argv[3]))
with open(os.environ["CAP_TEST_LOG"], "a") as f:
    f.write(json.dumps(dict(key=job["key"], threads=job.get("threads"))) + "\n")
def put(p, text):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    open(p, "w").write(text)
if job.get("kind") == "lean":
    for p in job["lean"]:
        put(p, "lean")
else:
    put(job["out"], "blend")
    put(job["side"], json.dumps(dict(models={})))
'''


def probe(cap, early=0):
    here = os.path.join(ROOT, "roboaide", "render")
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(PROBE)
    try:
        out = subprocess.run([BPY_PYTHON, f.name, str(cap), here, str(early)], capture_output=True, text=True, timeout=600)
    finally:
        os.remove(f.name)
    line = next((ln for ln in out.stdout.splitlines() if ln.startswith("PROBE ")), None)
    if line is None:
        raise RuntimeError(out.stdout[-2000:] + out.stderr[-2000:])
    return json.loads(line[6:])


def builds(n_files, procs):
    with tempfile.TemporaryDirectory() as tmp:
        pack, cache = os.path.join(tmp, "pack"), os.path.join(tmp, "cache")
        assets, rows = [], []
        for i in range(n_files):
            f = os.path.join(pack, "objects", f"o{i:02d}", "look.blend")
            os.makedirs(os.path.dirname(f), exist_ok=True)
            open(f, "wb").write(b"x" * (100 + i))
            assets.append(dict(body=f"o{i:02d}", blend=f))
            rows.append(dict(sig=f"sig{i:02d}", key=[f, "coll"]))
        plan = shards.plan(assets, rows, pack, cache, {}, "code", n=8)
        worker = os.path.join(tmp, "worker.py")
        open(worker, "w").write(WORKER)
        log = os.path.join(tmp, "log.jsonl")
        os.environ["CAP_TEST_LOG"] = log
        rec = shards.build(plan, tmp, worker, rows, procs, os.path.join(tmp, "logs"))
        jobs = [json.loads(ln) for ln in open(log)]
        return len(plan), rec, jobs


def main():
    c = Check("thread_cap")
    capped, free, pre = probe(3), probe(0), probe(3, early=1)
    c.ok("thread_limit.early(argv) before import bpy: bpy runs on the capped libtbb (one copy loaded)",
         pre["after"] == 3 and len(pre["libs"]) == 1 and pre["peak"] <= 3 + 2, json.dumps(pre))
    c.ok("thread_limit.cap(3) sets the active TBB limit", capped["after"] == 3 and capped["before"] > 3, f"{capped['before']} -> {capped['after']}")
    c.ok("capped depsgraph evaluation runs <= cap + 2 threads", capped["peak"] <= 3 + 2, f"peak runnable {capped['peak']}")
    cpus = len(os.sched_getaffinity(0))
    if cpus > 8:
        c.ok("the same evaluation uncapped runs more threads", free["peak"] > capped["peak"], f"{free['peak']} vs {capped['peak']}")
    for n_files, procs in ((40, 4), (40, 8), (3, 8)):
        n_jobs, rec, jobs = builds(n_files, procs)
        slots = min(procs, n_jobs)
        want = max(1, procs // slots)
        c.ok(f"shards.build {n_jobs} jobs on {procs} processes: {want} thread(s) per build, {slots} x {want} <= {procs}",
             len(jobs) == n_jobs and all(j["threads"] == want for j in jobs) and rec["threads_per_build"] == want and want * slots <= procs,
             json.dumps(sorted({j["threads"] for j in jobs})))
    c.done()


if __name__ == "__main__":
    main()

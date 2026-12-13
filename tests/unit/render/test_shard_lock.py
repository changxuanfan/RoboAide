"""Cold-path shard build on an EMPTY shared cache with several render processes at once (roboaide/render/shards.py build).

Regression: on a first build from an empty cache the "copy dynamic models" jobs (shards.lean_jobs: lean copies of the dynamic
models' look files, made before the dynamic file) had no path field, so build() crashed (KeyError 'path'); every earlier run had a
warm cache, where no such job exists. Fix: those jobs carry a path and go through the same per-shard lock as the shards, so
concurrent processes on one cache never build the same thing twice and wait for each other's results.

No Blender here: a stand-in worker (written below) "builds" a job by writing its outputs the way blender_worker does (temporary
name, then os.replace) and logs every build to one append-only file. PROCS processes call shards.build at the same moment on the
same empty cache with the same jobs.
Run: PYTHONPATH=. .venv/bin/python tests/unit/render/test_shard_lock.py"""
import json
import multiprocessing as mp
import os
import sys
import tempfile
import time
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
from roboaide.render import shards
from tests.helpers import Check

PROCS = 6               # render processes at once
N_FILES = 40            # look files of the fake scene (one model each)
N_DYN = 14              # of which dynamic (states / look targets): 14 files -> 2 "copy dynamic models" jobs

WORKER = r'''
import json, os, sys, time
job = json.load(open(sys.argv[3]))
log = os.environ["SHARD_TEST_LOG"]
def put(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + f".tmp{os.getpid()}"
    with open(tmp, "w") as f:
        f.write(text)
    os.replace(tmp, path)
def note(kind, key, extra=""):
    with open(log, "a") as f:
        f.write(f"{kind} {key} {os.getpid()} {time.time():.4f} {extra}\n")
if job.get("kind") == "lean":
    note("lean_start", job["key"])
    time.sleep(0.4)
    for p in job["lean"]:
        put(p, "lean")
    note("lean", job["key"])
    sys.exit(0)
missing = [p for p in json.loads(os.environ["SHARD_TEST_NEED"]) if not os.path.exists(p)] if job.get("raw") else []
note("shard_start", job["key"], "missing_lean=%d" % len(missing))
time.sleep(0.3)
put(job["out"], "blend")
put(job["side"], json.dumps(dict(models={})))
note("shard", job["key"])
'''


def scene(tmp):
    """Fake look files, plan rows, the static shards, the "copy dynamic models" jobs and the dynamic file, as cold_prepare makes them."""
    pack, cache = os.path.join(tmp, "pack"), os.path.join(tmp, "cache")
    assets, rows = [], []
    for i in range(N_FILES):
        f = os.path.join(pack, "objects", f"o{i:02d}", "look.blend")
        os.makedirs(os.path.dirname(f), exist_ok=True)
        with open(f, "wb") as fh:
            fh.write(b"x" * (1000 + 37 * i))
        assets.append(dict(body=f"o{i:02d}", blend=f))
        rows.append(dict(sig=f"sig{i:02d}", key=[f, "coll"]))
    dyn = list(range(N_DYN))
    static = [i for i in range(N_FILES) if i not in dyn]
    plan = shards.plan([assets[i] for i in static], [rows[i] for i in static], pack, cache, {}, "code", n=8)
    lean_path = {assets[i]["blend"]: os.path.join(cache, "lean", f"{i:02d}", f"lean{i:02d}.blend") for i in dyn}
    ljobs = shards.lean_jobs(lean_path)
    dshard = shards.dyn_shard(dyn, rows, cache, "code", {}, after=[j["key"] for j in ljobs])
    return cache, rows, plan + ljobs + [dshard], ljobs, dshard, lean_path


def one(args):
    jobs, rows, worker, log_dir, log, need, start_at = args
    os.environ["SHARD_TEST_LOG"] = log
    os.environ["SHARD_TEST_NEED"] = json.dumps(need)  # the stand-in worker checks the dynamic file's lean copies exist when it starts
    while time.time() < start_at:                     # every process starts its build at the same moment
        time.sleep(0.001)
    try:
        rec = shards.build(jobs, os.path.dirname(worker), worker, rows, 4, log_dir)
        return dict(ok=True, rec=rec)
    except Exception as e:
        return dict(ok=False, error=f"{type(e).__name__}: {e}", tb=traceback.format_exc()[-600:])


def main():
    C = Check(f"shard build: {PROCS} processes at once on an empty cache")
    with tempfile.TemporaryDirectory() as tmp:
        cache, rows, jobs, ljobs, dshard, lean_path = scene(tmp)
        worker = os.path.join(tmp, "worker.py")
        with open(worker, "w") as f:
            f.write(WORKER)
        log = os.path.join(tmp, "builds.log")
        open(log, "w").close()
        static = [j for j in jobs if j.get("kind") != "lean" and not j.get("raw")]
        start_at = time.time() + 1.0
        with mp.get_context("fork").Pool(PROCS) as pool:
            res = pool.map(one, [(jobs, rows, worker, os.path.join(cache, "shards", "logs"), log, list(lean_path.values()), start_at)] * PROCS)
        errs = [r["error"] for r in res if not r["ok"]]
        C.ok(f"all {PROCS} processes finish without an error", not errs, errs[:1])

        shard_files = [p for s in static + [dshard] for p in (s["path"], s["side"])]
        C.ok(f"every output exists: {len(static)} shards + the dynamic file (blend + record) and {len(lean_path)} lean copies",
             all(os.path.exists(p) for p in shard_files + list(lean_path.values())),
             [os.path.basename(p) for p in shard_files + list(lean_path.values()) if not os.path.exists(p)][:4])

        lines = [ln.split() for ln in open(log) if ln.strip()]
        built = {}
        for ln in lines:
            if ln[0] in ("shard", "lean"):
                built[ln[1]] = built.get(ln[1], 0) + 1
        twice = {k: n for k, n in built.items() if n != 1}
        missing = [s["key"] for s in static + [dshard] if s["key"] not in built]
        C.ok(f"each of the {len(static) + 1} shards built exactly once", not missing and not any(s["key"] in twice for s in static + [dshard]),
             dict(missing=len(missing), twice=twice))
        C.ok(f"each of the {len(ljobs)} \"copy dynamic models\" jobs ran exactly once",
             all(built.get(j["key"]) == 1 for j in ljobs), {j["key"][:8]: built.get(j["key"], 0) for j in ljobs})

        starts = [ln for ln in lines if ln[0] == "shard_start" and ln[1] == dshard["key"]]
        lean_done = [float(ln[3]) for ln in lines if ln[0] == "lean"]
        C.ok("the dynamic file is built only after its lean copies exist",
             bool(starts) and all(ln[4] == "missing_lean=0" for ln in starts) and bool(lean_done)
             and min(float(ln[3]) for ln in starts) >= max(lean_done), [" ".join(ln) for ln in starts][:2])

        left = []
        for d, _, fs in os.walk(cache):
            left += [os.path.join(d, f) for f in fs if ".tmp" in f or f.endswith(".lock")]
        C.ok("no temporary files or locks left in the cache", not left, [os.path.relpath(p, cache) for p in left][:4])
    C.done()


if __name__ == "__main__":
    main()

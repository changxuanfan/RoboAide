"""The cached home load equals the cold build (the correctness gate for benchmark/home/cache.py).

    .venv/bin/python tests/scenes/home/test_load_cache.py [--people default] [--steps 500] [--keep]

In separate processes (an episode loads in a fresh process, so module state must come back too):
  1. cold+write: benchmark.home.cache.build() with no entry builds cold, stores, and loads its entry back before storing it (its own
     check); this process records every model and data array (per-array sha256), the Python state (pickled bound to the model and
     data), the module-level state of every roboaide / benchmark module, then rolls out `steps` physics steps (the people's stepper
     and the Worlds' step after each one, sleep on at speed.SLEEP_TOL as the gate runs) and records qpos / qvel / act / time per step;
  2. cold, active region: benchmark.home.build.build() (no cache at all), S01 the active room (build.asleep_except), the same rollout;
  3. load: a fresh process loads the entry (must be a hit) and repeats 1's records and rollout;
  4. load, active region: as 2 on the loaded entry.
Every record of 3 must equal 1 and 4 must equal 2, bit for bit. Then:
  5. stale: one input of the entry (a pack object's object.json, copied to a temporary pack-local file and touched via the stat key
     only) or a code file changing makes the next call a miss: checked without building, by check_inputs() and static_key() on a
     copy of the manifest whose recorded digest of one input is altered, and with a module switch flipped."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
from tests.helpers import ROOT, Check

PY = os.path.join(ROOT, ".venv", "bin", "python")
# not stored by the cache (benchmark/home/cache.GLOBAL_EXCLUDE): the anny body model cache, rebuilt on first use from the anny cache files
EXCLUDED = ("roboaide.resident.body_model:_model", "roboaide.resident.body_model:_S01_V")


def _modstate(m=None, d=None):
    """{module.global: sha256} of the module-level state of every loaded roboaide / benchmark module (callables, classes and modules
    left out: they come from the code), bound to the model and data (a cache keyed by id(model) digests the same in both processes)."""
    import types

    from roboaide.physics import model_cache
    out = {}
    for name, mod in sorted(sys.modules.items()):
        if mod is None or name.split(".")[0] not in ("roboaide", "benchmark") or name in ("benchmark.home.cache", "roboaide.physics.model_cache"):
            continue
        for k, v in sorted(vars(mod).items()):
            if k.startswith("__") or isinstance(v, (types.ModuleType, types.FunctionType, type, types.BuiltinFunctionType)):
                continue
            if f"{name}:{k}" in EXCLUDED:
                continue
            try:
                out[f"{name}.{k}"] = model_cache.graph_digest(v, m, d)[:16]
            except Exception as e:
                out[f"{name}.{k}"] = f"no digest: {type(e).__name__}"
    return out


def role(a):
    import mujoco
    import numpy as np

    from benchmark.home import behaviors, build, cache
    from benchmark.home import people as PP
    from roboaide.physics import model_cache, speed
    ppl = None if a.people == "none" else a.people
    t = time.time()
    if a.role in ("write", "load", "load_active"):
        H = cache.build(people=ppl)
    else:
        H = build.build(people=ppl)
        H["cache"] = dict(hit=False, stored=False, reason="plain cold build")
    build_s = time.time() - t
    m, d = H["model"], H["data"]
    rec = dict(role=a.role, build_s=round(build_s, 2), cache={k: v for k, v in H["cache"].items() if k != "write"},
               write=H["cache"].get("write"))
    rec["model"] = {n: hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()[:16] for n, x in model_cache._arrays(m, model_cache.MODEL_STRUCTS)}
    rec["data"] = {n: hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()[:16] for n, x in model_cache._arrays(d)}
    rec["data_scalars"] = {k: getattr(d, k) for k in ("time", "ncon", "ne", "nf", "nl", "nefc", "nisland", "ntree_awake", "nbody_awake")}
    rest = {k: v for k, v in H.items() if k not in ("model", "data", "cache")}
    rec["python_state"] = model_cache.graph_digest(rest, m, d)
    rec["python_parts"] = {k: model_cache.graph_digest(v, m, d)[:16] for k, v in rest.items()}
    rec["modstate"] = _modstate(m, d)
    if a.role.endswith("active"):
        rec["asleep"] = build.asleep_except(m, d, ("s01",))
    else:
        speed.setup(m, d)
        speed.enable_sleep(m, speed.SLEEP_TOL)
    step = PP.stepper(m, d, H["people"]) if H.get("people") else (lambda: mujoco.mj_step(m, d))
    worlds = H.get("worlds") or {}
    traj = hashlib.sha256()
    per = []
    t = time.time()
    for i in range(a.steps):
        step()
        if worlds:
            behaviors.step(worlds)
        h = hashlib.sha256()
        for x in (d.qpos, d.qvel, d.act, np.array([d.time])):
            h.update(np.ascontiguousarray(x).tobytes())
        per.append(h.hexdigest()[:16])
        traj.update(h.digest())
    rec["rollout_s"] = round(time.time() - t, 2)
    rec["traj"] = traj.hexdigest()
    rec["per_step"] = per
    rec["awake_end"] = int(d.ntree_awake)
    rec["worlds_end"] = model_cache.graph_digest(dict(worlds=worlds, people=H.get("people")), m, d)
    rec["end_parts"] = {**{f"world:{k}": model_cache.graph_digest(v, m, d)[:16] for k, v in worlds.items()},
                        **{f"person:{k}": model_cache.graph_digest(v, m, d)[:16] for k, v in (H.get("people") or {}).items()}}
    rec["modstate_end"] = _modstate(m, d)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(rec, f, default=str)


def compare(C, A, B, label, python=True):
    for k in ("model", "data"):
        diff = sorted(n for n in set(A[k]) | set(B[k]) if A[k].get(n) != B[k].get(n))
        C.ok(f"{label}: every {k} array equal ({len(A[k])} arrays)", not diff, diff[:12])
    sc = {k: (A["data_scalars"][k], B["data_scalars"][k]) for k in A["data_scalars"] if A["data_scalars"][k] != B["data_scalars"][k]}
    C.ok(f"{label}: data counters equal", not sc, sc)
    if python:
        parts = sorted(k for k in A["python_parts"] if A["python_parts"][k] != B["python_parts"].get(k))
        C.ok(f"{label}: Python state equal (model_cache.graph_digest, bound to model and data)", A["python_state"] == B["python_state"], parts)
        ms = sorted(k for k in set(A["modstate"]) & set(B["modstate"]) if A["modstate"][k] != B["modstate"][k])
        C.ok(f"{label}: module-level state equal ({len(set(A['modstate']) & set(B['modstate']))} globals)", not ms, ms[:12])
        only = sorted(set(A["modstate"]) ^ set(B["modstate"]))
        C.ok(f"{label}: same modules and globals loaded", not only, only[:12])
    first = next((i for i, (x, y) in enumerate(zip(A["per_step"], B["per_step"])) if x != y), None)
    C.ok(f"{label}: rollout of {len(A['per_step'])} steps identical (qpos, qvel, act, time each step)", A["traj"] == B["traj"] and first is None,
         f"first differing step {first}")
    ep = sorted(k for k in A["end_parts"] if A["end_parts"][k] != B["end_parts"].get(k))
    C.ok(f"{label}: Worlds and people equal after the rollout", A["worlds_end"] == B["worlds_end"], ep)
    me = sorted(k for k in set(A["modstate_end"]) & set(B["modstate_end"]) if A["modstate_end"][k] != B["modstate_end"][k])
    C.ok(f"{label}: module-level state equal after the rollout", not me, me[:12])


def stale_checks(C, people):
    """Without building: a changed input, a changed code file and a flipped switch each make the stored entry unusable."""
    import shutil

    from benchmark.home import cache
    from roboaide.physics import model_cache
    args = cache._arguments(dict(people=None if people == "none" else people))
    sc = cache._load_statcache()
    key, _ = cache.static_key(args, sc)
    man = json.load(open(os.path.join(cache._entry(key), "manifest.json"), encoding="utf-8"))
    C.ok("stale: the entry's inputs check clean as stored", cache.check_inputs(man, sc) is None)
    pick = next(p for p in sorted(man["inputs"]) if p.endswith("object.json"))
    tmp = tempfile.mkdtemp(prefix="mjload_stale_")
    try:
        # an input edited: the same path with other content (a copy of the entry's manifest pointing at an edited copy of the file)
        cp = os.path.join(tmp, "object.json")
        shutil.copy2(pick, cp)
        man2 = json.loads(json.dumps(man))
        man2["inputs"][cp] = man["inputs"][pick]
        with open(cp, "a", encoding="utf-8") as f:
            f.write(" ")
        why = cache.check_inputs(man2, sc)
        C.ok("stale: one edited input misses", why is not None and cp in why, why)
        os.utime(cp, ns=(os.stat(pick).st_atime_ns, os.stat(pick).st_mtime_ns))       # same mtime, other content: ctime still differs
        why = cache.check_inputs(man2, dict(sc))
        C.ok("stale: an edit that keeps the mtime misses too", why is not None, why)
        # a file added beside an input: the folder listing changes
        man3 = json.loads(json.dumps(man))
        man3["dirs"][tmp] = [model_cache._stat_key(os.stat(tmp)), model_cache.listing_digest(tmp)]
        open(os.path.join(tmp, "new.json"), "w").close()
        why = cache.check_inputs(man3, sc)
        C.ok("stale: a file added beside an input misses", why is not None and "listing" in why, why)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    # a code file changed: the static key changes (a copy of the code list with one digest changed)
    real = cache.code_files
    extra = tempfile.NamedTemporaryFile("w", suffix=".py", dir=os.path.join(ROOT, "benchmark", "home"), delete=False)
    try:
        extra.write("X = 1\n"); extra.close()
        key2, _ = cache.static_key(args, sc)
        C.ok("stale: a new code file changes the key", key2 != key)
        with open(extra.name, "a") as f:
            f.write("X = 2\n")
        key3, _ = cache.static_key(args, sc)
        C.ok("stale: an edited code file changes the key", key3 not in (key, key2))
    finally:
        os.unlink(extra.name)
        cache.code_files = real
    C.ok("stale: the key is back once the code is back", cache.static_key(args, sc)[0] == key)
    # a process-wide switch flipped
    from roboaide.physics import drag
    old = drag.ENABLED
    drag.ENABLED = not old
    try:
        why = cache.check_inputs(man, sc)
        C.ok("stale: a flipped switch (drag.ENABLED) misses", why is not None and "drag.ENABLED" in why, why)
    finally:
        drag.ENABLED = old
    args2 = dict(args, time="night")
    C.ok("stale: other arguments give another key", cache.static_key(args2, sc)[0] != key)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--people", default="default")
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--role")
    ap.add_argument("--out")
    ap.add_argument("--dir", help="keep the role records here (default: a temporary folder)")
    ap.add_argument("--fresh", action="store_true", help="remove this build's entry first, so role 1 builds and writes")
    ap.add_argument("--stale-only", action="store_true", help="only the stale checks, on the stored entry")
    a = ap.parse_args()
    if a.role:
        return role(a)
    if a.stale_only:
        C = Check("cached home load: stale checks only")
        stale_checks(C, a.people)
        C.done()
    C = Check("cached home load = cold build")
    out = a.dir or tempfile.mkdtemp(prefix="mjload_ident_")
    os.makedirs(out, exist_ok=True)
    if a.fresh:
        import shutil

        from benchmark.home import cache
        args = cache._arguments(dict(people=None if a.people == "none" else a.people))
        key, _ = cache.static_key(args, cache._load_statcache())
        shutil.rmtree(cache._entry(key), ignore_errors=True)

    def run(r, wait=True):
        p = subprocess.Popen([PY, os.path.abspath(__file__), "--role", r, "--people", a.people, "--steps", str(a.steps),
                              "--out", os.path.join(out, f"{r}.json")], cwd=ROOT, env=dict(os.environ, PYTHONHASHSEED="0"))
        return p.wait() if wait else p
    p2 = run("cold_active", wait=False)                                     # independent of the cache: in parallel
    rc1 = run("write")
    w = json.load(open(os.path.join(out, "write.json"))) if os.path.exists(os.path.join(out, "write.json")) else {}
    if rc1 == 0 and (w.get("cache", {}).get("stored") or w.get("cache", {}).get("hit")):
        rc3 = run("load")
        rc4 = run("load_active")
    else:
        print("role 1 stored nothing:", json.dumps(w.get("write") or w.get("cache"))[:600])
        rc3 = rc4 = -1
    rc2 = p2.wait()
    C.ok("every role ran", (rc1, rc2, rc3, rc4) == (0, 0, 0, 0), (rc1, rc2, rc3, rc4))
    R = {r: json.load(open(os.path.join(out, f"{r}.json"))) for r in ("write", "cold_active", "load", "load_active")
         if os.path.exists(os.path.join(out, f"{r}.json"))}
    if "write" in R:
        w = R["write"]["cache"]
        C.ok("role 1 stored an entry (or found one)", R["write"]["cache"].get("stored") or R["write"]["cache"].get("hit"), R["write"]["cache"])
    for r in ("load", "load_active"):
        if r in R:
            C.ok(f"{r}: a cache hit", R[r]["cache"].get("hit"), R[r]["cache"])
            print(f"   {r}: load {R[r]['build_s']} s {R[r]['cache']}")
    if "write" in R and "load" in R:
        compare(C, R["write"], R["load"], "sleep on")
    if "write" in R and "load_active" in R:            # the same cold build before stepping (cold_active is another build: its
        A, B = R["write"], R["load_active"]               # meta holds other wall times)
        parts = sorted(k for k in A["python_parts"] if A["python_parts"][k] != B["python_parts"].get(k))
        C.ok("active region S01: loaded Python state equal to the cold build's", A["python_state"] == B["python_state"], parts)
    if "cold_active" in R and "load_active" in R:
        compare(C, R["cold_active"], R["load_active"], "active region S01", python=False)
    stale_checks(C, a.people)
    print(json.dumps({r: dict(build_s=x["build_s"], rollout_s=x["rollout_s"], awake_end=x["awake_end"]) for r, x in R.items()}))
    C.done()


if __name__ == "__main__":
    main()

"""The stress tests' whole-home build from the home cache is the uncached build (fast gate; tests/stress/common.py
home_build). Two fresh processes build Room("home"), one cold (--cold: common.HOME_CACHE off), one from the cache (a warm-up process
first makes sure the entry and its stress instance list exist), and must agree on:
1. the model digest and the data digest at the Room's start (model_cache.model_digest / data_digest), qpos0;
2. the supports, the objects (B.used on a hit comes from the instance list beside the entry);
3. the findings (and cases made / skipped) of two batches of a case plan: the batch with the most S05 supports ("s05/...") and the one
   with the fewest, each run first in its Room;
and the cached build says how it was built (H["stress_build"]: source "cache hit").

    python3 tests/stress/test_home_cache.py --plan PLAN.json [--max-batch 12]
    (one cold and two cached home builds: ~10 min and ~15 GB per process; give the job 3 cores and ~50 GB)
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)


def child(plan, max_batch, out, cold):
    import numpy as np

    from tests.stress import common
    common.HOME_CACHE = not cold
    from roboaide.physics import model_cache
    from tests.stress import room
    room.ROOM, room.STATE = "home", None
    rm = room.Room(None)
    cases = json.load(open(plan))["cases"]["home"]
    sample = dict(cases=dict(home=cases), max_batch=max_batch)
    bs = room.room_cases(rm, "home", sample)
    share = [sum(cases[c]["support"].startswith("s05/") for c in ids) / max(1, len(ids)) for _, _, ids in bs]
    s05 = max(range(len(bs)), key=lambda b: (share[b], -b))            # the batch with the most S05 supports
    other = min(range(len(bs)), key=lambda b: (share[b], b))           # the batch with the fewest
    strip = lambda fs: sorted(json.dumps({k: v for k, v in f.items() if k not in ("trace", "seconds", "t")}, sort_keys=True, default=str)
                              for f in fs)
    res = dict(build=getattr(rm.B, "build_info", None), model=model_cache.model_digest(rm.m), qpos0=float(np.abs(rm.qpos0).sum()),
               data=model_cache.data_digest(rm.d), supports=[list(s) for s in rm.supports], objects=[o[0] for o in rm.objects], batches={})
    for name, b in (("s05", s05), ("home", other)):
        k, f = room.run_batch(rm, b)
        res["batches"][name] = dict(batch=b, cases=k, findings=strip(f))
    json.dump(res, open(out, "w"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--max-batch", type=int, default=12)
    ap.add_argument("--child", help=argparse.SUPPRESS)
    ap.add_argument("--cold", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--out", default=os.path.join(tempfile.gettempdir(), "test_home_cache"))
    a = ap.parse_args()
    if a.child:
        return child(a.plan, a.max_batch, a.child, a.cold)
    os.makedirs(a.out, exist_ok=True)
    env = dict(os.environ, PYTHONPATH=ROOT, OMP_NUM_THREADS="1")
    run = lambda tag, cold: subprocess.Popen([sys.executable, __file__, "--plan", a.plan, "--max-batch", str(a.max_batch),
                                               "--child", os.path.join(a.out, tag + ".json")] + (["--cold"] if cold else []),
                                              env=env, stdout=open(os.path.join(a.out, tag + ".log"), "w"),
                                              stderr=subprocess.STDOUT)
    pc, pw = run("cold", True), run("warm", False)              # the reference and the warm-up (writes the entry if it is missing)
    rc = [pc.wait(), pw.wait()]
    rc.append(run("cached", False).wait())                     # a fresh process after the warm-up: a hit
    fails = 0

    def ok(name, cond, detail=""):
        nonlocal fails
        fails += 0 if cond else 1
        print(f"{'PASS' if cond else 'FAIL'}  {name}" + (f"  [{str(detail)[:300]}]" if detail != "" else ""), flush=True)

    ok("the three builds finish", rc == [0, 0, 0], rc)
    if rc != [0, 0, 0]:
        return 1
    C, W = json.load(open(os.path.join(a.out, "cold.json"))), json.load(open(os.path.join(a.out, "cached.json")))
    ok("cold reference built cold", (C["build"] or {}).get("source") == "cold", C["build"])
    ok("the second cached process is a cache hit", (W["build"] or {}).get("source") == "cache hit", W["build"])
    ok("same model digest", C["model"] == W["model"], (C["model"][:12], W["model"][:12]))
    ok("same data digest at the Room's start, same qpos0", C["data"] == W["data"] and C["qpos0"] == W["qpos0"])
    ok("same supports and objects (B.used from the instance list)", C["supports"] == W["supports"] and C["objects"] == W["objects"],
       dict(supports=(len(C["supports"]), len(W["supports"])), objects=(len(C["objects"]), len(W["objects"]))))
    for k in ("s05", "home"):
        ok(f"same cases and findings: {k} batch {C['batches'][k]['batch']}", C["batches"][k] == W["batches"][k],
           dict(cold=(C["batches"][k]["cases"], len(C["batches"][k]["findings"])), cached=(W["batches"][k]["cases"], len(W["batches"][k]["findings"]))))
    print(f"builds: cold {C['build']}  cached {W['build']}")
    print("== all passed" if not fails else f"== {fails} failed")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())

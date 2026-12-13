"""Cached home builds with a robot: benchmark/home/cache.py keys a robot attached as plain data
(build(robot=dict(name, pose, prefix))), so a robot episode's home build is a cache hit when nothing that affects it changed.

    PYTHONPATH=. .venv/bin/python tests/scenes/home/test_robot_cache.py              # 1 + 2: key and source checks, no home build (~1 min)
    PYTHONPATH=. .venv/bin/python tests/scenes/home/test_robot_cache.py --heavy      # + 3: identity and concurrency (S01 with a robot, ~8 min)

1. key (no build): the robot argument has one normal form (a list pose, integer coordinates, the default prefix give the key of
   the explicit form); another name, pose or prefix gives another key; a robot gives another key than none; a file of the robot's
   source folder (interface.SOURCES, pointed at a temporary copy) edited, added or removed changes the key and the key is back when
   it is restored; per-job environment variables leave the key unchanged; a
   changed code file under roboaide/robots changes it; unknown robot keys and a bad pose are refused.
2. sources (no home build): for each of the four robots, every asset file its built spec names (meshes, textures, hfields, skins)
   lies under its SOURCES folders or its package folder, and every file Python opens while building it is in the repository's code
   tree, its SOURCES folders or the interpreter: nothing a robot build reads is outside the key.
3. identity and concurrency (--heavy; S01 alone, rooms=(), the robot at interface.ENTRANCE, an empty temporary cache folder):
   a. "old": benchmark.home.build.build(extra_spec=lambda spec: interface.attach(...)), how robot episodes built the home before;
   b. "cold": benchmark.home.build.build(robot=...), no cache;
   c. N processes started together call cache.build(robot=...): exactly one builds cold and stores (sync write, under the key's
      lock), the others wait for the lock and load the entry; no temporary or half-written entry folder is left;
   d. a fresh process loads the entry (a hit).
   Every model array (and the .mjb bytes), every data array and counter, and a rollout of `steps` steps with the robot's actuators
   driven by a fixed control sequence (and the Worlds stepped) are equal bit for bit in a, b, c and d. Python state (graph digest of
   every part of the result) and module-level state: every cached process equals the process that wrote the entry exactly; against
   the independent cold build b every part is equal (the Worlds and people after the rollout too) except the wall-time fields of meta (cache.stable_meta: meta["timing"],
   meta["rooms"][room]["build_s"]), and a differs from b only there and in meta["robot"]. --rooms all --people default runs the
   same on the whole home with the cast. Then, without building:
   the entry's manifest checks clean, and a flipped robot-package switch (an UPPERCASE plain global of a loaded roboaide.robots
   module) makes it stale."""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
from tests.helpers import Check

PY = os.path.join(ROOT, ".venv", "bin", "python")
ROBOT = "stretch3"


def _modstate(m=None, d=None):
    """{module.global: digest} of every loaded roboaide / benchmark module's state (not callables, classes, modules; not the
    cache's own modules nor the globals the cache does not store on purpose, benchmark/home/cache.GLOBAL_EXCLUDE)."""
    import types

    from benchmark.home import cache
    from roboaide.physics import model_cache
    out = {}
    for name, mod in sorted(sys.modules.items()):
        if mod is None or name.split(".")[0] not in ("roboaide", "benchmark") or name in cache.GLOBAL_EXCLUDE:
            continue
        for k, v in sorted(vars(mod).items()):
            if k.startswith("__") or isinstance(v, (types.ModuleType, types.FunctionType, type, types.BuiltinFunctionType)):
                continue
            if f"{name}:{k}" in cache.GLOBAL_EXCLUDE:
                continue
            try:
                out[f"{name}.{k}"] = model_cache.graph_digest(v, m, d)[:16]
            except Exception as e:
                out[f"{name}.{k}"] = f"no digest: {type(e).__name__}"
    return out


def _kw(a):
    """Build arguments besides the robot: S01 alone by default (rooms=()), or the whole home (--rooms all), with --people."""
    kw = {} if a.rooms == "all" else dict(rooms=tuple(r for r in a.rooms.split("+") if r))
    if a.people not in (None, "", "none"):
        kw["people"] = a.people
    return kw


def _robot(name):
    import math

    from roboaide.robots import interface
    x, y, yaw = interface.ENTRANCE
    return dict(name=name, prefix=interface.PREFIX, pose=(x, y, math.radians(yaw)))


def role(a):
    """One build in this process (a.role: old | cold | cached), recorded to a.out."""
    import mujoco
    import numpy as np

    from benchmark.home import behaviors, build, cache
    from roboaide.physics import model_cache
    from roboaide.robots import interface
    cache.CACHE_DIR = a.cache_dir
    rb = _robot(a.robot)
    if a.start:                                       # start together with the other processes of the group
        while time.time() < a.start:
            time.sleep(0.01)
    t0 = time.time()
    kw = _kw(a)
    if a.role == "old":
        H = build.build(extra_spec=lambda spec: interface.attach(spec, rb["name"], prefix=rb["prefix"], pose=rb["pose"]), **kw)
    elif a.role == "cold":
        H = build.build(robot=rb, **kw)
    else:
        H = cache.build(robot=rb, **kw)
    t1 = time.time()
    m, d = H["model"], H["data"]
    rec = dict(role=a.role, t0=t0, t1=t1, build_s=round(t1 - t0, 2), cache={k: v for k, v in (H.get("cache") or {}).items() if k != "write"},
               write=(H.get("cache") or {}).get("write"))
    rec["model"] = {n: hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()[:16] for n, x in model_cache._arrays(m, model_cache.MODEL_STRUCTS)}
    buf = np.empty(mujoco.mj_sizeModel(m), np.uint8)
    mujoco.mj_saveModel(m, None, buf)
    rec["mjb"] = hashlib.sha256(buf.tobytes()).hexdigest()
    rec["data"] = {n: hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()[:16] for n, x in model_cache._arrays(d)}
    rec["data_scalars"] = {k: getattr(d, k) for k in ("time", "ncon", "ne", "nf", "nl", "nefc", "nisland", "ntree_awake", "nbody_awake")}
    rest = {k: v for k, v in H.items() if k not in ("model", "data", "cache")}
    rec["python_parts"] = {k: model_cache.graph_digest(v, m, d)[:16] for k, v in rest.items()}
    rec["stable_meta"] = model_cache.graph_digest({k: v for k, v in cache.stable_meta(H["meta"]).items() if k != "robot"}, m, d)[:16]
    rec["people"] = sorted(H.get("people") or {})
    rec["meta_robot"] = (H.get("meta") or {}).get("robot")
    rec["modstate"] = _modstate(m, d)
    acts = [i for i in range(m.nu) if (m.actuator(i).name or "").startswith(rb["prefix"])]
    rec["robot_actuators"] = len(acts)
    worlds = H.get("worlds") or {}
    if H.get("people"):
        from benchmark.home import people
        step = people.stepper(m, d, H["people"])
    else:
        step = lambda: mujoco.mj_step(m, d)
    traj, per = hashlib.sha256(), []
    for i in range(a.steps):
        for j, u in enumerate(acts):                  # a fixed, smooth command inside each actuator's range
            lo, hi = m.actuator_ctrlrange[u] if m.actuator_ctrllimited[u] else (-1.0, 1.0)
            d.ctrl[u] = lo + (hi - lo) * (0.5 + 0.25 * np.sin(0.02 * i + 0.7 * j))
        step()
        if worlds:
            behaviors.step(worlds)
        h = hashlib.sha256()
        for x in (d.qpos, d.qvel, d.act, np.array([d.time])):
            h.update(np.ascontiguousarray(x).tobytes())
        per.append(h.hexdigest()[:16])
        traj.update(h.digest())
    rec["traj"], rec["per_step"] = traj.hexdigest(), per
    rec["end_parts"] = {**{f"world:{k}": model_cache.graph_digest(v, m, d)[:16] for k, v in worlds.items()},
                        **{f"person:{k}": model_cache.graph_digest(v, m, d)[:16] for k, v in (H.get("people") or {}).items()}}
    rec["modstate_end"] = _modstate(m, d)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(rec, f, default=str)


# ------------------------------------------------------------------------------------------------------------------------ 1. key
def key_checks(C):
    from benchmark.home import build, cache
    from roboaide.robots import interface
    sc = cache._load_statcache()

    def key(robot, **kw):
        args = cache._arguments(dict(kw, robot=None if robot is None else build.robot_args(robot)))
        return cache.static_key(args, sc)[0]
    base = dict(name="stretch3", pose=(0.8, 1.8, -1.5707963267948966), prefix="robot/")
    k0 = key(base)
    C.ok("key: the same robot twice gives the same key", key(dict(base)) == k0)
    C.ok("key: a list pose / integer coordinates / the default prefix give the explicit form's key",
         key(dict(name="stretch3", pose=[0.8, 1.8, -1.5707963267948966])) == k0
         and key(dict(name="g1", pose=(1, 2, 0))) == key(dict(name="g1", pose=(1.0, 2.0, 0.0), prefix="robot/")))
    C.ok("key: a name alone means pose (0, 0, 0)", key("g1") == key(dict(name="g1", pose=(0.0, 0.0, 0.0))))
    C.ok("key: no robot gives another key", key(None) != k0)
    C.ok("key: another robot gives another key", key(dict(base, name="tiago_dual")) != k0)
    C.ok("key: another pose gives another key", key(dict(base, pose=(0.8, 1.8, 0.0))) != k0 and key(dict(base, pose=(0.81, 1.8, -1.5707963267948966))) != k0)
    C.ok("key: another prefix gives another key", key(dict(base, prefix="r2/")) != k0)
    C.ok("key: other build arguments with the robot give another key", key(base, time="night") != k0 and key(base, people="default") != k0)
    C.raises("robot: an unknown key is refused", lambda: build.robot_args(dict(name="g1", colour="red")), ValueError, ("unknown keys",))
    C.raises("robot: a pose that is not (x, y, yaw) is refused", lambda: build.robot_args(dict(name="g1", pose=(1, 2))), ValueError)
    C.raises("robot: an unknown robot's sources are refused", lambda: interface.source_files("r2d2"), ValueError)
    # the robot's source folder: a temporary copy stands in for it
    kg1 = key(dict(base, name="g1"))
    tmp = tempfile.mkdtemp(prefix="homecache_src_")
    old = interface.SOURCES["stretch3"]
    try:
        src = os.path.join(tmp, "stretch")
        from roboaide import paths
        shutil.copytree(os.path.join(paths.THIRD_PARTY, old[0]), src)
        interface.SOURCES["stretch3"] = (src,)
        k1 = key(base)
        C.ok("sources: the key names the source files' content (a copy in another place gives another key: paths are part of it)",
             k1 != k0)
        C.ok("sources: unchanged sources keep the key", key(base) == k1)
        xml = os.path.join(src, "stretch.xml")
        with open(xml, "a", encoding="utf-8") as f:
            f.write("\n")
        k2 = key(base)
        C.ok("sources: an edited robot XML changes the key", k2 != k1)
        mesh = sorted(p for p in os.listdir(os.path.join(src, "assets")) if p.endswith((".stl", ".obj", ".STL")))[0]
        with open(os.path.join(src, "assets", mesh), "ab") as f:
            f.write(b"\0")
        k3 = key(base)
        C.ok("sources: an edited mesh (read by MuJoCo's C++, not traced) changes the key", k3 not in (k1, k2))
        open(os.path.join(src, "assets", "new.png"), "wb").close()
        k4 = key(base)
        C.ok("sources: an added file changes the key", k4 not in (k1, k2, k3))
        os.unlink(os.path.join(src, "assets", "new.png"))
        C.ok("sources: removing it again gives the previous key", key(base) == k3)
        C.ok("sources: another robot's key does not depend on this robot's sources", key(dict(base, name="g1")) == kg1)
    finally:
        interface.SOURCES["stretch3"] = old
        shutil.rmtree(tmp, ignore_errors=True)
    C.ok("sources: the real folder gives the first key again", key(base) == k0)
    # environment
    keep = {k: os.environ.get(k) for k in ("SCHEDULER_JOB_ID", "MUJOCO_GL")}
    try:
        os.environ.update(SCHEDULER_JOB_ID="x-1", MUJOCO_GL="egl")
        C.ok("env: per-job variables leave the key unchanged", key(base) == k0)
    finally:
        for k, v in keep.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    C.ok("env: back to the first key", key(base) == k0)
    # robot package code
    extra = tempfile.NamedTemporaryFile("w", suffix=".py", dir=os.path.join(ROOT, "roboaide", "robots", "stretch3"), delete=False)
    try:
        extra.write("X = 1\n")
        extra.close()
        C.ok("code: a new file in the robot's package changes the key", key(base) != k0)
    finally:
        os.unlink(extra.name)
    C.ok("code: back to the first key once it is gone", key(base) == k0)


# -------------------------------------------------------------------------------------------------------------------- 2. sources
def source_checks(C):
    from roboaide import paths
    from roboaide.physics import model_cache
    from roboaide.robots import interface
    prefix = (os.path.realpath(sys.prefix) + os.sep, os.path.realpath(sys.base_prefix) + os.sep)   # the environment and its interpreter
    for name in interface.NAMES:
        roots = [os.path.realpath(os.path.join(paths.THIRD_PARTY, d)) for d in interface.SOURCES[name]]
        pkg = os.path.realpath(os.path.join(paths.ROOT, "roboaide", "robots", name))
        under = [os.path.realpath(p) for p in interface.source_files(name)]
        with model_cache.Tracer() as tr:
            spec = interface.build(name)
        names = set()
        for coll in ("meshes", "textures", "hfields", "skins"):
            for x in getattr(spec, coll):
                f = getattr(x, "file", "") or ""
                if f:
                    names.add(f)
        bad = []
        for f in sorted(names):
            if os.path.isabs(f):
                r = os.path.realpath(f)
                if not any(r.startswith(x + os.sep) for x in roots + [pkg]):
                    bad.append(f)
            elif not any(p.endswith(os.sep + f) for p in under):
                bad.append(f)
        C.ok(f"sources: {name}: all {len(names)} asset files of the built robot are under its SOURCES folders or its package", not bad, bad[:6])
        code = os.path.realpath(paths.ROOT) + os.sep
        read = sorted({os.path.realpath(p) for p in tr.files if os.path.isfile(p)})
        out = [p for p in read if not p.startswith(prefix) and not p.startswith(code) and not any(p.startswith(x + os.sep) for x in roots)
               and not p.startswith(("/proc/", "/sys/", "/dev/", "/etc/", "/usr/"))]
        C.ok(f"sources: {name}: every file Python read while building it ({len(read)}) is code, its sources or the interpreter", not out, out[:6])


# ------------------------------------------------------------------------------------------------------------------- 3. identity
def heavy(C, a):
    tmp = tempfile.mkdtemp(prefix="homecache_id_")
    cache_dir = os.path.join(tmp, "cache")
    env = dict(os.environ, PYTHONPATH=ROOT)
    me = os.path.abspath(__file__)

    def run(role_, out, start=0.0):
        return subprocess.Popen([PY, me, "--role", role_, "--robot", a.robot, "--steps", str(a.steps), "--cache-dir", cache_dir,
                                 "--out", out, "--start", str(start), "--rooms", a.rooms, "--people", a.people], env=env, cwd=ROOT)
    try:
        t = time.time()
        p_old, p_cold = run("old", os.path.join(tmp, "old.json")), run("cold", os.path.join(tmp, "cold.json"))
        start = time.time() + 15.0
        ps = [run("cached", os.path.join(tmp, f"par{i}.json"), start) for i in range(a.parallel)]
        codes = [p.wait() for p in [p_old, p_cold] + ps]
        C.ok(f"identity: the old, cold and {a.parallel} parallel cached processes ran", all(c == 0 for c in codes), codes)
        p = run("cached", os.path.join(tmp, "load.json"))
        C.ok("identity: the later fresh process ran", p.wait() == 0)
        print(f"heavy builds {time.time() - t:.0f} s", flush=True)
        R = {k: json.load(open(os.path.join(tmp, k + ".json"))) for k in ["old", "cold", "load"] + [f"par{i}" for i in range(a.parallel)]}
        par = [R[f"par{i}"] for i in range(a.parallel)]
        stored = [r for r in par if r["cache"].get("stored") is True]
        hits = [r for r in par if r["cache"].get("hit")]
        C.ok(f"concurrency: of {a.parallel} simultaneous callers exactly one built and stored, the others loaded it",
             len(stored) == 1 and len(hits) == a.parallel - 1, [(r["cache"].get("hit"), r["cache"].get("stored"), r["cache"].get("reason")) for r in par])
        if stored:
            w = stored[0]
            late = [r for r in hits if r["t1"] < w["t1"] - 1.0]
            C.ok("concurrency: no caller loaded before the writer had stored (they waited for its lock)", not late,
                 [(round(r["t1"] - w["t1"], 1)) for r in hits])
        C.ok("concurrency: the later fresh process is a hit", R["load"]["cache"].get("hit") is True, R["load"]["cache"])
        left = sorted(x for x in os.listdir(cache_dir) if ".tmp" in x or ".old" in x)
        C.ok("concurrency: no temporary or replaced entry folder left", not left, left)
        ents = [x for x in os.listdir(cache_dir) if os.path.isdir(os.path.join(cache_dir, x))]
        C.ok("concurrency: one entry", len(ents) == 1, ents)
        ref = R["cold"]
        C.ok(f"identity: the robot has actuators driven in the rollout ({ref['robot_actuators']})", ref["robot_actuators"] > 0)
        for lab in ["old", "load"] + [f"par{i}" for i in range(a.parallel)]:
            X = R[lab]
            for k in ("model", "data"):
                diff = sorted(n for n in set(ref[k]) | set(X[k]) if ref[k].get(n) != X[k].get(n))
                C.ok(f"identity {lab} vs cold: every {k} array equal ({len(ref[k])})", not diff, diff[:10])
            C.ok(f"identity {lab} vs cold: .mjb bytes equal", X["mjb"] == ref["mjb"], (X["mjb"][:12], ref["mjb"][:12]))
            sc = {k: (ref["data_scalars"][k], X["data_scalars"][k]) for k in ref["data_scalars"] if ref["data_scalars"][k] != X["data_scalars"][k]}
            C.ok(f"identity {lab} vs cold: data counters equal", not sc, sc)
            first = next((i for i, (x, y) in enumerate(zip(ref["per_step"], X["per_step"])) if x != y), None)
            C.ok(f"identity {lab} vs cold: {a.steps}-step rollout with the robot driven identical", X["traj"] == ref["traj"] and first is None,
                 f"first differing step {first}")
            ep = sorted(k for k in set(ref["end_parts"]) | set(X["end_parts"]) if ref["end_parts"].get(k) != X["end_parts"].get(k))
            C.ok(f"identity {lab} vs cold: Worlds and people equal after the rollout ({len(ref['end_parts'])})", not ep, ep)
            parts = sorted(k for k in set(ref["python_parts"]) | set(X["python_parts"]) if ref["python_parts"].get(k) != X["python_parts"].get(k))
            C.ok(f"identity {lab} vs cold: Python state equal in every part but meta (graph digest per part, {len(ref['python_parts'])} parts)",
                 set(parts) <= {"meta"}, parts)
            C.ok(f"identity {lab} vs cold: meta equal but for the build's wall times (cache.stable_meta)", X["stable_meta"] == ref["stable_meta"])
            C.ok(f"identity {lab} vs cold: the same people", X["people"] == ref["people"], (X["people"], ref["people"]))
            if lab == "old":
                C.ok("identity old: no meta['robot']; cold: the normal form", X["meta_robot"] is None and ref["meta_robot"] is not None)
            else:
                if stored:
                    W = stored[0]
                    wp = sorted(k for k in set(W["python_parts"]) | set(X["python_parts"]) if W["python_parts"].get(k) != X["python_parts"].get(k))
                    C.ok(f"identity {lab} vs the writer: Python state equal in every part, meta included", not wp, wp)
                for k in ("modstate", "modstate_end"):
                    common = set(ref[k]) & set(X[k])
                    ms = sorted(n for n in common if ref[k][n] != X[k][n])
                    C.ok(f"identity {lab} vs cold: module-level state equal ({'after the rollout' if k.endswith('end') else 'after the build'}, "
                         f"{len(common)} globals)", not ms, ms[:10])
                only = sorted(set(ref["modstate"]) ^ set(X["modstate"]))
                C.ok(f"identity {lab} vs cold: same modules and globals loaded", not only, only[:10])
        # staleness without building
        from benchmark.home import build, cache
        cache.CACHE_DIR = cache_dir
        args = cache._arguments(dict(_kw(a), robot=build.robot_args(_robot(a.robot))))
        sc = cache._load_statcache()
        key, _ = cache.static_key(args, sc)
        man = json.load(open(os.path.join(cache._entry(key), "manifest.json"), encoding="utf-8"))
        C.ok("stale: the stored entry's key is the key of these arguments and its inputs check clean", cache.check_inputs(man, sc) is None)
        flips = sorted(k for k in man["config"] if k.startswith("roboaide.robots."))
        C.ok(f"stale: the entry records the robot packages' switches ({len(flips)})", bool(flips), flips[:5])
        if flips:
            import importlib
            modname, _, var = flips[0].rpartition(".")
            mod = importlib.import_module(modname)
            old = getattr(mod, var)
            try:
                setattr(mod, var, ("flipped", old))
                why = cache.check_inputs(man, sc)
                C.ok(f"stale: a flipped robot switch ({flips[0]}) makes the entry stale", why is not None and flips[0] in why, why)
            finally:
                setattr(mod, var, old)
    finally:
        if not a.keep:
            shutil.rmtree(tmp, ignore_errors=True)
        else:
            print("kept", tmp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--heavy", action="store_true")
    ap.add_argument("--robot", default=ROBOT)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--parallel", type=int, default=3)
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--rooms", default="", help="--heavy: home rooms besides S01, '+'-separated, or all (default: S01 alone)")
    ap.add_argument("--people", default="none", help="--heavy: the home's cast (none | default | ...)")
    ap.add_argument("--role")
    ap.add_argument("--out")
    ap.add_argument("--cache-dir")
    ap.add_argument("--start", type=float, default=0.0)
    a = ap.parse_args()
    if a.role:
        role(a)
        return
    C = Check("robot_cache")
    key_checks(C)
    source_checks(C)
    if a.heavy:
        heavy(C, a)
    C.done()


if __name__ == "__main__":
    main()

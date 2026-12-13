"""Building a room for the stress tests as an episode builds it, and knowing which published object every instance is.

    from tests.stress import common
    B = common.build("s05")                 # the room's own adapter.build() (its default opening), or "s01" (fetch-cup-right-hand
                                            # opening, as room.py always did), or "home" (benchmark.home.build: the whole apartment)
    B.model, B.data, B.step(), B.enable_sleep(), B.bindings, B.used   # used: {instance prefix: Asset}

Every Asset.body_xml call made while the room is assembled is recorded, so the tests know each instance's object whatever Scene class
the room uses. In home mode an instance's bodies carry the room prefix ("s05/<instance>_<body>"); B.root_body(prefix, key) finds them.
"""
import importlib
import inspect
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
os.environ.setdefault("MUJOCO_GL", "egl")

S01_TASK = "fetch-cup-right-hand"
HOME_SETTLED = None          # home builds: another settled file (benchmark/home/build.py settled=; the drops triage --settled)


class Built:
    def __init__(self, room, model, data, step, enable_sleep, bindings, used, backend=None):
        self.room, self.model, self.data = room, model, data
        self.step, self.enable_sleep, self.bindings, self.used, self.backend = step, enable_sleep, bindings, used, backend
        self.look = None

    def root_body(self, prefix, key):
        import mujoco
        for name in (f"{prefix}_{key}",) + tuple(f"{r}/{prefix}_{key}" for r in ("s02", "s03", "s04", "s05", "s06")):
            i = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
            if i >= 0:
                return i
        return -1


HOME_CACHE = True        # False: always the cold build (the identity test's reference; test_home_cache.py --child ... --cold)
USED_FILE = "stress_used.json"     # beside the home-cache entry: the instances (prefix, object) its cold build placed (B.used on a hit)


def _log(msg):
    print(f"[stress home build] {msg}", file=sys.stderr, flush=True)


def home_build(kw, calls):
    """The whole home for the stress tests (fast gate): from the home cache (benchmark/home/cache.py, the
    renders' cache; verify=True: the loaded data checked against its stored digest), else the cold build, never silently: every
    outcome is logged (stderr) and kept in H["stress_build"]. A hit does not assemble the room, so the instances it placed (B.used,
    recorded by _record on a cold build) come from USED_FILE beside the entry, written by the first stress build of that entry; an
    entry without it (stored by a render) is built cold once to write it. The first lane builds under a lock, the others load."""
    import fcntl
    import json
    import time

    from benchmark.home import build as HB
    t0 = time.time()
    if not HOME_CACHE:
        H = HB.build(**kw)
        H["stress_build"] = dict(source="cold", reason="HOME_CACHE off", seconds=round(time.time() - t0, 1))
        _log(H["stress_build"])
        return H
    from benchmark.home import cache
    args = cache._arguments(kw)
    why = cache.uncacheable(args)
    if why:
        H = HB.build(**kw)
        H["stress_build"] = dict(source="cold", reason=f"uncacheable: {why}", seconds=round(time.time() - t0, 1))
        _log(H["stress_build"])
        return H
    key = cache.static_key(args, cache._load_statcache(), False)[0]
    side = os.path.join(cache._entry(key), USED_FILE)

    def write_used(H, key_):
        p = os.path.join(cache._entry(key_), USED_FILE)
        if not os.path.isdir(os.path.dirname(p)):
            return
        tmp = p + f".{os.getpid()}.tmp"
        json.dump([[prefix, a.name] for prefix, a in calls if not isinstance(a, str)], open(tmp, "w"))
        os.replace(tmp, p)

    def read_hit():
        """HC.build's hit path without the entry's lock (an entry is renamed into place whole, so a complete one is safe to read;
        under the lock 27 lanes would load one after another): (H, None) or (None, why not)."""
        entry = cache._entry(key)
        if not os.path.exists(os.path.join(entry, "manifest.json")):
            return None, "no entry"
        entry_mods = set(cache.model_cache.loaded_modules())
        statcache = cache._load_statcache()
        pre = cache._Prefetch(entry)
        man = json.load(open(os.path.join(entry, "manifest.json"), encoding="utf-8"))
        t1 = time.time()
        stale = cache.check_inputs(man, statcache, False) or cache._import_modules(man)
        L = None
        if stale is None:
            L = cache._load(entry, man, prefetch=pre)
            if cache.model_cache.data_digest(L["data"]) != man["data_digest"]:
                stale = "loaded data differs from its digest"
        if stale is None:
            stale = cache._restore_globals(man, L, entry_mods, False)
        if stale is not None:
            pre.th.join()
            return None, stale
        H = L["H"]
        H["cache"] = dict(hit=True, key=key, lockfree=True, **L["timing"], total_s=round(time.time() - t1, 2))
        return H, None

    def load(info0):
        H, stale = read_hit() if os.path.exists(side) else (None, "no stress instance list yet")
        if H is None:
            if os.path.exists(side):
                _log(dict(lockfree_read="failed", why=stale, then="HC.build (locked; cold on a miss)"))
            H = cache.build(verify=True, **kw)
        c = H.get("cache") or {}
        if c.get("hit") and os.path.exists(os.path.join(cache._entry(c.get("key")), USED_FILE)):
            from roboaide.physics.asset import Asset
            names = {}
            for prefix, name in json.load(open(os.path.join(cache._entry(c["key"]), USED_FILE))):
                calls.append((prefix, names.setdefault(name, Asset(name))))
            H["stress_build"] = dict(info0, source="cache hit", key=c.get("key"), seconds=round(time.time() - t0, 1),
                                     load=dict((k, v) for k, v in c.items() if k.endswith("_s")))
            return H
        if c.get("hit"):                                    # an entry with no instance list: build cold once to write it
            del calls[:]
            H = HB.build(**kw)
            write_used(H, c["key"])
            H["stress_build"] = dict(info0, source="cold", reason="cache entry without the stress instance list (written now)",
                                     key=c.get("key"), seconds=round(time.time() - t0, 1))
            return H
        write_used(H, c.get("key") or key)                  # a miss: HC.build built cold (recorded by _record) and stored the entry
        H["stress_build"] = dict(info0, source="cold", reason=f"cache miss: {c.get('reason')}", key=c.get("key"),
                                 cold_build_s=c.get("cold_build_s"), seconds=round(time.time() - t0, 1))
        return H

    H, info0 = None, {}
    if not os.path.exists(side):
        os.makedirs(cache.CACHE_DIR, exist_ok=True)
        with open(os.path.join(cache.CACHE_DIR, f"stress_{key}.lock"), "a+") as f:    # one lane builds, the others wait, then load
            w0 = time.time()
            fcntl.flock(f, fcntl.LOCK_EX)
            info0 = dict(waited_s=round(time.time() - w0, 1))
            if not os.path.exists(side):
                H = load(info0)
    if H is None:                                           # loads run in parallel, outside the lock
        H = load(info0)
    _log(H["stress_build"])
    return H


def _record():
    from roboaide.physics import asset
    calls, orig = [], asset.Asset.body_xml
    sig = inspect.signature(orig)

    def body_xml(self, *args, **kwargs):
        ba = sig.bind(self, *args, **kwargs)
        ba.apply_defaults()
        if not ba.arguments.get("_bare"):
            calls.append((ba.arguments.get("prefix") or self.name, self))
        return orig(self, *args, **kwargs)
    asset.Asset.body_xml = body_xml
    return calls, (lambda: setattr(asset.Asset, "body_xml", orig))


CATCH_Z, CATCH_NAME = -0.002, "stress_catch_ground"


def add_catch_ground(spec):
    """The catch ground of _catch_ground on one MjSpec (unchanged when its world body already has a plane). Returns spec."""
    import mujoco
    if not any(g.type == mujoco.mjtGeom.mjGEOM_PLANE for g in spec.worldbody.geoms):
        spec.worldbody.add_geom(name=CATCH_NAME, type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 1], pos=[0, 0, CATCH_Z],
                                friction=[0.35, 0.005, 0.0001], group=3)
    return spec


def _catch_ground():
    """A room built alone gets a ground plane at floor level (2 mm under the floor top z 0, so nothing resting on the floor touches
    it) when its build has no plane: an object that leaves the room through a door, room opening or window then lands as it would
    in the home, instead of falling forever (without it S02 alone gave 409 findings 24-44 m down). Rooms whose shell has its
    own ground (S01 floor plane, S03 / S05 home shell catch plane at -0.45 m) are left unchanged. Returns undo()."""
    from roboaide.physics import model as PM
    from roboaide.robots import interface
    origs = [(PM, PM.scene_spec), (interface, interface.scene_spec)]

    def wrap(f):
        def scene_spec(*args, **kwargs):
            return add_catch_ground(f(*args, **kwargs))
        return scene_spec
    for mod, f in origs:
        mod.scene_spec = wrap(f)
    return lambda: [setattr(mod, "scene_spec", f) for mod, f in origs]


def build(room="s01", state=None, options=None, task=None):
    calls, undo = _record()
    undo_catch = _catch_ground() if not (room == "home" or room.startswith("home:")) else (lambda: None)
    try:
        if room == "home" or room.startswith("home:"):
            import mujoco

            from benchmark.home import build as HB
            from roboaide.physics import speed
            from roboaide.physics import step as stepper
            # "home:sNN": the shell, S01 and room sNN only ("home:s01": the shell and S01), a unit of stress --split rooms;
            # "home:sNN+sMM": the shell, S01 and those rooms (a drop of one room's object on another room's support)
            unit = room.split(":", 1)[1] if ":" in room else None
            units = tuple(u for u in (unit or "").split("+") if u and u != "s01")
            kw = dict(time="day", settled=HOME_SETTLED)
            if unit is not None:
                kw["rooms"] = tuple(r for r in HB.ORDER if r in units)
            H = home_build(kw, calls)
            m, d = H["model"], H["data"]
            mujoco.mj_forward(m, d)
            B = Built("home", m, d, lambda: stepper.step(m, d), lambda tol=speed.SLEEP_TOL: (speed.setup(m, d), speed.enable_sleep(m, tol)), [], {})
        elif room == "s01" and state is None:
            from benchmark.s01 import adapter
            b, _, _ = adapter.build_opening(task or S01_TASK, options=options) if options else adapter.build_opening(task or S01_TASK)
            B = Built("s01", b.model, b.data, b.step, b.enable_sleep, b.sim.bindings, {}, b)
        else:
            ad = importlib.import_module(f"benchmark.{room}.adapter")
            kw = dict(options=options) if options else {}
            b = ad.build(state, **kw) if state else ad.build(**kw)
            B = Built(room, b.model, b.data, b.step, b.enable_sleep, b.sim.bindings, {}, b)
    finally:
        undo()
        undo_catch()
    # the room's look (lights with their parent bodies, emission targets with their bodies): Room.find_supports leaves the light
    # fixtures out (fixture_bodies)
    B.look = H.get("look") if B.room == "home" else getattr(B.backend, "scene_look", None)
    B.build_info = H.get("stress_build") if B.room == "home" else None
    for prefix, a in calls:
        B.used[prefix] = a
    return B


def stamp(room):
    """What a cached list of the room's objects depends on: the object index and the room's code."""
    from roboaide import paths
    files = [os.path.join(paths.ASSETS, "objects_index.json")]
    if room == "home":
        files += [os.path.join(ROOT, "benchmark", "home", "build.py")]
    else:
        files += [os.path.join(ROOT, "benchmark", room, "room.py"), os.path.join(ROOT, "benchmark", room, "data", "layout.json")]
    return [os.path.getmtime(f) for f in files if os.path.exists(f)]

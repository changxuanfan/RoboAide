"""Cached home builds: benchmark.home.build.build() stored once and loaded back exactly.

    from benchmark.home import cache as HC
    H = HC.build(people="default")       # same arguments and result as benchmark.home.build.build(); H["cache"] says what happened

The first call with given arguments builds cold (benchmark.home.build.build, unchanged) while recording every input, stores the result
and returns the cold result itself. Later calls with the same arguments and unchanged inputs load it:
  - model.mjb: the compiled model as the build left it (every array, including what the build changed after compiling);
  - data.npz: every MjData array and the full integration state (mj_getState), restored into a new MjData of the loaded model;
  - state.pkl: every other part of the result (look, cameras, meta, shell, rooms, the people with their bodies, the behaviour Worlds
    with their readers and writers) pickled bound to the model and data (roboaide/physics/model_cache.py), so the loaded Worlds and
    bodies act on the loaded model and data exactly as the cold ones act on theirs; and the module-level state the build created or
    changed (registries such as the behaviour types and the parked twin caps, hooks, caches keyed by the model), put back on loading
    after importing every module the cold build had imported, in its order.
The key: the arguments, every file of roboaide/ and benchmark/ (code and room data), every installed package version, the environment
variables that change a build (ENV_KEYS, an allowlist), and every input the cold build read: files Python opened,
directories it listed, the mesh / texture / skin files named in the model XML, the anny body cache; each by content (sha256; a file
whose size, mtime, ctime and inode are unchanged keeps its digest unless it changed within RACY_S of being read), each directory by
its listing; and the process-wide switches (UPPERCASE plain-data globals of the loaded roboaide / benchmark modules). Anything changed
-> a cold build that replaces the entry. An entry is written only after it was loaded back in the writing process and found identical
to the cold result (model arrays, data arrays, the Python state and the module state by model_cache.graph_digest); otherwise nothing is
stored and the cold result is used. A module the caller had already changed before the call (not as the cold build found it) also
means a cold build. Arguments that are not plain data (extra_spec, humans) are never cached: those calls build cold.
Robots: build(robot=dict(name, pose=(x, y, yaw), prefix)) attaches a robot as plain data (benchmark.home.build
.robot_args), the same model as extra_spec=lambda spec: roboaide.robots.interface.attach(spec, name, prefix, pose); it is cached.
Its key adds the content of every file of the robot's source folders outside this repository (roboaide.robots.interface.SOURCES:
the Menagerie folder, whose meshes and textures MuJoCo resolves in C++ where the input tracer cannot see them); the robot's package
code is under roboaide/ (already keyed). The people of the home cast (people=, plain data) are cached as before, with or without a
robot; only explicit Human objects (humans=) still build cold.
What a hit returns differs from a new cold build of the same arguments only in fields that measure the build's own wall time
(stable_meta() drops them): meta["timing"] and meta["rooms"][room]["build_s"] are the stored cold build's. (Human._jdefs, a cache
keyed by id() that Human.__getstate__ drops, is rebuilt on first use.) Everything else, Python state included, is the same in every
process: tests/scenes/home/test_robot_cache.py --heavy, which found and fixed the one other difference between two cold builds (S01's
pillbox_pills item order followed a set's per-process order).
Parallel callers with the same key wait for the first one's build (a lock file) and then load it.
Equality with a cold build (every array, the Python and module state, rollouts with sleep and with an active region) is
tests/scenes/home/test_load_cache.py."""
import contextlib
import fcntl
import hashlib
import inspect
import json
import os
import shutil
import sys
import time

import mujoco
import numpy as np

from roboaide import paths
from roboaide.physics import model_cache

FORMAT = 2
CACHE_DIR = os.path.join(paths.CACHE, "homecache")
MAX_BYTES = 60 << 30                 # least recently used entries beyond this are removed after a write
# The environment in the key is an ALLOWLIST: the variables the code under CODE_DIRS reads that can change the built home (none
# today: build switches are module constants, which the key covers). A blocklist would let any new per-job variable (a scheduler's
# job id, a flag path) make every job miss the cache. tests/scenes/home/test_cache_env.py checks that every ROBOAIDE_* / MUJOCO_* name in
# that code is listed in ENV_KEYS or ENV_NOT_BUILD.
ENV_KEYS = ()
ENV_NOT_BUILD = ("MUJOCO_GL",                # the render backend
                 "ROBOAIDE_CORES",           # worker and thread count (scheduling only)
                 "ROBOAIDE_CANARY_SECRET", "ROBOAIDE_ROLE", "ROBOAIDE_TEST_DIE_AFTER_CALL")   # harness jail / server tests
CODE_DIRS = ("roboaide", "benchmark")
UNCACHED = ("extra_spec", "humans")  # arguments that are objects, not data
SKIP_INPUT_PREFIXES = model_cache.SKIP_PREFIXES
# module globals not stored: big caches that are rebuilt identically on first use from stored inputs (the anny body model, read from
# the anny cache files, which are inputs), and this cache's own modules
GLOBAL_EXCLUDE = ("roboaide.resident.body_model:_model", "roboaide.resident.body_model:_S01_V", "roboaide.physics.model_cache",
                  "benchmark.home.cache",
                  # read-only caches of published data files, filled on first use (their files are inputs of the entry)
                  "roboaide.robots.meshpack", "roboaide.robots.g1.model:_FITS")


def stable_meta(meta):
    """meta without the fields that measure the build's own wall time (they differ between any two cold builds)."""
    out = {k: v for k, v in meta.items() if k != "timing"}
    if isinstance(out.get("rooms"), dict):
        out["rooms"] = {r: ({k: v for k, v in i.items() if k != "build_s"} if isinstance(i, dict) else i) for r, i in out["rooms"].items()}
    return out


def _build_fn():
    from benchmark.home import build as HB
    return HB.build


def _arguments(kw):
    sig = inspect.signature(_build_fn())
    b = sig.bind(**kw)
    b.apply_defaults()
    return dict(b.arguments)


def uncacheable(args):
    if args.get("settled") is not None:                  # another settled file (build(settled=path)): its content is not in the key
        return "argument settled names a file outside the keyed code and data"
    for k in UNCACHED:
        v = args.get(k)
        if v is not None and not (isinstance(v, (tuple, list)) and not v):
            return f"argument {k} is not plain data"
    if model_cache._plain(args) is None:
        bad = [k for k, v in args.items() if model_cache._plain(v) is None]
        return f"arguments not plain data: {bad}"
    return None


def _statcache_path():
    return os.path.join(CACHE_DIR, "statcache.json")


def _load_statcache():
    try:
        with open(_statcache_path(), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def _save_statcache(sc):
    os.makedirs(CACHE_DIR, exist_ok=True)
    tmp = _statcache_path() + f".{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(sc, f)
    os.replace(tmp, _statcache_path())


def code_files():
    out = []
    for d in CODE_DIRS:
        out += model_cache.tree_files(os.path.join(paths.ROOT, d))
    return out


def key_env(environ=None):
    """The environment part of the key: the ENV_KEYS variables that are set."""
    e = os.environ if environ is None else environ
    return {k: e[k] for k in sorted(ENV_KEYS) if k in e}


def robot_sources(robot, statcache, verify=False):
    """{path relative to third_party/: sha256} of every file of the robot's source folders (roboaide.robots.interface.SOURCES)."""
    from roboaide.robots import interface
    files = interface.source_files(robot["name"])
    dg = model_cache.digest_files(files, statcache, verify)
    return {os.path.relpath(p, paths.THIRD_PARTY): d for p, d in sorted(dg.items())}


def static_key(args, statcache, verify=False):
    """The part of the key known before building: arguments, code and data files, package versions, environment, format; with a
    robot, the content of its source folders outside the repository."""
    code = model_cache.digest_files(code_files(), statcache, verify)
    env = key_env()
    parts = dict(format=FORMAT, args=model_cache._plain(args), code=model_cache.json_digest({os.path.relpath(p, paths.ROOT): d for p, d in code.items()}),
                 versions=model_cache.json_digest(model_cache.package_versions()), env=env, root=os.path.realpath(paths.ROOT))
    if args.get("robot") is not None:
        parts["robot_sources"] = model_cache.json_digest(robot_sources(args["robot"], statcache, verify))
    return model_cache.json_digest(parts)[:24], parts


def _entry(key):
    return os.path.join(CACHE_DIR, key)


@contextlib.contextmanager
def _lock(key):
    os.makedirs(CACHE_DIR, exist_ok=True)
    with open(os.path.join(CACHE_DIR, key + ".lock"), "a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def _input_paths(files, root):
    """Inputs worth fingerprinting: real files outside the interpreter, the code tree (already in the key) and this cache."""
    skip = tuple(os.path.realpath(p) + os.sep for p in {sys.prefix, sys.base_prefix, sys.exec_prefix} | {os.path.join(root, d) for d in CODE_DIRS}
                 | {CACHE_DIR})
    out = set()
    for p in files:
        a = os.path.abspath(p)
        r = os.path.realpath(a)                         # one name per file: a path through a symlink and its real path are one input
        if a.startswith(SKIP_INPUT_PREFIXES) or r.startswith(SKIP_INPUT_PREFIXES) or r.endswith((".pyc", ".py")) or r.startswith(skip):
            continue
        if os.path.isfile(r):
            out.add(r)
    return out


def _extra_inputs():
    """Files read outside Python's open(): the anny body cache (safetensors, read by torch / safetensors) when anny was used."""
    out = set()
    if "anny" in sys.modules:
        try:
            import pathlib

            from anny import paths as AP
            out |= {str(p) for p in pathlib.Path(AP.get_anny_cache_path()).resolve().rglob("*") if p.is_file()}
        except Exception:
            pass
    return out


def _dirs_of(files):
    """Every directory holding an input file (its listing is fingerprinted: a file added beside an input changes the key)."""
    return {os.path.dirname(p) for p in files}


def check_inputs(man, statcache, verify=False):
    """None when every recorded input still has its digest, else the first reason it does not."""
    bad = model_cache.changed_inputs(man["inputs"], statcache, verify)
    if bad:
        return f"input changed: {bad[0]}" + (f" (and {len(bad) - 1} more)" if len(bad) > 1 else "")
    for p, (key, d) in man["dirs"].items():
        try:
            st = os.stat(p)
        except OSError:
            return f"directory gone: {p}"
        if model_cache._stat_key(st) != key and model_cache.listing_digest(p) != d:
            return f"directory listing changed: {p}"
    cfg = model_cache.module_config()
    for k, v in man["config"].items():
        if k in cfg and cfg[k] != v:
            return f"switch differs: {k} = {cfg[k]} (stored {v})"
    return None


def _write(entry, H, args, parts, tracer, specfiles, statcache, cold_s, config, mods_before, globals_before):
    """Store H under `entry` (a temporary folder first, verified by loading it back, then renamed). Returns (ok, info).
    Module state: every module-level global of roboaide / benchmark the build created or changed (compared with its digest before the
    build; every global of a module the build imported) is stored with the result and put back on loading."""
    m, d = H["model"], H["data"]
    t0 = time.time()
    tmp = entry + f".tmp{os.getpid()}"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    rest = {k: v for k, v in H.items() if k not in ("model", "data", "cache")}
    mods = model_cache.loaded_modules()
    vals = model_cache.module_globals(mods, GLOBAL_EXCLUDE)
    after = model_cache.global_digests(vals, m, d)
    cand = sorted(k for k in vals if k.split(":")[0] not in mods_before or globals_before.get(k) != after[k])
    bad = {}
    for k in cand:
        try:
            model_cache.dumps(model_cache.wrap_id_keyed({k: vals[k]}, m, d), m, d, strict=True)
        except Exception as e:
            bad[k] = f"{type(e).__name__}: {str(e)[:160]}"
    if bad:
        shutil.rmtree(tmp, ignore_errors=True)
        return False, dict(reason=f"module state not storable: {bad}")
    G = model_cache.wrap_id_keyed({k: vals[k] for k in cand}, m, d)
    try:
        blob, report = model_cache.dumps(dict(H=rest, G=G), m, d, strict=True)
    except Exception as e:
        shutil.rmtree(tmp, ignore_errors=True)
        return False, dict(reason=f"Python state not storable: {type(e).__name__}: {str(e)[:300]}")
    mujoco.mj_saveModel(m, os.path.join(tmp, "model.mjb"), None)
    arrays = model_cache.data_arrays(d)
    np.savez(os.path.join(tmp, "data.npz"), __state__=model_cache.get_state(m, d), **{"a:" + k: v for k, v in arrays.items()})
    with open(os.path.join(tmp, "state.pkl"), "wb") as f:
        f.write(blob)
    files = _input_paths(tracer.files | specfiles.files, paths.ROOT) | _extra_inputs()
    inputs = model_cache.digest_files(files, statcache)
    inputs = {p: dg for p, dg in inputs.items() if dg is not None}
    dirs = {p: [model_cache._stat_key(os.stat(p)), model_cache.listing_digest(p)] for p in sorted(_dirs_of(inputs) | {x for x in tracer.dirs if os.path.isdir(x)})}
    man = dict(format=FORMAT, key_parts=parts, args=model_cache._plain(args), inputs=inputs, dirs=dirs, config=config,
               model_digest=model_cache.model_digest(m), data_digest=model_cache.data_digest(d), state_sha=hashlib.sha256(blob).hexdigest(),
               state_digest=model_cache.graph_digest(rest, m, d),
               state_report=report, cold_build_s=round(cold_s, 2), created=time.strftime("%Y-%m-%d %H:%M:%S"), pid=os.getpid(),
               modules=mods, packages=model_cache.packages(), globals={k: [globals_before.get(k) if k.split(":")[0] in mods_before else None, after[k]] for k in cand},
               scalars=dict(time=float(d.time)))
    # load it back here and compare with the cold result before anyone can use it
    try:
        L = _load(tmp, man, verify_model=True)
    except Exception as e:
        shutil.rmtree(tmp, ignore_errors=True)
        return False, dict(reason=f"stored entry does not load: {type(e).__name__}: {str(e)[:300]}")
    bad = []
    if L["model_digest"] != man["model_digest"]:
        bad.append("model arrays: " + ",".join(model_cache.array_diff(model_cache._arrays(m, model_cache.MODEL_STRUCTS), model_cache._arrays(L["model"], model_cache.MODEL_STRUCTS))[:10]))
    if model_cache.data_digest(L["data"]) != man["data_digest"]:
        bad.append("data arrays: " + ",".join(model_cache.array_diff(model_cache._arrays(d), model_cache._arrays(L["data"]))[:10]))
    if model_cache.graph_digest({k: v for k, v in L["H"].items() if k not in ("model", "data", "cache")}, L["model"], L["data"]) != man["state_digest"]:
        bad.append("Python state differs after loading it back (graph digest)")
    gd = model_cache.global_digests(L["G"], L["model"], L["data"])
    gbad = [k for k in cand if gd.get(k) != after[k]]
    if gbad:
        bad.append(f"module state differs after loading it back: {gbad[:8]}")
    if bad:
        shutil.rmtree(tmp, ignore_errors=True)
        return False, dict(reason="; ".join(bad))
    man["write_s"] = round(time.time() - t0, 2)
    with open(os.path.join(tmp, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(man, f, indent=0)
    old = entry + f".old{os.getpid()}"
    if os.path.exists(entry):
        os.replace(entry, old)
    os.replace(tmp, entry)
    shutil.rmtree(old, ignore_errors=True)
    return True, dict(write_s=man["write_s"], state_mb=round(len(blob) / 1e6, 1), inputs=len(inputs), dirs=len(dirs), report=report)


def _import_modules(man):
    """Import every roboaide / benchmark module the cold build had loaded, in its order (their import-time registrations: behaviour
    types, joint algorithms, hooks). None, or the reason it failed."""
    import importlib
    for n in man.get("packages", []):              # what the cold build had imported (torch, anny, ...): imported here while the
        if n not in sys.modules and n not in ("roboaide", "benchmark", "tests"):   # model loads in the background
            try:
                importlib.import_module(n)
            except Exception:
                pass                                    # a package that cannot be imported on its own is imported by what needs it
    for n in man.get("modules", []):
        if n not in sys.modules:
            try:
                importlib.import_module(n)
            except Exception as e:
                return f"module {n} does not import: {type(e).__name__}: {str(e)[:200]}"
    return None


def _restore_globals(man, L, entry_mods, verify=False):
    """Put back the module state the cold build created or changed. A module the caller had loaded before this call is put back only
    when its global is still as the cold build found it; otherwise nothing is put back and the reason is returned (-> cold build)."""
    m, d, G = L["model"], L["data"], L["G"]
    todo = []
    for k, (before, after) in man.get("globals", {}).items():
        mod = k.split(":")[0]
        if mod in entry_mods:
            cur = model_cache.global_digests({k: getattr(sys.modules[mod], k.split(":", 1)[1], None)}, m, d)[k]
            if cur == after:
                continue
            if before is None or cur != before:
                return f"module state {k} differs from the cold build's (the caller changed it)"
        todo.append(k)
    for k in todo:
        model_cache.restore_global(k, G[k])
    if verify:
        got = model_cache.global_digests({k: getattr(sys.modules[k.split(":")[0]], k.split(":", 1)[1], None) for k in man.get("globals", {})}, m, d)
        bad = [k for k, (_, a) in man.get("globals", {}).items() if got[k] != a]
        if bad:
            raise RuntimeError(f"module state not restored as stored: {bad[:6]}")
    return None


class _Prefetch:
    """Reads an entry's files in a thread (MuJoCo's mjb loader releases the GIL) while the inputs are checked and modules imported."""
    def __init__(self, entry):
        import threading
        self.entry, self.out, self.err = entry, {}, None
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()

    def _run(self):
        try:
            t = time.time()
            self.out["model"] = mujoco.MjModel.from_binary_path(os.path.join(self.entry, "model.mjb"))
            self.out["mjb_s"] = time.time() - t
            z = np.load(os.path.join(self.entry, "data.npz"))
            self.out["arrays"] = {k[2:]: z[k] for k in z.files if k.startswith("a:")}
            self.out["state"] = z["__state__"]
            with open(os.path.join(self.entry, "state.pkl"), "rb") as f:
                self.out["blob"] = f.read()
            self.out["read_s"] = time.time() - t
        except Exception as e:
            self.err = e

    def get(self):
        t = time.time()
        self.th.join()
        if self.err is not None:
            raise self.err
        self.out["wait_s"] = time.time() - t
        return self.out


def _load(entry, man, verify_model=False, prefetch=None):
    t = time.time()
    P = (prefetch or _Prefetch(entry)).get()
    m = P["model"]
    t_m = time.time() - t
    d = model_cache.restore_data(m, P["arrays"], P["state"], man.get("scalars", {}))
    t_d = time.time() - t - t_m
    blob = P["blob"]
    if hashlib.sha256(blob).hexdigest() != man["state_sha"]:
        raise ValueError("state.pkl does not match its manifest")
    st = model_cache.loads(blob, m, d)
    t_p = time.time() - t - t_m - t_d
    H = dict(model=m, data=d, **st["H"])
    out = dict(H=H, G=st["G"], model=m, data=d, timing=dict(read_s=round(P["read_s"], 2), mjb_s=round(P["mjb_s"], 2), wait_s=round(t_m, 2),
                                                          data_s=round(t_d, 2), state_s=round(t_p, 2)))
    if verify_model:
        out["model_digest"] = model_cache.model_digest(m)
    return out


def build(cache=True, verify=False, write="sync", **kw):
    """benchmark.home.build.build(**kw), from the cache when it holds this build. cache=False: always cold (nothing stored).
    verify=True: every input re-read by content (no stat shortcut) and the loaded data checked against its stored digest.
    write="background": on a miss the cold result is returned at once and the entry is written
    (and loaded back and compared, as always) by a forked copy of this process, so the ~20 s write is off the caller's path; this
    process waits for that copy when it exits. The copy writes without the key's lock (the caller's lock is released when it
    returns): a parallel caller with the same key may build cold too; entries are renamed into place whole, so nothing half-written
    is ever read."""
    t0 = time.time()
    entry_mods = set(model_cache.loaded_modules())
    fn = _build_fn()
    if kw.get("robot") is not None:                     # one normal form: equal robots give one key (and the cold build gets the same)
        from benchmark.home.build import robot_args
        kw = dict(kw, robot=robot_args(kw["robot"]))
    args = _arguments(kw)
    info = dict(hit=False, stored=False)
    why = uncacheable(args) if cache else "cache=False"
    if why:
        H = fn(**kw)
        info.update(reason=why, total_s=round(time.time() - t0, 2))
        H["cache"] = info
        return H
    statcache = _load_statcache()
    key, parts = static_key(args, statcache, verify)
    entry = _entry(key)
    info.update(key=key, key_s=round(time.time() - t0, 2))
    with _lock(key):
        man = None
        if os.path.exists(os.path.join(entry, "manifest.json")):
            pre = _Prefetch(entry)
            with open(os.path.join(entry, "manifest.json"), encoding="utf-8") as f:
                man = json.load(f)
            t1 = time.time()
            stale = check_inputs(man, statcache, verify)
            info["check_s"] = round(time.time() - t1, 2)
            if stale is None:
                t1 = time.time()
                stale = _import_modules(man)
                info["import_s"] = round(time.time() - t1, 2)
            if stale is None:
                L = _load(entry, man, prefetch=pre)
                if verify and model_cache.data_digest(L["data"]) != man["data_digest"]:
                    stale = "loaded data differs from its digest"
            if stale is None:
                t1 = time.time()
                stale = _restore_globals(man, L, entry_mods, verify)
                info["globals_s"] = round(time.time() - t1, 2)
                if stale is None:
                    H = L["H"]
                    info.update(hit=True, **L["timing"], total_s=round(time.time() - t0, 2), cold_build_s=man.get("cold_build_s"))
                    os.utime(os.path.join(entry, "manifest.json"))
                    if model_cache.HASHED:
                        _save_statcache(statcache)
                    H["cache"] = info
                    return H
            pre.th.join()                              # not used: wait for the reader before building (its memory is freed)
            info["reason"] = stale
        else:
            info["reason"] = "no entry"
        config = model_cache.module_config()
        mods_before = set(model_cache.loaded_modules())
        globals_before = model_cache.global_digests(model_cache.module_globals(mods_before, GLOBAL_EXCLUDE))
        t1 = time.time()
        with model_cache.Tracer() as tr, model_cache.SpecFiles() as sf:
            H = fn(**kw)
        cold = time.time() - t1
        info["cold_build_s"] = round(cold, 2)
        config.update({k: v for k, v in model_cache.module_config().items() if k not in config})
        if write == "background":
            pid = os.fork()
            if pid == 0:                                                   # the copy: write, check, prune, then leave at once
                code = 1
                try:
                    ok, wi = _write(entry, H, args, parts, tr, sf, statcache, cold, config, mods_before, globals_before)
                    shutil.rmtree(entry + f".tmp{os.getpid()}", ignore_errors=True)
                    _save_statcache(statcache)
                    if ok:
                        prune()
                    code = 0 if ok else 2
                finally:
                    os._exit(code)
            import atexit
            atexit.register(_reap, pid)
            info.update(stored="background", write=dict(pid=pid), total_s=round(time.time() - t0, 2))
            H["cache"] = info
            return H
        try:
            ok, wi = _write(entry, H, args, parts, tr, sf, statcache, cold, config, mods_before, globals_before)
        except Exception as e:
            ok, wi = False, dict(reason=f"write failed: {type(e).__name__}: {str(e)[:300]}")
        finally:
            shutil.rmtree(entry + f".tmp{os.getpid()}", ignore_errors=True)
        info["stored"] = ok
        info["write"] = wi
        _save_statcache(statcache)
    if ok:
        prune()
    info["total_s"] = round(time.time() - t0, 2)
    H["cache"] = info
    return H


def _reap(pid):
    try:
        os.waitpid(pid, 0)
    except ChildProcessError:
        pass


def prune(max_bytes=None):
    """Remove the least recently used entries until the cache holds at most max_bytes. Returns the removed keys."""
    max_bytes = MAX_BYTES if max_bytes is None else max_bytes
    if not os.path.isdir(CACHE_DIR):
        return []
    ents = []
    for k in os.listdir(CACHE_DIR):
        p = os.path.join(CACHE_DIR, k, "manifest.json")
        if os.path.exists(p):
            size = sum(os.path.getsize(os.path.join(CACHE_DIR, k, f)) for f in os.listdir(os.path.join(CACHE_DIR, k)))
            ents.append((os.path.getmtime(p), k, size))
    ents.sort()
    total, out = sum(e[2] for e in ents), []
    while ents and total > max_bytes:
        _, k, size = ents.pop(0)
        shutil.rmtree(os.path.join(CACHE_DIR, k), ignore_errors=True)
        total -= size
        out.append(k)
    return out

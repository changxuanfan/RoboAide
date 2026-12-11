"""Scene build from shard libraries: the render process builds the scene's external models from per-shard libraries instead of
appending every look file into one scene (63 min for the whole home: Blender's append costs time in proportion to what the file
already holds, so one scene of 21 k objects is quadratic).

  - The look files of a scene are dealt to N shards by a stable hash of their path in the asset pack (a file always lands in the
    same shard, so a change to one model touches one shard). A shard library holds one copy of every distinct model of its files
    (one per fingerprint, blender_worker.plan_assets "sig"), each in its own collection, built exactly as the worker builds a
    model (blender_worker.build_assets: lean copies, glTF libraries, states, copies sharing meshes) and with the edits that belong
    to the model itself already made (modifiers applied as force_instancing does, glass shadows, mirror / screen / smudge from the
    material's own properties, thin glass).
  - A shard library is known by the content of what it holds: the fingerprints of its models (each made from the content hash
    of the look file), the worker code that builds it, and the look switches it depends on. Missing shards are built in parallel
    processes (blender_worker.py SCENE --shard JOB), ~10-25 s each; present ones are reused by any scene that needs them.
  - The render process LINKS the libraries (no append: 21 k objects in ~15 s) and places one empty per model that instances its
    collection; the empty is the model's holder (posed every frame, hidden as a whole). A model the worker edits object by object
    at run time (multi-state fabric, vt_ objects / materials, the look's target table and material_fx naming its body) is
    "dynamic": it is built into the scene the usual way (local objects), as are all models sharing its file and collection.
This module has no bpy: the plan, the keys, the dynamic set and the parallel build; blender_worker.py does the Blender side."""
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time

SHARD_VERSION = "1"
DEFAULT_SHARDS = 24             # each shard file is one link call in the render process (~0.5-2.5 s, growing with Main): fewer,
                                # larger files link faster; the pull queue (most expensive first) keeps the processes busy
LEAN_PER_JOB = 12               # look files per "copy dynamic models" job (lean copies of the dynamic models' files, made in parallel
                                # before the dynamic file is built, so its build only appends)
FLAGS = ("glass_shadows", "thin_glass")          # look switches a shard's content depends on


def _stable(path, root):
    p = os.path.realpath(path)
    if root and p.startswith(os.path.realpath(root) + "/"):
        p = os.path.relpath(p, os.path.realpath(root))
    return p


def code_digest(files):
    h = hashlib.sha1()
    for f in files:
        h.update(os.path.basename(f).encode())
        with open(f, "rb") as fh:
            h.update(fh.read())
    return h.hexdigest()[:16]


def plan(assets, plan_rows, asset_root, cache_dir, flags, code, n=DEFAULT_SHARDS, extra=()):
    """[shard dict(k, key, path, side, reps={sig: first index}, indices=[...], files=[...])] for the scene's models."""
    shards = [dict(k=k, reps={}, indices=[], files=set()) for k in range(n)]
    for i, (a, q) in enumerate(zip(assets, plan_rows)):
        f = a.get("blend") or a.get("file")
        k = int(hashlib.sha1(_stable(f, asset_root).encode()).hexdigest()[:8], 16) % n
        s = shards[k]
        s["indices"].append(i)
        s["files"].add(f)
        s["reps"].setdefault(q["sig"], i)
    out = []
    for s in shards:
        if not s["reps"]:
            continue
        key = hashlib.sha1(json.dumps([SHARD_VERSION, code, sorted(s["reps"]), {k: flags.get(k) for k in FLAGS},
                                       os.path.realpath(asset_root or ""), list(extra)], sort_keys=True).encode()).hexdigest()[:24]
        base = os.path.join(cache_dir, "shards", key[:2], key)
        cost = sum(os.path.getsize(f) for f in s["files"] if os.path.exists(f)) + 2_000_000 * len(s["reps"])
        s.update(key=key, path=base + ".blend", side=base + ".json", files=sorted(s["files"]), cost=cost)
        out.append(s)
    return out


def lean_jobs(todo, cache_dir=None):
    """"Copy dynamic models" jobs: the missing lean copies ({look file: lean copy path}) of the dynamic models' files, LEAN_PER_JOB
    files per job, the largest files dealt first (each to the job with the fewest bytes). Run in the same pull queue as the shards,
    before the dynamic file (its "after")."""
    files = sorted(todo, key=lambda f: -(os.path.getsize(f) if os.path.exists(f) else 0))
    n = max(1, -(-len(files) // LEAN_PER_JOB))
    jobs = [dict(files=[], cost=0) for _ in range(n)]
    for f in files:
        j = min(jobs, key=lambda x: (x["cost"], len(x["files"])))
        j["files"].append(f)
        j["cost"] += os.path.getsize(f) if os.path.exists(f) else 0
    out = []
    for k, j in enumerate(jobs):
        if not j["files"]:
            continue
        key = hashlib.sha1(json.dumps(["lean", SHARD_VERSION, sorted(todo[f] for f in j["files"])]).encode()).hexdigest()[:24]
        lean = sorted(todo[f] for f in j["files"])
        root = cache_dir or os.path.dirname(os.path.dirname(os.path.dirname(lean[0])))   # lean copies live in <cache>/lean/xx/
        out.append(dict(k=-2 - k, key=key, kind="lean", files=sorted(j["files"]), lean=lean, outs=lean,
                        path=os.path.join(root, "shards", key[:2], "lean_" + key), reps={}, indices=[], cost=10 ** 13 + j["cost"]))
    return out


def dyn_shard(indices, plan_rows, cache_dir, code, flags, extra=(), after=()):
    """The scene's dynamic models (by the look: states, the target table and material_fx bodies) as one file, exactly as
    build_assets leaves them (no edits; holders tagged with their fingerprints): the render process OPENS it (no append) and takes
    its models over. Built in the same pull queue as the shards, keyed by the fingerprints it holds (with copies)."""
    key = hashlib.sha1(json.dumps(["dyn", SHARD_VERSION, code, sorted(plan_rows[i]["sig"] for i in indices),
                                   {k: flags.get(k) for k in FLAGS}, list(extra)], sort_keys=True).encode()).hexdigest()[:24]
    base = os.path.join(cache_dir, "shards", key[:2], "dyn_" + key)
    return dict(k=-1, key=key, path=base + ".blend", side=base + ".json", reps={plan_rows[i]["sig"]: i for i in indices},
                indices=list(indices), all_indices=True, files=[], cost=10 ** 12, raw=True, after=list(after))


def ready(s):
    """A job's results exist: a shard's library and record, a "copy dynamic models" job's lean copies (outs)."""
    return all(os.path.exists(p) for p in (s.get("outs") or (s["path"], s["side"])))


def _lock_path(s):
    p = s["path"]
    return (p[:-6] if p.endswith(".blend") else p) + ".lock"


def try_lock(s):
    """The job's lock (one per shard / job, beside its library), taken without waiting: an open descriptor, or None while another
    process holds it. A lock file removed by its holder between our open and our lock is taken again (inode check)."""
    p = _lock_path(s)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    while True:
        fd = os.open(p, os.O_RDWR | os.O_CREAT, 0o664)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd)
            return None
        try:
            if os.fstat(fd).st_ino == os.stat(p).st_ino:
                return fd
        except FileNotFoundError:
            pass
        os.close(fd)


def unlock(s, fd):
    """Release a job's lock and remove its file (removed while still held, so no other process can hold a removed file)."""
    try:
        os.remove(_lock_path(s))
    except FileNotFoundError:
        pass
    os.close(fd)


def build(shards, scene_dir, worker, plan_rows, procs, log_dir):
    """Build the shards that are missing with `procs` processes as a pull queue (so every worker stays busy to the end): the
    most expensive first (cost estimate: look-file bytes + a fixed share per model), a freed process takes the next; a job waits for
    the jobs named in its "after".
    Several render processes may share one cache (and start together on an empty one): every job, shards and "copy dynamic models"
    jobs alike, is built under its own lock (try_lock), so no two processes ever build the same thing. A job locked by another
    process is set aside and its result awaited; when that process releases the lock without the result (it failed or was
    stopped), this one builds the job itself.
    Threads: `procs` is the builders' whole share of the caller's cores; each build process gets procs // (processes) threads
    (1 when every slot is used; more when fewer jobs than processes are missing), so the builders never run more than `procs`.
    Returns per-job records (reused / built here / built by another process) and per-process busy time and idle tail (wall minus
    the process's busy time)."""
    todo = [s for s in shards if not ready(s)]
    recs = {s["key"]: dict(k=s["k"], reused=True, models=len(s["reps"])) for s in shards if ready(s)}
    os.makedirs(log_dir, exist_ok=True)
    running, held, t0, done = [], [], time.time(), set(recs)
    slots = [dict(busy=0.0, n=0, last=0.0) for _ in range(max(1, min(procs, len(todo))))]
    per = max(1, int(procs) // len(slots))                 # threads of each build process (blender_worker THREADS)
    free = list(range(len(slots)))

    def launch(s, fd):
        os.makedirs(os.path.dirname(s["path"]), exist_ok=True)
        if s.get("kind") == "lean":
            job = dict(key=s["key"], kind="lean", files=s["files"], lean=s["lean"], plan={}, threads=per)
        else:
            job = dict(key=s["key"], out=s["path"], side=s["side"], raw=bool(s.get("raw")), threads=per,
                       reps=sorted(s["indices"]) if s.get("all_indices") else sorted(s["reps"].values()),
                       plan={str(i): dict(plan_rows[i], key=list(plan_rows[i]["key"])) for i in s["indices"]})
        tag = f"{s['key']}.{os.getpid()}"
        jp = os.path.join(log_dir, f"shard_{tag}.job.json")
        with open(jp, "w") as f:
            json.dump(job, f)
        log = open(os.path.join(log_dir, f"shard_{tag}.log"), "w")
        p = subprocess.Popen([sys.executable, worker, scene_dir, "--shard", jp], stdout=log, stderr=subprocess.STDOUT,
                             stdin=subprocess.DEVNULL)
        return p, s, time.time(), log, free.pop(0), fd, jp

    def by_other(s, waited):
        recs[s["key"]] = dict(k=s["k"], reused=True, by_other=True, models=len(s["reps"]), waited=round(waited, 1))
        done.add(s["key"])

    def start(s):
        """Take s's lock and launch it; False when another process holds it or already finished it."""
        fd = try_lock(s)
        if fd is None:
            return False
        if ready(s):                                     # finished by another process since we looked
            unlock(s, fd)
            by_other(s, time.time() - t0)
            return True
        running.append(launch(s, fd))
        return True

    queue = list(sorted(todo, key=lambda s: -s["cost"]))
    try:
        while queue or running or held:
            for s in list(held):                         # set aside: finished by the other process, or its lock was released
                if ready(s):
                    held.remove(s)
                    by_other(s, time.time() - t0)
                elif free and set(s.get("after") or ()) <= done and start(s):
                    held.remove(s)
            while free:
                nxt = next((q for q in queue if set(q.get("after") or ()) <= done), None)
                if nxt is None:
                    break
                queue.remove(nxt)
                if not start(nxt):
                    held.append(nxt)
            time.sleep(0.2)
            for r in list(running):
                p, s, ts, log, slot, fd, jp = r
                if p.poll() is None:
                    continue
                running.remove(r)
                log.close()
                ok = p.returncode == 0 and ready(s)
                unlock(s, fd)
                dt = time.time() - ts
                slots[slot]["busy"] += dt
                slots[slot]["n"] += 1
                slots[slot]["last"] = time.time() - t0
                free.append(slot)
                recs[s["key"]] = dict(k=s["k"], reused=False, models=len(s["reps"]), rc=p.returncode, seconds=round(dt, 1))
                done.add(s["key"])
                if not ok:
                    raise RuntimeError(f"shard {s['key']} failed (exit {p.returncode}), log {log.name}")
                try:
                    os.remove(jp)
                except OSError:
                    pass
    finally:                                             # on any failure: stop our builds and release their locks
        for p, s, ts, log, slot, fd, jp in running:
            p.kill()
            p.wait()
            log.close()
            unlock(s, fd)
    for s in shards:                                   # least recently used shards are evicted by mtime
        try:
            os.utime(s["path"])
        except OSError:
            pass
    wall = time.time() - t0
    used = [x for x in slots if x["n"]]
    built = sum(1 for r in recs.values() if r.get("reused") is False)
    return dict(built=built, by_other=sum(1 for r in recs.values() if r.get("by_other")), reused=len(shards) - built, wall=round(wall, 1),
                threads_per_build=per,
                shards=recs, workers=[dict(busy=round(x["busy"], 1), shards=x["n"], idle_tail=round(wall - x["last"], 1)) for x in used],
                utilisation=round(sum(x["busy"] for x in used) / (wall * len(used)), 3) if used and wall > 0 else None)


def evict(cache_dir, max_gb, keep=()):
    """Remove the least recently used shard libraries beyond max_gb."""
    root = os.path.join(cache_dir, "shards")
    if not os.path.isdir(root):
        return 0
    files = []
    for d, _, fs in os.walk(root):
        for f in fs:
            if f.endswith(".blend") and ".tmp" not in f:
                p = os.path.join(d, f)
                try:
                    st = os.stat(p)
                except OSError:
                    continue
                files.append((st.st_mtime, st.st_size, p))
    files.sort(reverse=True)
    total, n = 0, 0
    for _, size, p in files:
        total += size
        if total > max_gb * 1e9 and p not in keep:
            for q in (p, p[:-6] + ".json"):
                try:
                    os.remove(q)
                except OSError:
                    pass
            n += 1
    return n


def _match(name, pat):
    import fnmatch
    return fnmatch.fnmatchcase(name, pat)


def dynamic(assets, plan_rows, side, look):
    """Indices of the models the render process must hold as its own objects (see the module doc): bodies named by material_fx,
    by the look's target table (material / object entries) and by a light's "unblock" (shadow linking needs the shade's own objects),
    with every model that shares a look file and collection with one of them (the first of a collection gives the copies their
    objects)."""
    pats, everything = [], False
    for fx in look.get("material_fx") or []:
        if fx.get("body"):
            pats.append(fx["body"])
        else:
            everything = True
    for name, specs in (look.get("targets") or {}).items():
        for sp in (specs if isinstance(specs, list) else [specs]):
            if "light" in sp or "alias" in sp:
                continue
            if "material" in sp or "object" in sp:
                if sp.get("body"):
                    pats.append(sp["body"])
                else:
                    everything = True
    for L in look.get("lights") or []:           # a lamp's shade that must not block its own bulb (blender_worker build_look "unblock":
        for pat in ([L["unblock"]] if isinstance(L.get("unblock"), str) else (L.get("unblock") or [])):   # a shadow-linking blocker
            pats.append(pat)                     # collection of the shade's own objects; a linked model has none: in an S01 night render
                                                 # the bed head light's linked body shadowed its bulb, -0.13 % on every view)
    if everything:
        return set(range(len(assets))), "a material_fx or target entry without a body"
    dyn = set()
    for i, (a, q) in enumerate(zip(assets, plan_rows)):
        sd = side.get(q["sig"]) or {}
        if a.get("states") or q.get("states") or sd.get("vt") or sd.get("states") or any(_match(a["body"], p) for p in pats):
            dyn.add(i)
    keys = {plan_rows[i]["key"] for i in dyn}
    dyn |= {i for i, q in enumerate(plan_rows) if q["key"] in keys}
    return dyn, None

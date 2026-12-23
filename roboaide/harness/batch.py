"""Running a batch: every episode of a batch configuration (config.py), a few at a time, to the end.

    <runs_dir>/<batch name>/
        batch.json                      the frozen configuration (config.freeze)
        index.jsonl                     one line per finished episode: what it was, how it ended, the sealed file and its hash
        <task>__<robot>__<model>__NN/   an episode that is running or was interrupted (runner.py describes its files)
        <task>__<robot>__<model>__NN.tar   a finished episode, sealed into one file (records.seal)

Starting the same batch again continues it: sealed episodes are skipped, a finished but unsealed one is sealed, an interrupted one
resumes from the latest valid snapshot and action log, the rest are started. Nothing but `machine` may differ from what was frozen.

The model tools log in once per machine, in their own folders under the cache directory (machine.model_home: own), so a batch
neither reads nor writes the user's personal Claude Code or Codex history; `preflight` says how when the login is missing.
"""
import errno
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext

from .. import acceleration, paths
from .. import cores as cores_
from . import config, devices, fetch, records, runner
from .agent.util import sha_file

ROOT = runner.ROOT
INDEX = "index.jsonl"
HOME_VARS = dict(claude_code="CLAUDE_CONFIG_DIR", codex="CODEX_HOME")
LOGIN_CHECK = dict(claude_code=["auth", "status"], codex=["login", "status"])


def tool_home(cfg, harness):
    """The folder a model tool keeps its login and sessions in for this machine, or None for the user's own."""
    if cfg["machine"].get("model_home", "own") == "user":
        return None
    c = cfg["machine"]["cache_dir"]
    return os.path.join(c if os.path.isabs(c) else os.path.join(ROOT, c), "model_tools", harness)


LUMEN_GPU_GB = 8.0          # Per-worker Vulkan planning allowance, including readback and startup headroom.


def gpu_table():
    """{GPU index: (total GB, free GB)} from nvidia-smi, or {} when it cannot be asked."""
    try:
        txt = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.total,memory.free", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=15).stdout
        return {int(a): (float(b) / 1024.0, float(c) / 1024.0) for a, b, c in (line.split(",") for line in txt.strip().splitlines())}
    except Exception:                                           # no NVIDIA GPU or no nvidia-smi: nothing to check here
        return {}


DEPTH_THREADS = 4           # threads one episode may use for the rays of a depth picture


def depth_threads(cfg, cores=None):
    """Requested depth workers per new episode. Divide by configured parallelism, not pending work."""
    cores = int(cores or cores_.cores(quiet=True))
    return max(1, min(DEPTH_THREADS, cores // max(1, int(cfg["machine"]["parallel"]))))


def cpu_notes(cfg, cores=None):
    """Plan for new episodes, before the launcher skips sealed runs. Advisory only."""
    budget, why = (int(cores), "") if cores else cores_.choose()
    mach = cfg["machine"]
    slots = min(int(mach["parallel"]), len(config.episodes(cfg)))
    threads = int(mach["threads"])
    helpers = threads if threads > 1 else 0
    participants = slots * (1 + helpers)
    pool = f"{helpers} helpers plus the caller when pooled" if helpers else "caller only (no pool)"
    reason = f" ({why})" if why else ""
    notes = [f"CPU planning budget: {budget} core(s){reason}; not a process limit.",
             f"Up to {slots} concurrent episode(s). New episodes request up to {depth_threads(cfg, budget)} "
             "thread(s) per depth image.",
             f"MuJoCo per new episode (machine.threads={threads}): {pool}; "
             f"up to {participants} participants across all slots.",
             "Actual CPU use varies. Resumed episodes keep their recorded thread settings."]
    if threads > 1 and cfg["scene"] != "home":
        notes.append("Single-room scenes use the MuJoCo thread pool only with physics sleep enabled.")
    if participants > budget:
        notes.append("Warning: MuJoCo participants could exceed the planning budget. The launcher does not resize the pools.")
    return notes


def gpu_notes(cfg, table=None):
    """Lines for the plan: how much GPU memory the episodes that run side by side take for rendering on each GPU, and what is there.
    Budget LUMEN_GPU_GB per episode for its render process from its prewarm (while the opening plays) on. Nothing is refused
    here: a render process that does not get its memory ends its episode as a harness fault, which is not counted and can be
    resumed. `table`: as gpu_table() returns it (tests pass their own)."""
    mach, dev = cfg["machine"], cfg["dev"]
    if mach.get("render_device") == "cpu":
        return ["CPU-only diagnostic run."]
    if dev.get("images") in ("mujoco", "mujoco_proxy") or dev.get("robot") == config.STAND_IN:
        return []
    table = gpu_table() if table is None else table
    gpus = mach["gpu"] if isinstance(mach["gpu"], list) else [mach["gpu"]]
    slots = {}
    for slot in range(min(int(mach["parallel"]), len(config.episodes(cfg)))):
        slots[gpus[slot % len(gpus)]] = slots.get(gpus[slot % len(gpus)], 0) + 1
    notes = []
    for g, k in sorted(slots.items()):
        if g not in table:
            if table:
                notes.append(f"GPU {g}: not listed by nvidia-smi (it lists {sorted(table)})")
            continue
        total, free = table[g]
        per_worker = LUMEN_GPU_GB
        need = k * per_worker
        notes.append(f"GPU {g}: {k} episode(s) at a time take about {need:.0f} GB for rendering; it has {total:.0f} GB, {free:.0f} GB free now"
                     + (f". NOT ENOUGH: about {int(free // per_worker)} fit" if need > free else ""))
    return notes


def preflight(cfg):
    """[(what, problem)] for everything that would stop the batch before the first episode: a model tool that is not installed, does
    not run or is not logged in. Empty when the batch can start."""
    from .agent import model_tools

    problems = []
    for h in sorted({cfg["models"][m]["harness"] for m in cfg["select"]["models"]}):
        binary = cfg["machine"]["claude" if h == "claude_code" else "codex"]
        if shutil.which(binary) is None:
            problems.append((h, f"the command {binary!r} was not found (set machine.{'claude' if h == 'claude_code' else 'codex'})"))
            continue
        home = tool_home(cfg, h)
        # Login checks must see the same account and allowlisted environment as the actual CLI.
        env = model_tools.make({"kind": h}, home).environment()
        if home:
            os.makedirs(home, mode=0o700, exist_ok=True)
        try:                                                # does the command run at all (an npm install needs `node` on PATH)
            r = subprocess.run([binary, "--version"], env=env, capture_output=True, text=True, timeout=60)
            why = None if r.returncode == 0 else ((r.stderr or r.stdout).strip().splitlines() or ["no output"])[-1]
        except (OSError, subprocess.TimeoutExpired) as e:
            why = str(e) or type(e).__name__
        if why is not None:
            problems.append((h, f"the command {binary!r} does not run: {why}"))
            continue
        try:
            r = subprocess.run([binary] + LOGIN_CHECK[h], env=env, capture_output=True, text=True, timeout=60)
            ok = r.returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            ok = False
        if not ok:
            login = "auth login" if h == "claude_code" else "login"
            how = f"{HOME_VARS[h]}={home} {binary} {login}" if home else f"{binary} {login}"
            problems.append((h, f"not logged in. Log in once on this machine with:  {how}"))
    return problems


def probe_models(cfg, binaries=None):
    """One short real request for every model of the selection (agent/model_tools.probe): [(model key, result)]. A model name the
    login does not offer, or a tool that refuses our flags, shows here in seconds and not after the first room is built.
    binaries: {harness: command}, for tests."""
    from .agent import model_tools
    out = []
    for key in cfg["select"]["models"]:
        m = cfg["models"][key]
        h = m["harness"]
        binary = (binaries or {}).get(h) or cfg["machine"]["claude" if h == "claude_code" else "codex"]
        spec = dict(kind=h, model=m["model"], **({"effort": m["effort"]} if m.get("effort") else {}))
        out.append((key, model_tools.probe(spec, binary, home=tool_home(cfg, h))))
    return out


def _depth_preflight(cfg):
    mode = config.depth_archive(cfg)
    if mode == "quantized":
        try:
            import zstandard
            # Fail before a model probe, not when trying to seal an expensive run.
            zstandard.ZstdCompressor(level=3)
            zstandard.ZstdDecompressor()
        except (ImportError, AttributeError, OSError) as exc:
            raise config.ConfigError([("dev.depth_archive", "quantized requires zstandard")]) from exc
    return mode


def check_inputs(cfg):
    """Check the batch before asking any model tool to log in or make a request."""
    _depth_preflight(cfg)
    eps = config.episodes(cfg)
    if not eps:
        raise config.ConfigError([("select", "the selection contains no episodes")])
    if len({config.episode_name(ep) for ep in eps}) != len(eps):
        raise config.ConfigError([("select", "episodes must have distinct archive names")])
    from .task import DEVELOPMENT
    tasks = cfg["select"]["tasks"]
    problems = list(config.selection_problems(tasks, DEVELOPMENT.get(cfg["scene"], {}), cfg["formal"] or not cfg["dev"]))
    if problems:
        raise config.ConfigError(problems)
    if cfg["formal"]:
        paths.check_pack(strict=True)
    fetch.require_robot_sources(cfg["select"]["robots"])


def matches_episode(manifest, ep, model, task_id, task_hash):
    """Portable identity checks shared by resume and review, independent of the launch host."""
    agent = manifest.get("agents", {}).get("robot", {})
    return (manifest.get("run_id") == config.episode_name(ep)
            and manifest["task"]["id"] == task_id
            and manifest["task"].get("hashes", {}).get("task") == task_hash
            and manifest["scene"]["options"]["robot"] == ep["robot"]
            and manifest["randomization"]["episode"] == ep["episode"]
            and (agent.get("kind"), agent.get("model"), agent.get("effort"))
            == (model["harness"], model["model"], model.get("effort")))


def _check_owner(cfg, ep, tasks_root, source):
    """A matching path alone does not identify a resumed episode or an unindexed archive."""
    from .task import Task
    manifest = records.online_manifest(source) if os.path.isdir(source) else records.read_json_member(source, records.MANIFEST)
    if "debug" in manifest and records.debug_mode(manifest) != config.debug_mode(cfg):
        raise records.SealError(f"{source} has a different debug setting")
    if manifest.get("depth_archive", "raw") != config.depth_archive(cfg):
        raise records.SealError(f"{source} has a different depth_archive mode; start a new batch")
    if cfg.get("runtime") and manifest.get("runtime") != cfg["runtime"]:
        raise records.SealError(f"{source} has a different physics runtime")
    task = Task(os.path.join(tasks_root, ep["task"]))
    model = cfg["models"][ep["model"]]
    agent = manifest["agents"]["robot"]
    dev = cfg["dev"]
    budget = runner.episode_budget(dev.get("set"), {"time_s": float(dev["budget_h"]) * 3600} if "budget_h" in dev else {})
    if cfg["formal"] and manifest.get("asset_manifest_sha256") != paths.pack_release()["manifest_sha256"]:
        raise records.SealError(f"{source} does not identify the required asset pack")
    extra = {"robot": ep["robot"]}
    extra.update({k: dev[k] for k in ("images", "realtime") if k in dev})
    camera = runner._online_options(task, extra, formal=cfg["formal"])
    if (manifest["scene"]["options"].get("render_device") == "cpu") != (cfg["machine"].get("render_device") == "cpu"):
        raise records.SealError(f"{source} cannot switch between CPU and GPU rendering; start a new batch")
    if (not matches_episode(manifest, ep, model, task.id, task.hashes()["task"])
            or manifest["formal"] is not cfg["formal"]
            or manifest["code"]["tree_sha"] != (cfg.get("release") or runner.code_version()["tree_sha"])
            or manifest["config"]["overrides"] != dev.get("set", {})
            or manifest["budget"]["time_s"] != budget["time_s"]
            or manifest["tool_profile"] != (dev.get("profile") or task.public["tool_profile"])
            or manifest["task"].get("calibration") != task.calibration
            or manifest["scene"]["id"] != task.scene
            or manifest["scene"]["options"].get("images") != camera.get("images")
            or manifest["scene"]["options"].get("realtime") is not camera.get("realtime")
            or manifest["randomization"] != runner.realize(task, ep["episode"])):
        raise records.SealError(f"{source} does not belong to the selected episode")
    if os.path.isdir(source):
        spec = records.read_json_member(source, os.path.join(runner.WORKSPACE, "agent.json"))
        if spec != {k: agent[k] for k in ("kind", "model", "effort") if k in agent}:
            raise records.SealError(f"{source} has a different agent than its manifest")
    return task.id


def _index_line(cfg, ep, tasks_root, tar, previous=None):
    mode = config.depth_archive(cfg)
    if previous is not None and previous.get("depth_archive", "raw") != mode:
        raise records.SealError(f"{tar}: indexed depth_archive differs from the batch")
    size, digest = os.path.getsize(tar), sha_file(tar)
    if previous and (size != previous["bytes"] or digest != previous["sha256"]):
        raise records.SealError(f"{tar} differs from the indexed archive")
    task_id = _check_owner(cfg, ep, tasks_root, tar)
    # Validate receipts even on recovery after sealing, with or without a previous index line.
    if not records.check_depth_archive(tar, mode):
        raise records.SealError(f"{tar} failed depth archive verification")
    res = records.read_result(tar)
    g = records.outcome(res)
    if res["state"] != "finished" or g["task_id"] != task_id or g.get("review") != "video":
        raise records.SealError(f"{tar} has no finished result for this task")
    if previous is None or mode == "quantized":
        # A crash after sealing but before indexing leaves no outer checksum. Verify the embedded ones.
        for member in (records.MANIFEST, records.LOG, records.MOTION):
            with records._open_member(tar, member) as f:
                sha = hashlib.file_digest(f, "sha256").hexdigest()
                if res["files"][member] != dict(bytes=f.tell(), sha256=sha):
                    raise records.SealError(f"{tar} has a damaged {member}")
    row = dict(ep, name=config.episode_name(ep), state=res["state"], terminated=g["terminated"], review="video",
               efficiency=g["efficiency"], file=os.path.basename(tar), bytes=size, sha256=digest)
    from .task import DEVELOPMENT
    calibration = DEVELOPMENT.get(cfg["scene"], {}).get(ep["task"])
    if calibration:
        row["calibration"] = calibration
    if mode == "quantized":
        row["depth_archive"] = mode
    return row


def _existing_archive(cfg, ep, tasks_root, tar, previous=None):
    # A failure after sealing must not turn into a successful resume just because a tar exists.
    folder = os.path.splitext(tar)[0]
    mode = config.depth_archive(cfg)
    if os.path.lexists(folder) and (mode == "quantized" or records.minimal(records.read_json_member(tar, records.MANIFEST))):
        if os.path.islink(folder) or not os.path.isdir(folder) or not records.check_sealed(folder, tar, depth_archive=mode):
            raise records.SealError(f"{tar} differs from the original episode")
    if previous is None:
        # Only the crash-recovery path needs another timeline check. A fresh
        # recording has already been checked while compacting the journal.
        from . import review
        review.inspect(tar)
    return _index_line(cfg, ep, tasks_root, tar, previous)


def run_episode(cfg, ep, folder, tasks_root, binary=None, extra_env=None, launch=nullcontext, stop=None):
    """Bring one episode of the batch to its sealed file. Returns the index line, or None when it could not be finished this time
    (it stays in its folder and the next start of the batch resumes it)."""
    mode = _depth_preflight(cfg)
    name = config.episode_name(ep)
    d, tar = os.path.join(folder, name), os.path.join(folder, name + ".tar")
    if os.path.exists(tar):
        return _existing_archive(cfg, ep, tasks_root, tar)
    model, mach, dev = cfg["models"][ep["model"]], cfg["machine"], cfg["dev"]
    if not os.path.isdir(d):
        budget = dict(wall_cap_s=float(mach["wall_limit_h"]) * 3600.0, **({"time_s": float(dev["budget_h"]) * 3600.0} if "budget_h" in dev else {}))
        so = dict(robot=ep["robot"], threads=mach["threads"], depth_threads=depth_threads(cfg), render_device=mach["render_device"],
                  render_cache=os.path.join(ROOT, mach["render_cache"]) if mach["render_cache"] and not cfg["formal"] else None,
                  render_cache_gb=mach["render_cache_gb"],
                  **{k: dev[k] for k in ("images", "realtime") if k in dev})
        runner.prepare_run(os.path.join(tasks_root, ep["task"]), folder, episode=ep["episode"], run_id=name,
                           robot_agent=dict(kind=model["harness"], model=model["model"], **({"effort": model["effort"]} if model.get("effort") else {})),
                           scene_options=so, tool_profile=dev.get("profile"), overrides=dev.get("set"), budget=budget, formal=cfg["formal"], depth_archive=mode,
                           batch_run=True, debug_archive=config.debug_mode(cfg), engine=cfg.get("engine"))
    else:
        _check_owner(cfg, ep, tasks_root, d)
    if runner.state(d) != "finished":
        binary = binary or mach["claude" if model["harness"] == "claude_code" else "codex"]
        runner.run_model_tool(d, resume=runner.state(d) == "interrupted", max_resumes=mach["max_resumes"], resume_wait_s=tuple(mach["resume_wait_s"]),
                              binary=binary, home=tool_home(cfg, model["harness"]), extra_env=extra_env, launch=launch, stop=stop, batch_run=True)
        if runner.state(d) != "finished":
            return None
    records.finish(d)
    records.seal(d, tar, depth_archive=mode)
    if not records.check_sealed(d, tar, depth_archive=mode):
        os.unlink(tar)
        raise RuntimeError(f"{name}: the sealed file does not match the folder; the folder is kept")
    row = _index_line(cfg, ep, tasks_root, tar)
    # Ordinary observations remain available until the index is durable.
    if mode == "raw" and not records.minimal(records.online_manifest(d)):
        shutil.rmtree(d)
    return row


def _restore_index(cfg, tasks_root, folder, eps):
    """Reconstruct one row per verified archive. Only an incomplete trailing write may be ignored."""
    index = os.path.join(folder, INDEX)
    old, done = {}, {}
    pending_cleanup = []
    if os.path.exists(index):
        with open(index, "rb") as f:
            for number, line in enumerate(f, 1):
                try:
                    row = json.loads(line)
                except ValueError as exc:
                    if not line.endswith(b"\n"):
                        break
                    raise records.SealError(f"Invalid batch index line {number}") from exc
                if not isinstance(row, dict) or not isinstance(row.get("name"), str):
                    raise records.SealError(f"Invalid batch index line {number}")
                name = row["name"]
                if name in old and old[name] != row:
                    raise records.SealError(f"{name}: conflicting index rows")
                old[name] = row
    for ep in eps:
        name = config.episode_name(ep)
        tar = os.path.join(folder, name + ".tar")
        if not os.path.exists(tar):
            # Do not silently rerun an indexed episode or probe a model for a legacy directory.
            if name in old:
                raise records.SealError(f"{name}: missing indexed archive")
            original = os.path.join(folder, name)
            if os.path.isdir(original):
                _check_owner(cfg, ep, tasks_root, original)
        else:
            try:
                done[name] = _existing_archive(cfg, ep, tasks_root, tar, old.get(name))
                original = os.path.join(folder, name)
                if os.path.isdir(original) and records.online_manifest(original).get("retention") == "minimal-batch":
                    if records.read_json_member(tar, records.MANIFEST).get("retention") != "minimal-batch":
                        raise records.SealError("Archive retention policy mismatch")
                    pending_cleanup.append(original)
            except Exception as e:
                raise records.SealError(f"cannot resume {name}: {e}") from e
    if done or os.path.exists(index):
        tmp = index + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            for row in done.values():
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, index)
        _sync_directory(folder)
        for original in pending_cleanup:
            _retire(original)
    return done


def _retire(original):
    """After durable indexing, remove the live name before deleting any files."""
    folder = os.path.dirname(original)
    with tempfile.TemporaryDirectory(dir=folder, prefix=".retired-") as stage:
        os.rename(original, os.path.join(stage, "recording"))
        _sync_directory(folder)


def _sync_directory(folder):
    fd = os.open(folder, os.O_DIRECTORY | os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def run(cfg, tasks_root, binaries=None, say=print, before_start=None, *, launch=None):
    """Run or continue a batch, with one writer for the batch folder. Tests may substitute model tool commands via binaries.
    Returns {"folder", "episodes", "sealed", "open": [names not finished this time]}."""
    runtime = acceleration.configure(cfg.get("engine"))
    cfg = dict(cfg, engine=runtime["engine"], runtime=runtime)
    say(f"Using {runtime['engine']} physics with {runtime['dispatch']} device dispatch")
    check_inputs(cfg)
    folder = config.batch_dir(cfg, ROOT)
    os.makedirs(folder, exist_ok=True)
    fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as e:
            raise RuntimeError(f"another launcher is running this batch in {folder}") from e
        release = runner.code_version()["tree_sha"]
        eps = config.episodes(cfg)
        frozen = config.freeze(cfg, folder, release=release, check_only=True)
        done = _restore_index(frozen, tasks_root, folder, eps)
        if before_start and len(done) < len(eps):
            # A real model probe may incur cost. Check the selected renderer first.
            if any(cfg["dev"].get("images", "lumen" if e["robot"] != config.STAND_IN else None) == "lumen"
                   for e in eps if config.episode_name(e) not in done):
                from roboaide.render.lumen import installation
                installation()
            before_start(cfg)
        frozen = config.freeze(cfg, folder, release=release)
        _run_pending(frozen, tasks_root, folder, eps, done, binaries, say, launch=launch)
        missing = sorted(config.episode_name(e) for e in eps if config.episode_name(e) not in done)
        return dict(folder=folder, episodes=len(eps), sealed=len(done), open=missing)
    finally:
        os.close(fd)


class _BatchStop(threading.Event):
    """Order a batch abort and the final check immediately before Popen."""

    def __init__(self):
        super().__init__()
        self.spawn_lock = threading.Lock()

    def set(self):
        with self.spawn_lock:
            super().set()


def _spaced_launches(stop=None):
    """Throttle model starts, including retries. Do not serialize scene preparation or active episodes."""
    lock = threading.Lock()
    next_start = 0.

    @contextmanager
    def launch():
        nonlocal next_start
        with lock:
            if (delay := next_start - time.monotonic()) > 0:
                if stop is None:
                    time.sleep(delay)
                elif stop.wait(delay):
                    raise InterruptedError("Batch stopped before model launch")
            try:
                yield
            finally:
                next_start = time.monotonic() + 1.

    return launch


def _run_pending(cfg, tasks_root, folder, eps, done, binaries, say, *, launch=None):
    todo = [e for e in eps if config.episode_name(e) not in done]
    if not todo:
        return
    index_path = os.path.join(folder, INDEX)
    lock = threading.Lock()
    stopping = _BatchStop()
    if launch is None:
        launch = _spaced_launches(stopping)
    gpus = cfg["machine"]["gpu"] if isinstance(cfg["machine"]["gpu"], list) else [cfg["machine"]["gpu"]]
    visible = devices.visible_ids(os.getenv("CUDA_VISIBLE_DEVICES"))
    if cfg["machine"]["render_device"] == "cpu" or visible == []:
        gpus = [""]
    else:
        devices.check_assignment(visible, gpus)

    @contextmanager
    def guarded_launch():
        if stopping.is_set():
            raise InterruptedError("Batch stopped before model launch")
        with launch():
            if stopping.is_set():
                raise InterruptedError("Batch stopped before model launch")
            yield

    def worker(slot):
        try:
            dispatch(slot)
        except BaseException:
            stopping.set()
            raise

    def dispatch(slot):
        while True:
            with lock:
                if stopping.is_set() or not todo:
                    return
                ep = todo.pop(0)
            name = config.episode_name(ep)
            t0 = time.time()
            say(f"{name}: preparing scene and cameras")
            defer_cleanup = not os.path.lexists(os.path.join(folder, name + ".tar"))
            try:
                env = dict(CUDA_VISIBLE_DEVICES=str(gpus[slot % len(gpus)]))
                if libraries:
                    env[runner.BATCH_LIBRARIES] = libraries
                row = run_episode(cfg, ep, folder, tasks_root, binary=(binaries or {}).get(cfg["models"][ep["model"]]["harness"]),
                                  extra_env=env, launch=guarded_launch, stop=stopping)
            except Exception as e:                              # one episode's failure must not stop the batch
                if isinstance(e, OSError) and e.errno in (errno.ENOSPC, errno.EDQUOT, errno.EROFS):
                    raise
                row = None
                say(f"{name}: {type(e).__name__}: {e}")
            with lock:
                if row is None:
                    say(f"{name}: not finished (left in its folder; start the batch again to resume it)")
                else:
                    try:
                        with open(index_path, "a", encoding="utf-8") as f:
                            f.write(json.dumps(row, ensure_ascii=False) + "\n")
                            f.flush()
                            os.fsync(f.fileno())
                    except OSError:
                        todo.clear()  # do not launch more episodes on a full disk
                        raise
                    original = os.path.join(folder, name)
                    if defer_cleanup and os.path.isdir(original) and (row.get("depth_archive") == "quantized"
                            or records.online_manifest(original).get("retention") == "minimal-batch"):
                        _sync_directory(folder)
                        _retire(original)
                    done[name] = row
                    status = "recorded"
                    say(f"{name}: {len(done)}/{len(eps)} {status}, termination={row['terminated']}  {round(time.time() - t0)} s  {row['bytes'] // 1024} KB")

    # Propagate unexpected worker failures, including errors writing the index, to the caller.
    workers = min(len(todo), cfg["machine"]["parallel"])
    # Keep prepared Unreal assets across workers of this invocation only.
    # The pool must join before the temporary directory is removed.
    share = (len(todo) > 1 and not cfg["formal"] and not cfg["machine"]["render_cache"]
             and cfg["dev"].get("images", "lumen") == "lumen")
    scratch = tempfile.TemporaryDirectory(prefix="roboaide-libraries-") if share else nullcontext()
    with scratch as libraries, ThreadPoolExecutor(workers) as pool:
        try:
            list(pool.map(worker, range(workers)))
        except BaseException:
            # ThreadPoolExecutor waits for active workers even on KeyboardInterrupt.
            stopping.set()
            raise

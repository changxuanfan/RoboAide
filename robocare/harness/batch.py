"""Schedule a frozen selection and resume interrupted episodes.

Each batch holds batch.json, an index of sealed archives and one working folder
per active episode. On resume, validate the index, seal completed folders and
recover unfinished episodes before scheduling new work. See docs/recordings.md.
"""

import errno
import fcntl
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass

from .. import acceleration, paths
from .. import cores as cores_
from ..render import GPU_GATE, _request_lumen_rt
from . import config, devices, fetch, records, runner
from .agent.serialization import sha_file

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


LUMEN_GPU_GB = 8.0  # Per-worker Vulkan planning allowance, including readback and startup headroom.
LUMEN_PAIR_GIB = 14.75  # Two hardware Lumen workers with staggered warmup.


def lumen_capacity(free, *, hardware):
    """Only the measured hardware pair may share part of the startup allowance."""
    slots = int(free // LUMEN_GPU_GB)
    return 2 if hardware and slots == 1 and free >= LUMEN_PAIR_GIB else slots


def _needs_pair_allowance(gpu, free):
    # Only probe the adapter when that changes the number of usable slots.
    return LUMEN_PAIR_GIB <= free < 2 * LUMEN_GPU_GB and _request_lumen_rt(str(gpu))


def gpu_table():
    """{GPU index: (total GiB, free GiB)} from nvidia-smi, or {} when it cannot be asked."""
    try:
        txt = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.total,memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=15,
        ).stdout
        return {
            int(a): (float(b) / 1024.0, float(c) / 1024.0)
            for a, b, c in (line.split(",") for line in txt.strip().splitlines())
        }
    except Exception:  # no NVIDIA GPU or no nvidia-smi: nothing to check here
        return {}


DEPTH_THREADS = 4  # threads one episode may use for the rays of a depth picture


def depth_threads(cfg, cores=None):
    """Requested depth workers per new episode. Divide by configured parallelism, not pending work."""
    cores = int(cores or cores_.cores(quiet=True))
    return max(1, min(DEPTH_THREADS, cores // max(1, int(cfg["machine"]["parallel"]))))


def cpu_notes(cfg, cores=None):
    """Plan for new episodes, before the launcher skips sealed runs. Advisory only."""
    budget, why = (int(cores), "") if cores else cores_.choose()
    mach = cfg["machine"]
    slots = min(int(mach["parallel"]), len(config.episodes(cfg)))
    threads = acceleration.auto_threads(slots) if mach["threads"] == "auto" else int(mach["threads"])
    helpers = acceleration.pool_helpers(threads)
    participants = slots * (1 + helpers)
    pool = f"{helpers} helpers plus the caller when pooled" if helpers else "caller only (no pool)"
    reason = f" ({why})" if why else ""
    notes = [
        f"CPU planning budget: {budget} core(s){reason}; not a process limit.",
        f"Up to {slots} concurrent episode(s). New episodes request up to {depth_threads(cfg, budget)} "
        "thread(s) per depth image.",
        f"MuJoCo per new episode (machine.threads={threads}): {pool}; "
        f"up to {participants} participants across all slots.",
        "Actual CPU use varies. Resumed episodes keep their recorded thread settings.",
    ]
    if threads > 1 and cfg["scene"] != "home":
        notes.append("Single-room scenes use the MuJoCo thread pool only with physics sleep enabled.")
    if participants > budget:
        notes.append(
            "Warning: MuJoCo participants could exceed the planning budget. The launcher does not resize the pools."
        )
    return notes


def lumen_cards(threads, jobs, requested, *, action, allowed):
    """Map slots to physical GPUs, respecting the host mask and per-card free memory."""
    table = gpu_table()
    if requested == "auto":
        requested = None
    if isinstance(requested, int):
        requested = [requested]
    if requested:
        devices.check_assignment(allowed, requested)
        if table and any(i not in table for i in requested):
            raise ValueError("Unknown GPU index in machine.gpu")
        allowed = requested
    usable = [i for i in table if allowed is None or i in allowed]
    if requested:
        usable = [i for i in requested if i in table]
    else:
        usable.sort(key=lambda i: -table[i][1])
    if not usable and action == "plan":
        # Planning is also available on hosts without a local editor or GPU.
        jobs = 1 if jobs == "auto" else int(jobs)
        if jobs > cores_.usable_cores():
            raise ValueError("More workers than usable CPUs.")
        if jobs < 1:
            raise ValueError("Choose a positive number of workers.")
        cards = [allowed[i % len(allowed)] for i in range(jobs)] if allowed else list(range(jobs))
        return cards
    if not usable:
        raise ValueError("Unreal requires Vulkan and a visible NVIDIA GPU on this platform.")
    if jobs == "auto":
        usable = list(dict.fromkeys(usable))
    available = [i for i in usable if table[i][1] >= LUMEN_GPU_GB]
    if not available:
        raise ValueError("No visible GPU has the estimated free memory for Lumen.")
    if requested and len(available) < (len(usable) if jobs == "auto" else min(len(usable), int(jobs))):
        raise ValueError("Not enough GPU memory for the requested allocation")
    cards = available
    per_worker = acceleration.SUITE_THREADS if threads == "auto" else threads
    cap = cores_.parallel_limit(per_worker)
    jobs = min(cap, len(cards)) if jobs == "auto" else int(jobs)
    # Share only on explicit request. Give every usable card one job before
    # adding another, taking other users' allocations into account.
    unique = list(dict.fromkeys(cards))
    if jobs > len(unique) or len(cards) > len(unique):
        capacity = {g: lumen_capacity(table[g][1], hardware=_needs_pair_allowance(g, table[g][1])) for g in unique}
        if jobs > len(cards) and action in ("plan", "check", "run", "resume"):
            cards = [g for level in range(max(capacity.values())) for g in unique if capacity[g] > level]
        if any(cards[:jobs].count(g) > capacity[g] for g in unique):
            raise ValueError("Not enough GPU memory for the requested allocation")
    if not 1 <= jobs <= len(cards):
        raise ValueError(f"Only {len(cards)} workers fit the current GPU plan. Reduce --jobs or free GPU memory.")
    return cards[:jobs]


def gpu_notes(cfg, table=None):
    """Report per-card headroom after placement. Free memory can change before startup."""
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
        hardware = k > 1 and _needs_pair_allowance(g, free)
        need = LUMEN_PAIR_GIB if hardware and k == 2 else k * LUMEN_GPU_GB
        notes.append(
            f"GPU {g}: {k} episode(s) at a time need about {need:g} GiB for rendering. "
            f"Total {total:.2f} GiB, free {free:.2f} GiB"
            + (f". NOT ENOUGH: about {lumen_capacity(free, hardware=hardware)} fit" if need > free else "")
        )
    return notes


def _check_client(binary, env, efforts):
    # Claude may ignore an unknown effort, print a warning, then exit successfully.
    for effort in sorted(efforts) or [None]:
        flags = ["--effort", effort] if effort else []
        result = subprocess.run([binary, *flags, "--version"], env=env, capture_output=True, text=True, timeout=60)
        if result.returncode:
            detail = ((result.stderr or result.stdout).strip().splitlines() or ["no output"])[-1]
            raise RuntimeError(f"the command {binary!r} does not run: {detail}")
        if effort and "--effort" in result.stderr:
            raise RuntimeError(f"{binary!r} warned about --effort {effort!r}. Check the supported levels with --help.")


def preflight(cfg):
    """[(what, problem)] for everything that would stop the batch before the first episode: a model tool that is not installed, does
    not run or is not logged in. Empty when the batch can start."""
    from .agent import model_tools

    problems = []
    for h in sorted({cfg["models"][m]["harness"] for m in cfg["select"]["models"]}):
        binary = cfg["machine"]["claude" if h == "claude_code" else "codex"]
        if shutil.which(binary) is None:
            problems.append(
                (h, f"the command {binary!r} was not found (set machine.{'claude' if h == 'claude_code' else 'codex'})")
            )
            continue
        home = tool_home(cfg, h)
        # Login checks must see the same account and allowlisted environment as the actual CLI.
        env = model_tools.make({"kind": h}, home).environment()
        if home:
            os.makedirs(home, mode=0o700, exist_ok=True)
        efforts = set()
        if h == "claude_code":
            models = (cfg["models"][key] for key in cfg["select"]["models"])
            efforts = {m["effort"] for m in models if m["harness"] == h and m.get("effort")}
        try:
            _check_client(binary, env, efforts)
        except (OSError, subprocess.TimeoutExpired, RuntimeError) as e:
            problems.append((h, str(e) or type(e).__name__))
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


def _model_spec(model):
    return dict(
        kind=model["harness"],
        model=model["model"],
        **{k: model[k] for k in ("effort", "context_profile") if model.get(k)},
    )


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
        spec = _model_spec(m)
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
    problems = list(
        config.selection_problems(tasks, DEVELOPMENT.get(cfg["scene"], {}), cfg["formal"] or not cfg["dev"])
    )
    if problems:
        raise config.ConfigError(problems)
    if cfg["formal"]:
        paths.check_pack(strict=True)
    fetch.require_robot_sources(cfg["select"]["robots"])


def matches_episode(manifest, ep, model, task_id, task_hash):
    """Portable identity checks shared by resume and review, independent of the launch host."""
    agent = manifest.get("agents", {}).get("robot", {})
    return (
        manifest.get("run_id") == config.episode_name(ep)
        and manifest["task"]["id"] == task_id
        and manifest["task"].get("hashes", {}).get("task") == task_hash
        and manifest["scene"]["options"]["robot"] == ep["robot"]
        and manifest["randomization"]["episode"] == ep["episode"]
        and agent.get("context_profile") == model.get("context_profile")
        and (agent.get("kind"), agent.get("model"), agent.get("effort"))
        == (model["harness"], model["model"], model.get("effort"))
    )


def check_owner(cfg, ep, tasks_root, source):
    """A matching path alone does not identify a resumed episode or an unindexed archive."""
    from .task import Task

    manifest = (
        records.online_manifest(source) if os.path.isdir(source) else records.read_json_member(source, records.MANIFEST)
    )
    if "debug" in manifest and records.debug_mode(manifest) != config.debug_mode(cfg):
        raise records.SealError(f"{source} has a different debug setting")
    if manifest.get("depth_archive", "raw") != config.depth_archive(cfg):
        raise records.SealError(f"{source} has a different depth_archive mode; start a new batch")
    if cfg.get("runtime") and manifest.get("runtime") != cfg["runtime"]:
        raise records.SealError(f"{source} has a different physics runtime")
    task = Task(os.path.join(tasks_root, ep["task"]))
    model = cfg["models"][ep["model"]]
    dev = cfg["dev"]
    if cfg["formal"] and manifest.get("asset_manifest_sha256") != paths.pack_release()["manifest_sha256"]:
        raise records.SealError(f"{source} does not identify the required asset pack")
    extra = {"robot": ep["robot"]}
    extra.update({k: dev[k] for k in ("images", "realtime", "step_wall_us", "full_home") if k in dev})
    camera = runner._online_options(task, extra, formal=cfg["formal"])
    if (manifest["scene"]["options"].get("render_device") == "cpu") != (cfg["machine"].get("render_device") == "cpu"):
        raise records.SealError(f"{source} cannot switch between CPU and GPU rendering; start a new batch")
    if (
        not matches_episode(manifest, ep, model, task.id, task.hashes()["task"])
        or manifest["formal"] is not cfg["formal"]
        or manifest["code"]["tree_sha"] != (cfg.get("release") or runner.code_version()["tree_sha"])
        or manifest["config"]["overrides"] != dev.get("set", {})
        or manifest.get("timeout_s") != cfg["timeout_s"]
        or manifest["tool_profile"] != (dev.get("profile") or task.public["tool_profile"])
        or manifest["task"].get("calibration") != task.calibration
        or manifest["scene"]["id"] != task.scene
        or manifest["scene"]["options"].get("images") != camera.get("images")
        or manifest["scene"]["options"].get("realtime") is not camera.get("realtime")
        or manifest["scene"]["options"].get("full_home") != camera.get("full_home")
        or manifest["scene"]["options"].get("step_wall_us") != camera.get("step_wall_us")
        or manifest["randomization"] != runner.realize(task, ep["episode"])
    ):
        raise records.SealError(f"{source} does not belong to the selected episode")
    return task.id


def _index_line(cfg, ep, tasks_root, tar, previous=None):
    mode = config.depth_archive(cfg)
    if previous is not None and previous.get("depth_archive", "raw") != mode:
        raise records.SealError(f"{tar}: indexed depth_archive differs from the batch")
    size, digest = os.path.getsize(tar), sha_file(tar)
    if previous and (size != previous["bytes"] or digest != previous["sha256"]):
        raise records.SealError(f"{tar} differs from the indexed archive")
    task_id = check_owner(cfg, ep, tasks_root, tar)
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
    row = dict(
        ep,
        name=config.episode_name(ep),
        state=res["state"],
        terminated=g["terminated"],
        review="video",
        efficiency=g["efficiency"],
        file=os.path.basename(tar),
        bytes=size,
        sha256=digest,
    )
    from .task import DEVELOPMENT

    calibration = DEVELOPMENT.get(cfg["scene"], {}).get(ep["task"])
    if calibration:
        row["calibration"] = calibration
    if mode == "quantized":
        row["depth_archive"] = mode
    return row


def _published_file(path):
    """A broken or linked recording must never be treated as a pending episode."""
    if not os.path.lexists(path):
        return False
    if os.path.islink(path) or not os.path.isfile(path):
        raise records.SealError(f"Expected a regular batch file: {path}")
    return True


def _existing_archive(cfg, ep, tasks_root, tar, previous=None):
    # A failure after sealing must not turn into a successful resume just because a tar exists.
    folder = os.path.splitext(tar)[0]
    mode = config.depth_archive(cfg)
    if os.path.lexists(folder) and (
        mode == "quantized" or records.minimal(records.read_json_member(tar, records.MANIFEST))
    ):
        if (
            os.path.islink(folder)
            or not os.path.isdir(folder)
            or not records.check_sealed(folder, tar, depth_archive=mode)
        ):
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
    if _published_file(tar):
        return _existing_archive(cfg, ep, tasks_root, tar)
    model, mach, dev = cfg["models"][ep["model"]], cfg["machine"], cfg["dev"]
    if not os.path.isdir(d):
        so = dict(
            robot=ep["robot"],
            threads=mach["threads"],
            depth_threads=depth_threads(cfg),
            render_device=mach["render_device"],
            render_cache=os.path.join(ROOT, mach["render_cache"])
            if mach["render_cache"] and not cfg["formal"]
            else None,
            render_cache_gb=mach["render_cache_gb"],
            **{k: dev[k] for k in ("images", "realtime", "step_wall_us", "full_home") if k in dev},
        )
        runner.prepare_run(
            os.path.join(tasks_root, ep["task"]),
            folder,
            episode=ep["episode"],
            run_id=name,
            robot_agent=_model_spec(model),
            scene_options=so,
            tool_profile=dev.get("profile"),
            overrides=dev.get("set"),
            timeout_s=cfg["timeout_s"],
            formal=cfg["formal"],
            depth_archive=mode,
            batch_run=True,
            debug_archive=config.debug_mode(cfg),
            engine=cfg.get("engine"),
        )
    else:
        check_owner(cfg, ep, tasks_root, d)
    if runner.state(d) != "finished":
        binary = binary or mach["claude" if model["harness"] == "claude_code" else "codex"]
        runner.run_model_tool(
            d,
            resume=runner.state(d) == "interrupted",
            max_resumes=mach["max_resumes"],
            resume_wait_s=tuple(mach["resume_wait_s"]),
            binary=binary,
            home=tool_home(cfg, model["harness"]),
            extra_env=extra_env,
            launch=launch,
            stop=stop,
            batch_run=True,
        )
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


def _index_rows(index, expected, mode):
    """Read complete rows. Only resume may recover an interrupted append."""
    rows = {}
    with open(index, "rb") as stream:
        for number, line in enumerate(stream, 1):
            complete = line.endswith(b"\n")
            if not complete and mode != "resume":
                message = f"Incomplete index line in {index}. Resume to repair."
                if mode == "review":
                    raise records.SealError(message)
                print(message)
                break
            try:
                row = json.loads(line)
            except ValueError as exc:
                if not complete:
                    break
                raise records.SealError(f"Invalid batch index line {number}") from exc
            if not isinstance(row, dict) or not isinstance(row.get("name"), str):
                raise records.SealError(f"Invalid batch index line {number}")
            name = row["name"]
            if (
                name not in expected
                or row.get("file") != name + ".tar"
                or any(row.get(key) != value for key, value in expected[name].items())
            ):
                raise records.SealError(f"Index identity mismatch in batch index line {number}")
            if name in rows:
                if rows[name] != row:
                    raise records.SealError(f"{name}: conflicting index rows")
                if mode != "resume":
                    raise records.SealError(f"{name}: duplicate index row. Resume to repair.")
            rows[name] = row
    return rows


def check_index(folder, eps, *, mode="resume"):
    """Check the same archive identities before resume, status and review."""
    if mode not in ("resume", "status", "review"):
        raise ValueError(f"Unknown index mode: {mode}")
    index = os.path.join(folder, INDEX)
    expected = {config.episode_name(ep): ep for ep in eps}
    rows = _index_rows(index, expected, mode) if _published_file(index) else {}
    for name in expected:
        path = os.path.join(folder, name + ".tar")
        present = _published_file(path)
        if name not in rows:
            # A crash can leave a sealed tar without a row. Resume verifies and indexes it.
            if present and mode == "review":
                raise records.SealError(f"{name}: unindexed archive. Resume to repair.")
            continue
        if not present:
            raise records.SealError(f"{name}: missing indexed archive")
        row = rows[name]
        if (
            row.get("state") != "finished"
            or type(row.get("bytes")) is not int
            or row["bytes"] != os.path.getsize(path)
            or not isinstance(row.get("sha256"), str)
            or not re.fullmatch("[0-9a-f]{64}", row["sha256"])
        ):
            raise records.SealError(f"Invalid archive metadata for {path}")
    return rows


def _restore_index(cfg, tasks_root, folder, eps):
    """Reconstruct one row per verified archive. Only an incomplete trailing write may be ignored."""
    index = os.path.join(folder, INDEX)
    old = check_index(folder, eps)
    done = {}
    pending_cleanup = []
    for ep in eps:
        name = config.episode_name(ep)
        tar = os.path.join(folder, name + ".tar")
        if name not in old and not _published_file(tar):
            original = os.path.join(folder, name)
            if os.path.isdir(original):
                check_owner(cfg, ep, tasks_root, original)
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
        with tempfile.TemporaryDirectory(dir=folder, prefix=".index-") as stage:
            tmp = os.path.join(stage, INDEX)
            with open(tmp, "x", encoding="utf-8") as f:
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


@dataclass
class _Batch:
    cfg: dict
    tasks_root: str
    folder: str
    episodes: list
    done: dict

    def result(self):
        missing = sorted(config.episode_name(e) for e in self.episodes if config.episode_name(e) not in self.done)
        return dict(folder=self.folder, episodes=len(self.episodes), sealed=len(self.done), open=missing)


def run(cfg, tasks_root, binaries=None, say=print, before_start=None, *, launch=None):
    """Run or resume a single batch with an exclusive archive writer."""
    return run_group([(cfg, tasks_root)], binaries, say, before_start, launch=launch)[0]


def check_queue_resources(queues, *, auto=False):
    """Check the worst simultaneous set, including threads frozen by interrupted episodes."""
    requests = []
    slots = 0
    for cfg, folder, episodes in queues:
        machine = cfg["machine"]
        slots = max(slots, machine["parallel"])
        for ep in episodes:
            path = os.path.join(folder, config.episode_name(ep))
            if _published_file(path + ".tar") or os.path.isfile(os.path.join(path, records.RESULT)):
                continue
            threads = machine["threads"]
            if os.path.isfile(os.path.join(path, records.MANIFEST)):
                options = records.online_manifest(path)["scene"].get("options", {})
                threads = options.get("threads", threads)
                acceleration.pool_helpers(threads)
            requests.append(threads)
    simultaneous = sorted(requests, reverse=True)[:slots]
    usable = cores_.usable_cores()
    if auto:
        # Any pending episode may be the next to fill a free slot.
        while len(simultaneous) > 1 and sum(simultaneous) > usable:
            simultaneous.pop()
            slots = len(simultaneous)
    if sum(simultaneous) > usable:
        raise ValueError(
            f"Pending episodes need up to {sum(simultaneous)} physics threads "
            f"on {usable} usable logical CPUs, including saved settings. Reduce parallel or move the batch."
        )
    return slots


def run_group(groups, binaries=None, say=print, before_start=None, *, launch=None):
    """Share slots across scenes while retaining separate locks, ledgers and recovery state."""
    groups = list(groups)
    check_queue_resources((cfg, config.batch_dir(cfg, ROOT), config.episodes(cfg)) for cfg, _ in groups)
    with ExitStack() as stack:
        batches = [stack.enter_context(_open_batch(cfg, root, say, before_start)) for cfg, root in groups]
        if not batches:
            return []
        first = batches[0].cfg
        if any(b.cfg["machine"] != first["machine"] or b.cfg["engine"] != first["engine"] for b in batches):
            raise ValueError("Use the same machine and engine across a shared queue")
        # Recheck with the batch locks held in case another launcher just exited.
        check_queue_resources((b.cfg, b.folder, b.episodes) for b in batches)
        _dispatch(batches, binaries, say, launch=launch)
        return [b.result() for b in batches]


def check_frozen(cfg, folder, runtime):
    """Compare the effective physics runtime and release without starting a segment."""
    effective = dict(cfg, engine=runtime["engine"], runtime=runtime)
    return config.freeze(effective, folder, release=runner.code_version()["tree_sha"], check_only=True)


@contextmanager
def _open_batch(cfg, tasks_root, say, before_start):
    runtime = acceleration.configure(cfg.get("engine"))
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
        eps = config.episodes(cfg)
        frozen = check_frozen(cfg, folder, runtime)
        done = _restore_index(frozen, tasks_root, folder, eps)
        if before_start and len(done) < len(eps):
            # A real model probe may incur cost. Check the selected renderer first.
            if any(
                cfg["dev"].get("images", "lumen" if e["robot"] != config.STAND_IN else None) == "lumen"
                for e in eps
                if config.episode_name(e) not in done
            ):
                from robocare.render.lumen import installation

                installation()
            before_start(frozen)
        frozen = config.freeze(frozen, folder, release=frozen["release"])
        yield _Batch(frozen, tasks_root, folder, eps, done)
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
    next_start = 0.0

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
                next_start = time.monotonic() + 1.0

    return launch


@contextmanager
def _starting_workers():
    """Defer the default Ctrl+C handler across pool submission and result locks.

    A worker can already be running while the launcher is still waiting
    for Thread.start. Interrupting that wait can leave the pool unable to
    join the worker. A mid-acquire interrupt in Future.result can also
    strand its lock. Preserve custom handlers and child signal masks.
    """
    if (
        threading.current_thread() is not threading.main_thread()
        or signal.getsignal(signal.SIGINT) is not signal.default_int_handler
    ):
        yield lambda: False
        return

    interrupted = False

    def defer(signum, frame):
        nonlocal interrupted
        interrupted = True

    signal.signal(signal.SIGINT, defer)
    try:
        yield lambda: interrupted
    finally:
        signal.signal(signal.SIGINT, signal.default_int_handler)
    if interrupted:
        raise KeyboardInterrupt


def _run_pending(cfg, tasks_root, folder, eps, done, binaries, say, *, launch=None):
    _dispatch([_Batch(cfg, tasks_root, folder, eps, done)], binaries, say, launch=launch)


def _dispatch(batches, binaries, say, *, launch=None):
    todo = [(b, ep) for b in batches for ep in b.episodes if config.episode_name(ep) not in b.done]
    if not todo:
        return
    cfg = batches[0].cfg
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
        if stopping.is_set() or interrupted():
            raise InterruptedError("Batch stopped before model launch")
        with launch():
            if stopping.is_set() or interrupted():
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
                if stopping.is_set() or interrupted() or not todo:
                    return
                owner, ep = todo.pop(0)
            cfg, tasks_root, folder = owner.cfg, owner.tasks_root, owner.folder
            eps, done = owner.episodes, owner.done
            index_path = os.path.join(folder, INDEX)
            name = config.episode_name(ep)
            t0 = time.time()
            say(f"{name}: preparing scene and cameras")
            defer_cleanup = not os.path.lexists(os.path.join(folder, name + ".tar"))
            try:
                gpu = assignment[slot]
                env = dict(
                    CUDA_VISIBLE_DEVICES=str(gpu),
                    ROBOCARE_CORES=str(max(1, cores_.cores(quiet=True) // workers)),
                )
                if gpu in shared_gpus:
                    env[GPU_GATE] = os.path.join(gates, str(gpu))
                if libraries:
                    env[runner.BATCH_LIBRARIES] = libraries
                row = run_episode(
                    cfg,
                    ep,
                    folder,
                    tasks_root,
                    binary=(binaries or {}).get(cfg["models"][ep["model"]]["harness"]),
                    extra_env=env,
                    launch=guarded_launch,
                    stop=stopping,
                )
            except Exception as e:  # one episode's failure must not stop the batch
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
                    if (
                        defer_cleanup
                        and os.path.isdir(original)
                        and (
                            row.get("depth_archive") == "quantized"
                            or records.online_manifest(original).get("retention") == "minimal-batch"
                        )
                    ):
                        _sync_directory(folder)
                        _retire(original)
                    done[name] = row
                    status = "recorded"
                    say(
                        f"{name}: {len(done)}/{len(eps)} {status}, termination={row['terminated']}  {round(time.time() - t0)} s  {row['bytes'] // 1024} KB"
                    )

    # Propagate unexpected worker failures, including errors writing the index, to the caller.
    workers = min(len(todo), cfg["machine"]["parallel"])
    assignment = [gpus[i % len(gpus)] for i in range(workers)]
    shared_gpus = {g for g in set(assignment) if g != "" and assignment.count(g) > 1}
    # Keep prepared Unreal assets across workers of this invocation only.
    # The pool must join before the temporary directory is removed.
    share = (
        len(todo) > 1
        and not cfg["formal"]
        and not cfg["machine"]["render_cache"]
        and cfg["dev"].get("images", "lumen") == "lumen"
    )
    scratch = tempfile.TemporaryDirectory(prefix="robocare-libraries-") if share else nullcontext()
    warmups = tempfile.TemporaryDirectory(prefix="robocare-warmup-") if shared_gpus else nullcontext()
    with scratch as libraries, warmups as gates, ThreadPoolExecutor(workers) as pool:
        try:
            pending = []
            with _starting_workers() as interrupted:
                for slot in range(workers):
                    if interrupted():
                        break
                    pending.append(pool.submit(worker, slot))
                # SIGINT can reach a helper. Wake the main thread periodically
                # to run the Python handler. Each worker refills its own slot.
                while pending and not interrupted():
                    finished, pending = wait(pending, timeout=0.05)
                    for future in finished:
                        future.result()
        except BaseException:
            stopping.set()
            raise

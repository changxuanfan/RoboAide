"""Runs episodes: makes the episode folder and its manifest, probes the isolation boundary, starts the simulation process and the agent
process, resumes, replays. The one place that knows both where a task's private files are and how an agent is started.

An episode folder while it runs (records.py describes the formats):
    manifest.json     written once: the task and its hashes, the scene options, the code version, the model, the seed and what was
                      randomised, the tool profile, constant overrides, the isolation mode
    log.jsonl         every tool call with its result, events, images taken, what the room shows, probes, resumes
    motion.bin        the motion of everything, a few frames per simulated second
    resume.bin        one temporary recovery state shared by Production and Debug
    result.json       production recording receipt or Debug grade
    process.log       stderr of the processes; folded into the log when a process has exited
    workspace/        the robot agent's own folder (the only place it can write)
"""
import hashlib
import os
import platform
import random
import socket
import subprocess
import sys
import time

from roboaide import acceleration, paths

from . import RPC_VERSION, VERSION, evidence, fetch, records, rules
from .agent import jail
from .agent.util import canon, read_json, sha, sha_file, write_json
from .episode import WORKSPACE

ROOT = jail.ROOT
CODE_DIRS = ("roboaide", "benchmark")          # the engine and the scenes: every .py file under them goes into the code version
CODE_FILES = ("benchmark/scenes.yaml",)


def code_version():
    """The code version: a hash of every .py file under these packages."""
    files = {}
    for d in CODE_DIRS:
        for dp, dirs, names in os.walk(os.path.join(ROOT, d)):
            dirs[:] = sorted(x for x in dirs if x != "__pycache__")
            for n in sorted(names):
                if n.endswith(".py"):
                    p = os.path.join(dp, n)
                    files[os.path.relpath(p, ROOT)] = sha_file(p)
    for f in CODE_FILES:
        if os.path.exists(os.path.join(ROOT, f)):
            files[f] = sha_file(os.path.join(ROOT, f))
    native = acceleration.current()
    if native is not None:
        files["device_dispatch"] = sha_file(native.__file__)
    from .agent.util import PUBLIC_MD
    files[os.path.relpath(PUBLIC_MD, ROOT)] = sha_file(PUBLIC_MD)      # the texts the model is given are part of the code version
    git = None
    try:
        r = subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5)
        git = r.stdout.strip() if r.returncode == 0 else None
    except Exception:
        pass
    return dict(tree_sha=sha(canon(files)), n_files=len(files), git=git, bench_version=VERSION, rpc_version=RPC_VERSION)


# Public opening seeds are immutable. These four tasks were renamed after release;
# preserve the original hash inputs for the draw only, never for paths or run identity.
_SEED_IDS = {
    "s03-d03-20": "s03-file-parcel-notice",
    "s05-d05-16": "s05-find-helicopter",
    "s06-d06-22": "s06-pass-the-pacifier",
    "home-x03-01": "home-clear-trolley-and-park",
}


def _opening_seed(task_id, base_seed, episode):
    key = _SEED_IDS.get(task_id, task_id)
    return int(sha(f"{base_seed}:{key}:{episode}")[:12], 16)


def realize(task, episode):
    """The randomization actually drawn for this episode. Determined only by (base seed, task, episode number); the result goes into the manifest."""
    rd = task.rand
    seed = _opening_seed(task.id, rd["base_seed"], episode)
    rng = random.Random(seed)
    out = dict(seed=seed, episode=episode, persona=rules.persona_spec(task.role), placements={}, distractors={}, jitter=None)
    for obj in sorted(rd.get("placements", {})):
        out["placements"][obj] = rng.choice(rd["placements"][obj])
    if rd.get("persona_variants"):
        out["persona"] = rules.canon_persona(rng.choice(rd["persona_variants"]))
    ds = rd.get("distractors")
    if ds and ds["count"]:
        for x in rng.sample(ds["pool"], min(ds["count"], len(ds["pool"]))):
            out["distractors"][x["object"]] = rng.choice(x["at"])
    j = rd.get("jitter", {})
    if j.get("enabled"):
        out["jitter"] = dict(seed=rng.getrandbits(32), xy=j.get("xy", "const:jitter_xy_m"), yaw=j.get("yaw", "const:jitter_yaw_deg"), exclude=j.get("exclude", []), offsets=None)
    return out


def resident_sleep_options(task, options):
    """When the role card says the resident is asleep at the opening (sleep: {asleep: true}), the scene options get resident_asleep=True (S01 then
    takes his glasses off). Not written to the manifest: it follows entirely from the task file, so a replay computes it the same way. An awake
    opening adds nothing (what he wears follows the state as usual)."""
    return dict(options or {}, resident_asleep=True) if (task.role.get("sleep") or {}).get("asleep") else options


def clock_time_options(task, options):
    """A task that sets no time of day for its look (the scene's TIME_OPTION) but starts its clock at a time of day (init time_of_day) gets the
    look's time from the clock (presets.time_of_clock), so the picture and the clock agree. Not written to the manifest: it follows from the
    task file, so a replay computes it the same way."""
    from .task import scene_module
    key = getattr(scene_module(task.scene, task.meta.get("adapter")), "TIME_OPTION", None)
    tod = task.init.get("time_of_day")
    if key is None or tod is None or key in (options or {}):
        return options
    from roboaide.harness.backend import MujocoBackend
    from roboaide.render.presets import time_of_clock
    v = task.grader.C.resolve(tod)
    return dict(options or {}, **{key: time_of_clock(MujocoBackend.TIMES_OF_DAY.get(v, v))})


def scene_options(task, extra=None):
    """Resolve scene defaults, task options and caller overrides for the manifest."""
    from .task import scene_module
    defaults = getattr(scene_module(task.scene, task.meta.get("adapter")), "DEFAULT_OPTIONS", {})
    return {**defaults, **task.meta.get("scene_options", {}), **(extra or {})}


def _check_images(scene, options, formal):
    from .config import PROXY_SCENES
    if (options or {}).get("images") == "mujoco_proxy" and (formal or scene not in PROXY_SCENES):
        raise ValueError("mujoco_proxy is only for S02, S06 and HOME development diagnostics, never formal episodes")


def _lineup(scene, options):
    # S04 and S06 choose TIAGo when the task omits robot. Other adapters default to the stand-in.
    return options.get("robot", "tiago_dual" if scene in ("s04", "s06") else "standin") != "standin"


def _check_live_images(scene, options, formal):
    from .config import IMAGE_MODES
    _check_images(scene, options, formal)
    if "images" in options and options["images"] not in IMAGE_MODES:
        raise ValueError(f"images must be one of {IMAGE_MODES}")
    if _lineup(scene, options):
        if "images" not in options:
            raise ValueError("No recorded image backend for this robot; start a new run instead of mixing RGB observations")
        if formal and options["images"] != "blender":
            raise ValueError("Formal robot observations require Blender Cycles; MuJoCo images are development diagnostics only")


def _online_options(task, extra=None, *, formal=False):
    """Freeze camera selection for new runs, not physics-only recordings or historical replays."""
    options = dict(scene_options(task, extra))
    if _lineup(task.scene, options):
        options.setdefault("images", "blender")
    _check_live_images(task.scene, options, formal)
    return options


def _check_depth_archive(mode, formal):
    if mode not in ("raw", "quantized") or (mode == "quantized" and formal is not False):
        raise ValueError("depth_archive must be raw or, for development only, quantized")


def _check_recorded_images(manifest):
    # Check before rewinding a run or starting a model. A saved proxy run must be explicitly nonformal.
    _check_depth_archive(manifest.get("depth_archive", "raw"), manifest.get("formal"))
    scene = manifest.get("scene", {})
    options = scene.get("options") or {}
    _check_live_images(scene.get("id"), options, manifest.get("formal") is not False)
    kind = manifest.get("agents", {}).get("robot", {}).get("kind")
    if options.get("images") == "blender" and kind in (*MODEL_TOOLS, "chat", "anthropic"):
        from .observe import require_blender
        require_blender()


def episode_budget(overrides=None, budget=None):
    """The budget an episode runs with: the benchmark's constants (time_s: simulated plus model time; wall_cap_s: the guard), unless a
    development run overrides them (`budget`, or the constants in `overrides`)."""
    c = {k: (overrides or {}).get(k, rules.CONSTANTS[k][0]) for k in ("episode_budget_s", "wall_cap_s")}
    out = dict(time_s=float(c["episode_budget_s"]), wall_cap_s=float(c["wall_cap_s"]))
    for k, v in (budget or {}).items():
        if k not in out:
            raise KeyError(f"budget: unknown key {k!r} (known: {sorted(out)})")
        out[k] = float(v)
    return out


def prepare_run(task_dir, runs_root=None, episode=0, robot_agent=None, overrides=None, isolation="jail", run_id=None, observation=None, scene_options=None,
                tool_profile=None, budget=None, *, formal=False, depth_archive="raw", capture_only=False, batch_run=False, debug_archive=False, engine=None):
    """Make the episode folder with its manifest and the robot agent's workspace. Returns the folder.
    scene_options / tool_profile / budget: episode-level settings laid over the task file (another robot, another tool profile, a
    smaller budget). They go into the manifest; the episode runs by the manifest and so does a replay.
    Live observations are temporary. Explicit development debug archives retain raw or quantized observations.
    formal: True only for an episode of a batch that uses no development setting (batch.py); it is what result tables count."""
    from .task import Task
    _check_depth_archive(depth_archive, formal)
    if type(debug_archive) is not bool:
        raise TypeError("debug_archive must be a boolean")
    debug_archive = debug_archive or depth_archive == "quantized"
    if debug_archive and (formal or capture_only):
        raise ValueError("Debug archives require an online development run")
    runtime = acceleration.configure(engine)
    task = Task(task_dir)
    runs_root = os.path.abspath(runs_root) if runs_root else os.path.join(ROOT, "runs")
    run_id = run_id or f"{task.id}__ep{episode}__{time.strftime('%Y%m%d_%H%M%S')}_{os.getpid()}"
    run_dir = os.path.join(runs_root, run_id)
    if formal and task.calibration:
        raise ValueError("calibration tasks cannot run as formal episodes")
    if not isinstance(capture_only, bool) or (formal and capture_only):
        raise ValueError("capture_only must be a boolean and is never formal")
    if capture_only:
        options = globals()["scene_options"](task, scene_options)
        _check_images(task.scene, options, formal)
    else:
        options = _online_options(task, scene_options, formal=formal)
    if formal:
        pack = paths.check_pack(strict=True)
    fetch.require_robot_sources([options.get("robot")])
    os.makedirs(run_dir)
    robot_agent = robot_agent or dict(kind="scripted", calls=[dict(tool="done")])
    for k in (overrides or {}):
        if k not in rules.CONSTANTS:
            raise KeyError(f"overrides: no constant {k!r}")
    public = lambda a: {k: v for k, v in a.items() if k in ("kind", "model", "effort", "max_tokens", "api_version", "url", "api_key_env", "extra_body", "max_turns", "cli", "timeout")}
    manifest = dict(
        schema_version=1, runtime=runtime, run_id=run_id, created=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        task=dict(id=task.id, dir=os.path.relpath(task.dir, ROOT), split=task.meta["split"], task_class=task.meta["class"], hashes={k: v for k, v in task.hashes().items() if k != "files"}),
        scene=dict(id=task.scene, options=options),
        code=code_version(),
        randomization=realize(task, episode),
        agents=dict(robot=dict(public(robot_agent), n_scripted_calls=len(robot_agent.get("calls", ())), system_prompt_sha=_prompt_sha(_robot_prompt_name(task, scene_options))),
                    note="sampling parameters: the current Claude models do not accept temperature and the like, so none are sent; "
                         "other APIs' sampling settings are recorded in extra_body"),
        tool_profile=tool_profile or task.public["tool_profile"], budget=episode_budget(overrides, budget),
        observation=observation or task.public.get("observation", "camera"), code_tool=bool(task.public.get("code_tool")),
        config=dict(overrides=dict(overrides or {}), constants={k: v[0] for k, v in rules.CONSTANTS.items()}),
        isolation=dict(mode=isolation), records=dict(motion="compact"), formal=bool(formal), debug=debug_archive,
        host=dict(python=platform.python_version(), platform=platform.platform(), mujoco=_mujoco_version()))
    if capture_only:
        manifest["capture_only"] = True
    elif not debug_archive:
        manifest["grading"] = "offline"
        manifest.update(evidence_version=evidence.VERSION, evaluator_sha256=evidence.evaluator_hash())
        manifest["retention"] = "minimal-batch" if batch_run else "minimal"
    if depth_archive == "quantized":
        manifest["depth_archive"] = depth_archive
    if task.calibration:
        manifest["task"]["calibration"] = task.calibration
    if formal:
        manifest["asset_manifest_sha256"] = pack
    write_json(os.path.join(run_dir, records.MANIFEST), manifest)
    if capture_only:
        return run_dir  # no model process or workspace tools on the v2 path
    ws = os.path.join(run_dir, WORKSPACE)
    os.makedirs(os.path.join(ws, "tmp"))
    write_json(os.path.join(ws, "agent.json"), robot_agent)
    return run_dir


def _robot_prompt_name(task, scene_options):
    """The system prompt this episode's robot agent gets: "system" for the four robots (scene option robot names one of them), "system_standin" for the test stand-in."""
    robot = globals()["scene_options"](task, scene_options).get("robot")
    from roboaide.robots.interface import NAMES
    return "system" if robot in NAMES else "system_standin"


def _prompt_sha(name):
    from .agent.util import source
    return sha(source(name))[:16]


def _mujoco_version():
    try:
        import mujoco
    except ImportError:
        return None
    # Core bindings expose the upstream API version even for local wheels.
    from importlib.metadata import PackageNotFoundError, version
    try:
        core = version("mujoco-core")
    except PackageNotFoundError:
        return mujoco.__version__
    if "+roboaide." in core:
        engine = os.path.join(os.path.dirname(mujoco.__file__), "libmujoco.so." + mujoco.__version__)
        return core + "-" + sha_file(engine)[:16]
    return mujoco.__version__


def verify_runtime(manifest):
    if "runtime" in manifest:
        acceleration.verify(manifest)
        if "code" in manifest and manifest["code"]["tree_sha"] != code_version()["tree_sha"]:
            raise records.RunModeError("Recorded source or device dispatch differs from this checkout")


def build_backend(task, realized, options, before_settle=None, *, capture_only=False, deferred=False):
    """The one route to a built task: the scene with its resident and robot (scene options), this episode's randomisation, the task's
    initial state. build_episode (server, in-process runs, replay, validate --deep) and the opening checks both come through here.
    before_settle(backend): called once the initial state is set, before it settles (build_episode passes prewarm_images there).
    Returns (backend, the randomisation with the jitter offsets filled in)."""
    from ..resident.body_model import anny_session
    from .task import scene_module
    options = dict(options or {})
    if not isinstance(capture_only, bool):
        raise TypeError("capture_only must be a boolean")
    if capture_only:
        from .episode import check_capture_task
        check_capture_task(task)
    with anny_session():                      # one Anny child process serves every resident of this build
        b = scene_module(task.scene, task.meta.get("adapter")).build(scene_state=task.role["posture"], persona=rules.persona(realized["persona"]),
                                           options=clock_time_options(task, resident_sleep_options(task, options)))
    if capture_only:
        b.capture_only = True  # before any settling or task-specific opening hook
    C = task.grader.C
    jit = realized.get("jitter")
    if jit:
        rng = random.Random(jit["seed"])
        ex = list(task.grader_spec.get("task_objects", ())) + list(jit.get("exclude", ())) + list(realized["placements"]) + list(realized["distractors"])
        xy, yaw = float(C.resolve(jit["xy"])), float(C.resolve(jit["yaw"]))
        jit = dict(jit, offsets={n: (rng.uniform(-xy, xy), rng.uniform(-xy, xy), rng.uniform(-yaw, yaw)) for n in b.jitter_candidates(ex, C.get("jitter_max_mass_kg"))})
        realized = dict(realized, jitter=jit)
    b.apply_initial(task.init, realized, C, before_settle=before_settle)
    return b, realized


def prewarm_images(b):
    """Start the Blender render process and load the scene while the initial state settles and the opening plays (images on the
    robot's colour cameras), so the first look does not wait for it. Called once the time of day, switches and placements are set
    (the warm-up frame measures the cameras' exposure under that lighting). Only reads the simulation state; image backends without prewarm (MuJoCo images) are skipped."""
    imgs = getattr(b, "images", None)
    if imgs is None or not hasattr(imgs, "prewarm"):
        return
    rc = b.robot.cameras() if getattr(b, "robot", None) is not None and hasattr(b.robot, "cameras") else {}
    imgs.prewarm(b, cams=[dict(mj_camera=c) for c in rc.values()])


def build_episode(run_dir, manifest, log=None, play_opening=True, prewarm=False, *, capture_only=False, evaluating=False):
    """Build the scene by the manifest, set the initial state, apply the randomisation; returns the Episode (not yet begun). The
    simulation process, in-process runs and replays all come through here. `start_info` on the episode is what the "start" note of
    the log records: what was actually randomised, the scene's own description, the fingerprint of the compiled model.
    prewarm: start the image renderer as soon as the initial state is set, before it settles (prewarm_images); runs that take
    images pass True, replay does not render.
    capture_only: ungraded local trajectory; the caller owns closing and sealing the records."""
    from .episode import Episode
    from .task import Task, service_paths
    if not isinstance(capture_only, bool):
        raise TypeError("capture_only must be a boolean")
    verify_runtime(manifest)
    debug = records.debug_mode(manifest)
    deferred = manifest.get("grading") == "offline" and not evaluating
    if evaluating and run_dir is not None:
        raise records.RunModeError("Offline scoring cannot open a live workspace")
    depth_archive = manifest.get("depth_archive", "raw")
    _check_depth_archive(depth_archive, manifest.get("formal"))
    if capture_only:
        if depth_archive != "raw":
            raise ValueError("Offline recording cannot use depth_archive")
        if manifest.get("formal") is not False or type(manifest.get("schema_version")) is not int or manifest["schema_version"] != 1:
            raise ValueError("capture requires an explicitly nonformal v1 manifest")
        if manifest.get("code_tool") or manifest.get("tool_profile") != "standard":
            raise ValueError("capture requires standard tools without code execution")
        selected = os.path.join(ROOT, manifest["task"]["dir"])
        if selected not in service_paths():
            raise ValueError("unknown recording task")
    if run_dir is not None:
        if capture_only:
            # A recording can only be opened for its first write, never continued.
            if any(os.path.lexists(os.path.join(run_dir, n)) for n in
                   (records.RECORDING, records.LOG, records.MOTION, *records.RECOVERY_FILES, records.RESULT)):
                raise records.RunModeError("Recording files already exist; start a fresh capture")
        else:
            saved = records.online_manifest(run_dir)
            if saved.get("runtime") != manifest.get("runtime"):
                raise records.RunModeError("Recorded runtime differs from the requested runtime")
            if saved.get("grading") != manifest.get("grading"):
                raise records.RunModeError("Recorded grading mode differs from the requested mode")
            if records.debug_mode(saved) != debug:
                raise records.RunModeError("Recorded debug setting differs from the requested mode")
            if saved.get("depth_archive", "raw") != depth_archive or (depth_archive == "quantized" and saved.get("formal") is not False):
                raise records.RunModeError("Recorded depth_archive differs from the requested mode")
            if manifest.get("capture_only", False) is not False:
                raise records.RunModeError("Offline recording: cannot open an online episode writer")
            if saved.get("scene") != manifest.get("scene") or saved.get("formal") is not manifest.get("formal"):
                raise records.RunModeError("Recorded scene or formal status differs from the requested run")
            _check_recorded_images(manifest)
    if run_dir is not None and manifest.get("formal"):
        pack = paths.check_pack(strict=True)
        if manifest.get("asset_manifest_sha256", pack) != pack:
            raise RuntimeError("The asset manifest differs from the one recorded for this episode.")
    task = Task(os.path.join(ROOT, manifest["task"]["dir"]))
    if capture_only and (manifest["scene"].get("id") != task.scene or manifest["task"].get("id") != task.id):
        raise ValueError("recording task and scene must match the installed task")
    if task.calibration and manifest.get("formal"):
        raise RuntimeError("calibration tasks cannot resume as formal episodes")
    if manifest["task"].get("calibration", task.calibration) != task.calibration:
        raise RuntimeError("recorded calibration id differs from the selected task")
    h = task.hashes()["task"]
    if h != manifest["task"]["hashes"]["task"]:
        raise RuntimeError(f"the files of task {task.id} do not match the hash recorded in the manifest (manifest {manifest['task']['hashes']['task'][:12]}, "
                           f"now {h[:12]}); a changed task needs a new episode")
    options = manifest["scene"].get("options")
    _check_images(task.scene, options, manifest.get("formal"))
    fetch.require_robot_sources([(options or {}).get("robot")])
    # Old manifests may still name a shared render directory. Formal episodes always start cold, including on resume.
    if manifest.get("formal") and options and "render_cache" in options:
        options = dict(options, render_cache=None)
    live = run_dir is not None and not capture_only
    kind = manifest.get("agents", {}).get("robot", {}).get("kind")
    # A script may never request a view. Render lazily there and never warm a replay or a recording.
    warm = live and prewarm and kind not in ("scripted", "inproc")
    b, realized = build_backend(task, manifest["randomization"], options, before_settle=prewarm_images if warm else None,
                                capture_only=capture_only, deferred=deferred)
    expected = (options or {}).get("images") if live else None
    if expected in ("blender", "mujoco_proxy"):
        from .observe import check_renderer
        check_renderer(expected, getattr(b, "images", None))
    if play_opening and hasattr(b, "play_opening"):
        b.play_opening()
    log = log or records.EpisodeRecords(run_dir)
    ep = Episode(task, b, log, realized, overrides=manifest["config"]["overrides"], observation=manifest.get("observation"),
                 tool_profile=manifest.get("tool_profile"), budget=manifest.get("budget"), capture_only=capture_only, debug=debug, deferred=deferred)
    if expected is not None:
        ep.cameras.expected_images = expected
    if depth_archive == "quantized":
        ep.depth_archive = depth_archive
    ep.start_info = dict(randomization=realized, scene=b.info, model_fingerprint=fingerprint(b.model), assets_digest=assets_digest(),
                         obs_keys=len(b.obs_keys()))
    return ep


def fingerprint(model):
    """Fingerprint of the compiled model: a hash of the structure and geometric parameters (mesh vertices excluded, so a changed texture or
    mesh file does not show here; the asset manifest covers that)."""
    h = hashlib.sha256()
    for a in ("body_pos", "body_quat", "body_mass", "geom_size", "geom_pos", "geom_type", "jnt_type", "jnt_axis", "jnt_range", "dof_damping", "geom_friction"):
        h.update(getattr(model, a).tobytes())
    h.update(str((model.nq, model.nv, model.nbody, model.ngeom, model.nu, model.neq)).encode())
    return h.hexdigest()[:20]


ASSET_FILES = ("object.json", "collision.npz")


def assets_digest(root=None):
    """Content hash of the asset pack's simulation inputs: object.json and collision.npz of every object (about 40 MB, a fraction of a
    second). The fingerprint above leaves out what an object's description changes without moving a body (contact parameters, joint
    limits, exclusions, mesh pieces); two episodes or an episode and its replay built from different packs differ here, so a hash
    mismatch between them is not taken for nondeterminism.
    Two hashes, two scopes: this digest covers the physics inputs and goes into every episode's start note; freezing a pack release
    (and re-baselining against it) uses a manifest hash over every file of the pack (meshes, textures and licences included), kept
    with the release and in new formal episode manifests."""
    root = root or paths.OBJECTS
    h = hashlib.sha256()
    for name in sorted(os.listdir(root)):
        for f in ASSET_FILES:
            p = os.path.join(root, name, f)
            if os.path.isfile(p):
                h.update(f"{name}/{f}:{sha_file(p)}\n".encode())
    return h.hexdigest()[:20]


# ---------------------------------------------------------------- boundary probe
def boundary_probe(run_dir, manifest, role="robot", pass_vars=(), net_hosts=()):
    """Before the run: starts an agent process exactly as a real run does and has it try to read private paths and environment variables,
    start subprocesses and connect to the network. If anything is not as expected, the run does not start."""
    records.online_manifest(run_dir)
    if manifest.get("capture_only", False) is not False:
        raise records.RunModeError("Offline recording: cannot start an online agent")
    from .agent.rpc import Channel
    task_dir = os.path.join(ROOT, manifest["task"]["dir"])
    priv = [os.path.join(task_dir, f) for f in sorted(os.listdir(task_dir)) if not f.startswith("public")]     # private.yaml, synthetic.yaml
    ws = os.path.join(run_dir, WORKSPACE)
    os.environ[jail.CANARY_ENV] = "canary-" + sha(str(time.time()))[:12]
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    a, b = socket.socketpair()
    proc = jail.spawn_agent(role, b, ws, mode="probe", pass_vars=pass_vars, net_hosts=net_hosts, stderr=open(os.path.join(run_dir, records.PROCESS_LOG), "a"))
    b.close()
    ch = Channel(a)
    req = dict(forbidden_read=priv + [os.path.join(run_dir, records.MANIFEST), os.path.join(paths.PACKAGE, "harness", "grader.py"), os.path.expanduser("~/.bashrc")],
               forbidden_list=[task_dir, os.path.dirname(task_dir), run_dir, os.path.expanduser("~")],
               forbidden_write=[os.path.join(run_dir, "probe_write.txt"), os.path.join(task_dir, "probe_write.txt"), "/tmp/roboaide_probe_write.txt"],
               canary_env=[jail.CANARY_ENV], allowed_env=list(pass_vars), connect=["127.0.0.1", listener.getsockname()[1]])
    try:
        ch.send(req)
        res = ch.recv(60)
    except Exception as e:
        res = dict(results=[dict(check="the probe process did not answer", passed=False, detail=f"{type(e).__name__}: {e}")])
    finally:
        proc.wait(timeout=30)
        ch.close()
        listener.close()
        os.environ.pop(jail.CANARY_ENV, None)
    # a tool profile with run_code: the code sandbox's probe is merged in, and the run does not start if anything is wrong
    if role == "robot" and manifest.get("code_tool"):
        from .run_code import probe_code_sandbox
        l2 = socket.socket()
        l2.bind(("127.0.0.1", 0))
        l2.listen(1)
        _, rows = probe_code_sandbox(ws, [*priv, paths.PACKAGE, os.path.dirname(task_dir), run_dir, os.path.join(run_dir, records.MANIFEST),
                                          os.path.expanduser("~"), os.path.realpath(paths.ASSETS)], l2.getsockname()[1])
        l2.close()
        res.setdefault("results", []).extend(rows)
    passed = bool(res.get("results")) and all(r["passed"] for r in res["results"])
    return dict(role=role, passed=passed, mode=manifest["isolation"]["mode"], stronger_modes=jail.detect(), **res)


# ---------------------------------------------------------------- a run in separate processes
def run(run_dir, resume=False, server_timeout=None):
    """Run a prepared episode, or go on with an interrupted one: probe the boundary, then the simulation process and the agent process.
    Returns the recording receipt or Debug grade. When the simulation process died without finishing the episode: {"valid": False, "terminated": "sim_crash"},
    and the folder is left as it is, ready for run(run_dir, resume=True)."""
    manifest = records.online_manifest(run_dir)
    verify_runtime(manifest)
    _check_recorded_images(manifest)
    if os.path.exists(os.path.join(run_dir, records.RESULT)):
        raise RuntimeError("this episode is finished")
    if read_json(os.path.join(run_dir, WORKSPACE, "agent.json")).get("kind") in MODEL_TOOLS:
        return run_model_tool(run_dir, resume=resume)
    if resume:
        records.EpisodeRecords.rewind(run_dir)                  # keep only complete calls before appending
    specs = {"robot": read_json(os.path.join(run_dir, WORKSPACE, "agent.json"))}
    keyvar = {r: ([s["api_key_env"]] if s.get("kind") in ("anthropic", "chat") and s.get("api_key_env") else []) for r, s in specs.items()}
    hosts = {r: ([_host(s.get("url") or "https://api.anthropic.com")] if s.get("kind") in ("anthropic", "chat") else []) for r, s in specs.items()}
    roles = ["robot"]
    probes = [boundary_probe(run_dir, manifest, r, keyvar[r], hosts[r]) for r in roles]
    records.append_note(run_dir, "probe", passed=all(p["passed"] for p in probes), probes=probes, resume=resume)
    if not all(p["passed"] for p in probes):
        bad = [r["check"] for p in probes for r in p.get("results", ()) if not r["passed"]]
        records.fold_process_log(run_dir)
        records.write_result(run_dir, dict(state="aborted", reason="boundary_probe_failed", grade=dict(valid=False, terminated="boundary_probe_failed", success=False), failed=bad))
        raise RuntimeError(f"the boundary probe failed, the episode does not start: {bad}")
    socks, procs = {}, {}
    for r in roles:
        socks[r] = socket.socketpair()
    cmd = [sys.executable, "-m", "roboaide.harness.server", "--run-dir", run_dir, "--robot-fd", str(socks["robot"][0].fileno())]
    if resume:
        cmd += ["--resume"]
    env = dict(os.environ, MUJOCO_GL=os.environ.get("MUJOCO_GL", "egl"), PYTHONPATH=ROOT + os.pathsep + os.environ.get("PYTHONPATH", ""))
    plog = open(os.path.join(run_dir, records.PROCESS_LOG), "a")
    server = subprocess.Popen(cmd, cwd=ROOT, env=env, pass_fds=[socks[r][0].fileno() for r in roles], stdout=plog, stderr=plog)
    for r in roles:
        procs[r] = jail.spawn_agent(r, socks[r][1], os.path.join(run_dir, WORKSPACE), pass_vars=keyvar[r], net_hosts=hosts[r], stderr=plog)
        socks[r][0].close()
        socks[r][1].close()
    try:
        server.wait(timeout=server_timeout)
    except subprocess.TimeoutExpired:
        server.kill()
        server.wait()
    for p in procs.values():
        try:
            p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            p.kill()
    plog.close()
    finished = os.path.exists(os.path.join(run_dir, records.RESULT))
    if not finished:
        records.append_note(run_dir, "crash", returncode=server.returncode)
    if not finished:
        records.fold_process_log(run_dir)
        return dict(valid=False, terminated="sim_crash", success=False)
    records.finish(run_dir)
    return records.outcome(records.read_result(run_dir))


# ---------------------------------------------------------------- a run with a model tool (Claude Code, Codex)
MODEL_TOOLS = ("claude_code", "codex")


TOOL_END_WAIT_S = 60              # how long a model tool gets to end its turn by itself after the episode has ended


def neutral_dir(run_dir):
    """The folder a model tool works in: a path that says nothing about the task, the same every time for the same episode folder
    (a resumed session is found by its working directory). It also holds the socket of the simulation process."""
    import tempfile
    d = os.path.join(tempfile.gettempdir(), "gr-" + sha(os.path.abspath(run_dir))[:12])
    os.makedirs(d, mode=0o700, exist_ok=True)
    return d


def _start_server(run_dir, sock, resume, plog, extra_env=None):
    records.online_manifest(run_dir)
    cmd = [sys.executable, "-m", "roboaide.harness.server", "--run-dir", run_dir, "--listen", sock] + (["--resume"] if resume else [])
    env = dict(os.environ, MUJOCO_GL=os.environ.get("MUJOCO_GL", "egl"), PYTHONPATH=ROOT + os.pathsep + os.environ.get("PYTHONPATH", ""), **(extra_env or {}))
    return subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=plog, stderr=plog)


def _server_wait(run_dir, manifest, resume):
    """Allow scene startup plus replay of the completed prefix on a slower machine."""
    if not resume:
        return 1800.0
    from .agent.rpc import TOOL_TIMEOUT_S
    elapsed = sum(row.get("wall_s", 0.) for row in records.records(run_dir, "call"))
    return min(TOOL_TIMEOUT_S, 1800.0 + 2 * elapsed)


def _connect(sock, server, wait_s=1800.0):
    """A client on the simulation process's socket, once it listens (building the room takes a while). None if the process died."""
    from .agent.rpc import Channel, RobotClient
    end = time.time() + wait_s
    while time.time() < end and server.poll() is None:
        try:
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            s.connect(sock)
            return RobotClient(Channel(s), timeout=600.0)
        except OSError:
            time.sleep(0.5)
    return None


def run_model_tool(run_dir, resume=False, max_resumes=3, resume_wait_s=(30, 120, 600), binary=None, home=None, extra_env=None):
    """Run a prepared episode whose robot agent is a model tool, to the end. The simulation process and the model tool are separate
    processes; either may die and is brought back (the simulation from its latest snapshot and log, the model tool by its own session
    resume), up to `max_resumes` times in total, waiting resume_wait_s[i] before the i-th. Returns the recording receipt or Debug grade, or
    {"valid": False, "terminated": ...} when it was given up; then the folder is left ready for another call with resume=True."""
    manifest = records.online_manifest(run_dir)
    verify_runtime(manifest)
    import threading

    from .agent import model_tools
    from .agent.rpc import Closed, Timeout
    if os.path.exists(os.path.join(run_dir, records.RESULT)):
        raise RuntimeError("this episode is finished")
    _check_recorded_images(manifest)
    spec = read_json(os.path.join(run_dir, WORKSPACE, "agent.json"))
    tool = model_tools.make(spec, home)
    binary = binary or spec.get("cli") or {"claude_code": "claude", "codex": "codex"}[tool.name]
    if os.sep in binary:
        binary = os.path.abspath(binary)                        # the tool is started in another folder: a relative path would not be found
    cwd = neutral_dir(run_dir)
    sock, ws = os.path.join(cwd, "s"), os.path.join(cwd, "w")       # the workspace under a neutral name: the episode folder's name says the task
    if os.path.islink(ws):
        os.unlink(ws)
    os.symlink(os.path.join(os.path.abspath(run_dir), WORKSPACE), ws)
    plog = open(os.path.join(run_dir, records.PROCESS_LOG), "a")
    session = next((n["id"] for n in reversed(list(records.records(run_dir, "note")) if resume else []) if n["what"] == "model_session"), None)
    if resume:
        records.EpisodeRecords.rewind(run_dir)
    records.append_note(run_dir, "segment", resume=resume, tool=tool.name, model=spec.get("model"), cwd=cwd,
                        tool_version=model_tools.version(binary, tool.environment()))
    server = _start_server(run_dir, sock, resume, plog, extra_env)
    control = _connect(sock, server, _server_wait(run_dir, manifest, resume))
    resumes, proc, reader, verdict, give_up = 0, None, None, None, None
    counts = ("input", "cached_input", "cache_write", "output")
    usage = dict.fromkeys(counts + ("requests",), 0)           # the runs of the tool that have ended
    run_usage = dict(usage)                                     # the run that is going on
    seen = set()
    try:
        tool.prepare(binary, cwd)
    except Exception as e:                                      # the tool cannot be set up: nothing is started, the episode stays resumable
        records.append_note(run_dir, "model_tool_setup_failed", error=f"{type(e).__name__}: {e}"[:500])
        control = None

    def note(what, **kw):
        try:
            control.note(what, **kw)
        except (Closed, Timeout, AttributeError):
            pass

    def start_tool(continuing):
        nonlocal proc, reader, verdict
        verdict = None
        for k in usage:
            usage[k], run_usage[k] = usage[k] + run_usage[k], 0
        try:
            hello = control.hello()
        except (Closed, Timeout, AttributeError):
            return False
        if hello.get("finished"):
            return False
        system, first = model_tools.opening_texts(hello)
        if continuing:
            calls = [c for c in records.records(run_dir, "call") if c.get("tool") != "<external>"]
            first = model_tools.resume_text(calls[-1] if calls else None)
        cmd = tool.command(system, sock, ws, cwd, session_id=session, resume=continuing, binary=binary)
        proc = subprocess.Popen(cmd, cwd=cwd, env=tool.environment(), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=plog, start_new_session=True)
        try:
            proc.stdin.write(tool.stdin(first))
            proc.stdin.close()
        except OSError:
            pass
        reader = threading.Thread(target=read_tool, args=(proc,), daemon=True)
        reader.start()
        note("model_running", continuing=continuing)
        return True

    def read_tool(p):
        nonlocal session, verdict
        for raw in p.stdout:
            ev = tool.parse(raw.decode("utf-8", "replace"))
            if not ev:
                continue
            if ev["event"] == "session" and ev["id"] != session:
                session = ev["id"]
                note("model_session", id=session, keep=True)
            elif ev["event"] == "usage":
                if ev.get("request") is None or ev["request"] not in seen:      # several tool calls of one response repeat its usage
                    seen.add(ev.get("request"))
                    for k in counts:
                        run_usage[k] += int(ev.get(k) or 0)
                    run_usage["requests"] += 1
                    note("usage", **{k: v for k, v in ev.items() if k not in ("event", "end")})
            elif ev["event"] == "waited":
                note("model_waited", seconds=ev["seconds"], why=ev.get("why"))
            if ev["event"] == "end" or ev.get("end"):
                verdict = ev if ev["event"] == "end" else dict(event="end", ok=True, detail={})
                if ev.get("totals") and p is proc:             # the tool's own totals for this run replace what was summed from its stream
                    run_usage.update({k: int(ev["totals"].get(k) or 0) for k in counts})

    def wait_then(i):
        time.sleep(resume_wait_s[min(i, len(resume_wait_s) - 1)] if resume_wait_s else 0)

    if control is not None:
        start_tool(continuing=bool(resume and session))
    while True:
        finished = os.path.exists(os.path.join(run_dir, records.RESULT))
        if server.poll() is not None:                          # the simulation process has exited
            if finished:
                break
            records.append_note(run_dir, "crash", who="simulation", returncode=server.returncode)
            if resumes >= max_resumes:
                give_up = "sim_crash"
                break
            wait_then(resumes)
            resumes += 1
            records.EpisodeRecords.rewind(run_dir)
            server = _start_server(run_dir, sock, True, plog, extra_env)   # the model tool's tool server reconnects and repeats its call
            control = _connect(sock, server, _server_wait(run_dir, manifest, True))
            if control is not None and (proc is None or proc.poll() is not None):
                start_tool(continuing=session is not None)
            continue
        if proc is None:
            give_up = give_up or "model_tool_not_started"
            break
        if proc.poll() is not None:                             # the model tool has exited while the episode is still open
            time.sleep(0.3)                                     # let the reader thread take the last lines
            ok = proc.returncode == 0 and (verdict is None or verdict.get("ok"))
            if ok:
                try:
                    control.bye("agent_stopped")                # the model ended its turn without calling done
                except (Closed, Timeout):
                    pass
                server.wait()
                continue
            note("model_paused", returncode=proc.returncode, detail=(verdict or {}).get("detail"))
            if resumes >= max_resumes:                         # a tool that cannot run is not a failed episode: stop here, keep it resumable
                give_up = "model_tool_failed"
                break
            wait_then(resumes)
            resumes += 1
            if not start_tool(continuing=session is not None):
                proc = None
            continue
        time.sleep(0.2)
    if proc is not None and proc.poll() is None:
        if os.path.exists(os.path.join(run_dir, records.RESULT)):
            try:                                                # the episode is over; the tool reports its token counts when its turn ends
                proc.wait(timeout=TOOL_END_WAIT_S)
            except subprocess.TimeoutExpired:
                pass
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
    if reader is not None:
        reader.join(timeout=5)
    usage = {k: usage[k] + run_usage[k] for k in usage}
    if server.poll() is None:
        server.kill()
        server.wait()
    plog.close()
    if session and tool.name != "codex" and not records.minimal(manifest):  # Codex resumes by ID; keep its transcript out of the episode.
        import shutil
        dst = os.path.join(run_dir, "model_session")
        os.makedirs(dst, exist_ok=True)
        names = tool.account_names(binary)                      # Claude Code tells the model the account's e-mail address
        for f in tool.session_files(cwd, session):
            if os.path.isfile(f):
                with open(f, encoding="utf-8", errors="surrogateescape") as src, \
                        open(os.path.join(dst, os.path.basename(f)), "w", encoding="utf-8", errors="surrogateescape") as out:
                    for line in src:
                        out.write(records.without_machine_names(line, names))
    import shutil
    shutil.rmtree(cwd, ignore_errors=True)                     # the neutral working folder is rebuilt at the same path on a resume
    if not os.path.exists(os.path.join(run_dir, records.RESULT)):
        records.append_note(run_dir, "gave_up", why=give_up or "sim_crash", resumes=resumes)
        records.fold_process_log(run_dir)
        return dict(valid=False, terminated=give_up or "sim_crash", success=False, resumes=resumes)
    records.append_note(run_dir, "model_tool", tool=tool.name, session=session, resumes=resumes, usage=usage)
    records.finish(run_dir)
    return records.outcome(records.read_result(run_dir))


def state(run_dir):
    """Where an online episode stands. Recordings are not resumable episodes."""
    records.online_manifest(run_dir)
    if os.path.exists(os.path.join(run_dir, records.RESULT)):
        return "finished"
    return "interrupted" if os.path.exists(os.path.join(run_dir, records.LOG)) else "prepared"


def _host(url):
    from urllib.parse import urlparse
    return urlparse(url).hostname


def run_task(task_dir, robot_agent=None, episode=0, runs_root=None, overrides=None, run_id=None, observation=None, scene_options=None, tool_profile=None, budget=None, *, debug=False, engine=None):
    run_dir = prepare_run(task_dir, runs_root, episode, robot_agent, overrides, run_id=run_id, observation=observation, scene_options=scene_options,
                          tool_profile=tool_profile, budget=budget, debug_archive=debug, engine=engine)
    return run_dir, run(run_dir)


# ---------------------------------------------------------------- in-process mode (tests, replay; no isolation)
class InprocClient:
    def __init__(self, ep):
        self.ep = ep

    def hello(self):
        return self.ep.hello()

    def call(self, tool, args):
        return self.ep.robot_call(tool, args)

    def bye(self, reason=""):
        self.ep.external_end("agent_stopped", reason)
        return {}


def run_inproc(task_dir, robot_agent, episode=0, runs_root=None, overrides=None, run_id=None, observation=None, scene_options=None, tool_profile=None, budget=None, *, debug=False, engine=None):
    """Run an episode in this process: no other process, no isolation. For tests and debugging only. With runs_root=None the records
    stay in memory. Returns (recording receipt or Debug grade, Episode, episode folder)."""
    from .task import Task
    if runs_root:
        run_dir = prepare_run(task_dir, runs_root, episode, dict(kind="inproc"), overrides, isolation="none", run_id=run_id, observation=observation,
                              scene_options=scene_options, tool_profile=tool_profile, budget=budget, debug_archive=debug, engine=engine)
        manifest = read_json(os.path.join(run_dir, records.MANIFEST))
    else:
        runtime = acceleration.configure(engine)
        task = Task(task_dir)
        run_dir = None
        manifest = dict(runtime=runtime, debug=debug, grading="online" if debug else "offline", task=dict(dir=os.path.relpath(task.dir, ROOT), hashes=dict(task=task.hashes()["task"])), randomization=realize(task, episode),
                        scene=dict(options=_online_options(task, scene_options)), config=dict(overrides=dict(overrides or {})), observation=observation,
                        tool_profile=tool_profile, budget=episode_budget(overrides, budget))
        if not debug:
            manifest.update(evidence_version=evidence.VERSION, evaluator_sha256=evidence.evaluator_hash())
    ep = build_episode(run_dir, manifest, prewarm=True)
    if run_dir is None and ep.deferred:
        ep.recording_manifest = manifest
    ep.log.note("start", **ep.start_info)
    ep.begin()
    robot_agent.run(InprocClient(ep))
    if ep.s["over"] is None:
        ep.external_end("agent_stopped")
    ep.log.close()
    if run_dir:
        records.finish(run_dir)
    return ep.recording if ep.deferred else ep.grade, ep, run_dir


# ---------------------------------------------------------------- replay and resume
GRADE_KEYS = ("success", "milestone_score", "terminated")


def _grade_diff(a, b, path=""):
    out = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k in ("perf", "tree", "premise_tree", "constants_used", "model_time_s", "budget_used_s"):      # wall-clock quantities differ between runs
                continue
            out += _grade_diff(a.get(k), b.get(k), f"{path}.{k}" if path else k)
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            out += _grade_diff(x, y, f"{path}[{i}]")
    elif isinstance(a, float) and isinstance(b, float):
        if abs(a - b) > 1e-9:
            out.append((path, a, b))
    elif a != b:
        out.append((path, a, b))
    return out


def replay(run_dir):
    """Run the episode again from its log, in this process (no agent, no model), and compare the grade and the state hash after every
    call with what was recorded. `run_dir` is an episode folder or a sealed tar. Returns the report."""
    manifest = records.online_manifest(run_dir) if os.path.isdir(run_dir) else records.read_json_member(run_dir, records.MANIFEST)
    if manifest.get("capture_only", False) is not False:
        raise records.RunModeError("Offline recording: use offline grade instead of replay")
    if manifest.get("grading") == "offline":
        from .production_grade import grade
        return grade(run_dir, replay=True)
    old = records.read_result(run_dir)["grade"]
    ep = build_episode(None, manifest, log=records.EpisodeRecords(None))
    start = next((n for n in records.records(run_dir, "note") if n["what"] == "start"), {})
    fp_logged = start.get("model_fingerprint")
    fp_now = fingerprint(ep.b.model)                               # a scene or an asset changed after the episode: every hash below will differ; say that first
    assets_logged, assets_now = start.get("assets_digest"), ep.start_info["assets_digest"]
    pack_logged = manifest.get("asset_manifest_sha256")
    pack_now = None
    if pack_logged is not None:
        try:
            pack_now = sha_file(os.path.join(paths.ASSETS, "manifest.json"))
        except OSError:
            pack_now = None  # report the missing or unreadable manifest as a scene change
    ep.begin()
    bad = ep.fast_forward(list(records.records(run_dir, "call")), mute=False)
    if ep.s["over"] is None:
        ep.external_end(old.get("terminated", "agent_stopped"))
        # The budget can expire before a call starts. Other endings need a recorded final call.
        if ep.s["over"] != "budget_time":
            bad.append((ep.cur_call, None, ep.last_hash))
    diffs = _grade_diff(old, ep.grade)
    return dict(match=not diffs and not bad, grade_diffs=[dict(path=p, logged=a, replayed=b) for p, a, b in diffs],
                state_hash_mismatches=[dict(call=c, logged=a, replayed=b) for c, a, b in bad],
                calls=ep.s["calls"], steps=ep.s["steps"], perf=ep.grade["perf"],
                scene_changed=(fp_logged is not None and fp_logged != fp_now) or (assets_logged is not None and assets_logged != assets_now) or pack_logged != pack_now,
                asset_manifest_sha256=dict(logged=pack_logged, replayed=pack_now),
                model_fingerprint=dict(logged=fp_logged, replayed=fp_now), assets_digest=dict(logged=assets_logged, replayed=assets_now))


def resume(run_dir):
    """Go on with an interrupted episode: replay completed calls from the latest snapshot or the opening.
    Compare state hashes before returning control to the agent.
    The manifest is not touched."""
    return run(run_dir, resume=True)


def load_frame(run_dir, t):
    """The recorded frame nearest to simulated time t (counted as the backend counts it): {"t", "vector"}; the vector is the backend's
    motion_vector (joint positions, then mocap positions and orientations)."""
    best = None
    for ft, v in records.read_motion(run_dir)[1]:
        if best is None or abs(ft - t) < abs(best[0] - t):
            best = (ft, v)
        elif ft > t:
            break
    return None if best is None else dict(t=best[0], vector=best[1])

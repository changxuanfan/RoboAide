"""Prepare, run and resume an episode across the simulator and agent processes.

The manifest binds the task, runtime and scene options. The simulation owns the
journal, motion stream and recovery snapshot. See docs/recordings.md for the
retained files and the differences between standard and Debug runs.
"""

import errno
import fcntl
import hashlib
import os
import platform
import random
import shutil
import socket
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import ExitStack, contextmanager, nullcontext

from robocare import acceleration, paths
from robocare.render import GPU_GATE

from . import RPC_VERSION, VERSION, devices, fetch, lifetime, records, rules
from .agent import jail
from .agent.serialization import canon, read_json, sha, sha_file, write_json
from .episode import WORKSPACE
from .timing import DEFAULT_TIMEOUT_S, STEP_WALL_US, timeout_seconds

ROOT = jail.ROOT
CODE_DIRS = (os.path.relpath(paths.PACKAGE, ROOT), "benchmark", "accelerators")
RUNTIME_SUFFIXES = (
    ".py",
    ".pyx",
    ".pxi",
    ".patch",
    ".cpp",
    ".h",
    ".cs",
    ".uproject",
    ".ini",
    ".npz",
    ".json",
    ".csv",
    ".yaml",
    ".lock",
    ".in",
    ".sh",
)


def code_version():
    """Fingerprint source, calibration, scene data and public instructions, excluding build outputs."""
    files = {}
    for directory in CODE_DIRS:
        for dp, dirs, names in os.walk(os.path.join(ROOT, directory)):
            dirs[:] = sorted(
                x
                for x in dirs
                if not x.startswith(".")
                and x not in ("__pycache__", "Binaries", "Intermediate", "Saved", "DerivedDataCache", "build")
            )
            for name in sorted(names):
                if not name.startswith(".") and name.endswith(RUNTIME_SUFFIXES):
                    path = os.path.join(dp, name)
                    files[os.path.relpath(path, ROOT)] = sha_file(path)
    native = acceleration.current()
    if native is not None:
        files["device_dispatch"] = sha_file(native.__file__)
    from .agent.prompts import PUBLIC_MD

    files[os.path.relpath(PUBLIC_MD, ROOT)] = sha_file(PUBLIC_MD)
    git = None
    try:
        r = subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5)
        git = r.stdout.strip() if r.returncode == 0 else None
    except Exception:
        pass
    return dict(tree_sha=sha(canon(files)), n_files=len(files), git=git, bench_version=VERSION, rpc_version=RPC_VERSION)


def _opening_seed(task_id, base_seed, episode):
    return int(sha(f"{base_seed}:{task_id}:{episode}")[:12], 16)


def realize(task, episode):
    """The randomization actually drawn for this episode. Determined only by (base seed, task, episode number); the result goes into the manifest."""
    rd = task.rand
    seed = _opening_seed(task.id, rd["base_seed"], episode)
    rng = random.Random(seed)
    out = dict(
        seed=seed, episode=episode, persona=rules.persona_spec(task.role), placements={}, distractors={}, jitter=None
    )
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
        out["jitter"] = dict(
            seed=rng.getrandbits(32),
            xy=j.get("xy", "const:jitter_xy_m"),
            yaw=j.get("yaw", "const:jitter_yaw_deg"),
            exclude=j.get("exclude", []),
            offsets=None,
        )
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
    if key is None or tod is None or key in (options or {}) or "lighting_time" in (options or {}):
        return options
    from robocare.harness.backend import MujocoBackend
    from robocare.render.presets import time_of_clock

    v = task.constants.resolve(tod)
    return dict(options or {}, **{key: time_of_clock(MujocoBackend.TIMES_OF_DAY.get(v, v))})


def scene_options(task, extra=None):
    """Resolve scene defaults, task options and caller overrides for the manifest."""
    from .task import scene_module

    defaults = getattr(scene_module(task.scene, task.meta.get("adapter")), "DEFAULT_OPTIONS", {})
    options = {**defaults, **task.meta.get("scene_options", {})}
    # A caller may override an older task that uses the lighting_time alias.
    if extra:
        if "time" in extra:
            options.pop("lighting_time", None)
        if "lighting_time" in extra:
            options.pop("time", None)
        options.update(extra)
    # Resolve this only for new episodes. Replays pass their frozen options
    # straight to build_backend, including legacy room runs without this key.
    if (
        task.scene in ("s01", "s02", "s03", "s04", "s05", "s06")
        and getattr(task, "init", {}).get("service")
        and _lineup(task.scene, options)
    ):
        options.setdefault("full_home", True)
    return options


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
    if "full_home" in options:
        if type(options["full_home"]) is not bool:
            raise ValueError("full_home must be a boolean")
        if formal and not options["full_home"]:
            raise ValueError("Use a development run for a standalone room")
    if "step_wall_us" in options:
        period = options["step_wall_us"]
        if (
            formal
            or options.get("images") != "lumen"
            or type(period) is not int
            or not STEP_WALL_US <= period <= 100000
        ):
            raise ValueError("step_wall_us requires a development Lumen run and 1000 to 100000 microseconds")
    if "realtime" in options and (options.get("images") != "lumen" or type(options["realtime"]) is not bool):
        raise ValueError("realtime requires Lumen images and a boolean")
    if "rgb_samples" in options:
        raise ValueError("rgb_samples is not an online Lumen setting")
    if "images" in options and options["images"] not in IMAGE_MODES:
        raise ValueError(f"images must be one of {IMAGE_MODES}")
    if _lineup(scene, options):
        if "images" not in options:
            raise ValueError(
                "No recorded image backend for this robot; start a new run instead of mixing RGB observations"
            )
        if formal and options["images"] != "lumen":
            raise ValueError("Formal robot observations require Lumen; MuJoCo images are development diagnostics only")


def _online_options(task, extra=None, *, formal=False):
    """Freeze camera selection for new runs, not physics-only recordings or historical replays."""
    options = dict(scene_options(task, extra))
    if _lineup(task.scene, options):
        options.setdefault("images", "lumen")
    if options.get("images") == "lumen":
        options.setdefault("realtime", False)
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


def prepare_run(
    task_dir,
    runs_root=None,
    episode=0,
    robot_agent=None,
    overrides=None,
    isolation="jail",
    run_id=None,
    observation=None,
    scene_options=None,
    tool_profile=None,
    timeout_s=DEFAULT_TIMEOUT_S,
    *,
    formal=False,
    depth_archive="raw",
    batch_run=False,
    debug_archive=False,
    engine=None,
):
    """Make the episode folder with its manifest and the robot agent's workspace. Returns the folder.
    scene_options / tool_profile / timeout_s: episode-level settings laid over the task file (another robot, another tool profile, a
    different timeout). They go into the manifest; the episode runs by the manifest and so does a replay.
    Live observations are temporary. Explicit development debug archives retain raw or quantized observations.
    formal: True only for a batch episode with no development settings."""
    from .task import Task

    if robot_agent and robot_agent.get("kind") == "chat":
        from .agent.models import validate_chat

        validate_chat(robot_agent)
    _check_depth_archive(depth_archive, formal)
    if type(debug_archive) is not bool:
        raise TypeError("debug_archive must be a boolean")
    debug_archive = debug_archive or depth_archive == "quantized"
    if debug_archive and formal:
        raise ValueError("Debug archives require an online development run")
    runtime = acceleration.configure(engine)
    task = Task(task_dir)
    runs_root = os.path.abspath(runs_root) if runs_root else os.path.join(ROOT, "runs")
    run_id = run_id or f"{task.id}__ep{episode}__{time.strftime('%Y%m%d_%H%M%S')}_{os.getpid()}"
    run_dir = os.path.join(runs_root, run_id)
    if formal and task.calibration:
        raise ValueError("calibration tasks cannot run as formal episodes")
    options = _online_options(task, scene_options, formal=formal)
    if formal:
        pack = paths.check_pack(strict=True)
    fetch.require_robot_sources([options.get("robot")])
    if os.path.lexists(run_dir):
        raise FileExistsError(run_dir)
    robot_agent = robot_agent or dict(kind="scripted", calls=[dict(tool="done")])
    for k in overrides or {}:
        if k not in rules.CONSTANTS:
            raise KeyError(f"overrides: no constant {k!r}")
        rules.validate_override(k, overrides[k])
    public = lambda a: {
        k: v
        for k, v in a.items()
        if k
        in (
            "kind",
            "model",
            "effort",
            "context_profile",
            "max_tokens",
            "api_version",
            "url",
            "api_key_env",
            "extra_body",
            "max_turns",
            "cli",
            "timeout",
        )
    }
    manifest = dict(
        schema_version=1,
        runtime=runtime,
        run_id=run_id,
        created=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        task=dict(
            id=task.id,
            dir=os.path.relpath(task.dir, ROOT),
            split=task.meta["split"],
            task_class=task.meta["class"],
            hashes={k: v for k, v in task.hashes().items() if k != "files"},
        ),
        scene=dict(id=task.scene, options=options),
        code=code_version(),
        randomization=realize(task, episode),
        agents=dict(
            robot=dict(
                public(robot_agent),
                n_scripted_calls=len(robot_agent.get("calls", ())),
                system_prompt_sha=_prompt_sha(_robot_prompt_name(task, scene_options)),
            ),
            note="sampling parameters: the current Claude models do not accept temperature and the like, so none are sent; "
            "other APIs' sampling settings are recorded in extra_body",
        ),
        tool_profile=tool_profile or task.public["tool_profile"],
        timeout_s=timeout_seconds(timeout_s),
        observation=observation or task.public.get("observation", "camera"),
        code_tool=bool(
            task.public.get("code_tool") or options.get("robot") in ("tiago_dual", "rby1a", "g1", "stretch3")
        ),
        protocol=dict(python="offline-cpu", threads="total", clock="wall"),
        config=dict(overrides=dict(overrides or {}), constants={k: v[0] for k, v in rules.CONSTANTS.items()}),
        isolation=dict(mode=isolation),
        records=dict(motion="compact"),
        formal=bool(formal),
        debug=debug_archive,
        host=dict(python=platform.python_version(), platform=platform.platform(), mujoco=_mujoco_version()),
    )
    if robot_agent["kind"] not in ("scripted", "inproc") and options.get("images") == "lumen":
        manifest["clock"] = "continuous"
        manifest["protocol"]["step_wall_us"] = options.get("step_wall_us", STEP_WALL_US)
    manifest["review"] = "video"
    manifest["retention"] = "minimal-batch" if batch_run else "minimal"
    if depth_archive == "quantized":
        manifest["depth_archive"] = depth_archive
    if task.calibration:
        manifest["task"]["calibration"] = task.calibration
    if formal:
        manifest["asset_manifest_sha256"] = pack
    # Publish the manifest and workspace together.
    parent = os.path.dirname(os.path.abspath(run_dir))
    os.makedirs(parent, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=parent, prefix=".preparing-") as staging:
        write_json(os.path.join(staging, records.MANIFEST), manifest)
        ws = os.path.join(staging, WORKSPACE)
        os.makedirs(os.path.join(ws, "tmp"))
        # CLI adapters run in the supervisor. Keep their settings out of the
        # workspace shared with run_code. The jailed API agent reads its own file.
        if robot_agent["kind"] not in MODEL_TOOLS:
            if robot_agent["kind"] in ("chat", "anthropic"):
                client = os.path.join(staging, "client")
                os.mkdir(client, 0o700)
                os.mkdir(os.path.join(client, "tmp"), 0o700)
                ws = client
            write_json(os.path.join(ws, "agent.json"), robot_agent)
        os.rename(staging, run_dir)
    return run_dir


def _robot_prompt_name(task, options):
    from robocare.robots.interface import NAMES

    robot = scene_options(task, options).get("robot")
    return "system" if robot in NAMES else "system_standin"


def _prompt_sha(name):
    from .agent.prompts import source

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
    if "+robocare." in core:
        engine = os.path.join(os.path.dirname(mujoco.__file__), "libmujoco.so." + mujoco.__version__)
        return core + "-" + sha_file(engine)[:16]
    return mujoco.__version__


def verify_runtime(manifest):
    if "runtime" in manifest:
        acceleration.verify(manifest)
        if "code" in manifest and manifest["code"]["tree_sha"] != code_version()["tree_sha"]:
            raise records.RunModeError("Recorded source or device dispatch differs from this checkout")


def build_backend(task, realized, options, before_settle=None):
    """The one route to a built task: the scene with its resident and robot (scene options), this episode's randomisation, the task's
    initial state. build_episode (server, in-process runs, replay, validate --deep) and the opening checks both come through here.
    before_settle(backend): called once the initial state is set, before it settles (build_episode passes _prewarm_live there).
    Returns (backend, the randomisation with the jitter offsets filled in)."""
    early = None
    if (
        before_settle is not None
        and (options or {}).get("images") == "lumen"
        and (task.scene == "home" or not options.get("full_home"))
        and paths.LUMEN_ASSETS
        and (paths.LUMEN_ASSETS / "library.json").is_file()
    ):
        from robocare.render.lumen import LumenImages

        early = LumenImages(None, realtime=options.get("realtime", False))
    try:
        if early:
            early.prewarm(None, (), hint=f"{task.scene}/{options.get('robot')}")
        return _assemble_backend(task, realized, options, before_settle, early)
    except BaseException:
        if early:
            early.close()
        raise


def _assemble_backend(task, realized, options, before_settle, early):
    from ..resident.body_model import anny_session
    from .task import scene_module

    options = dict(options or {})
    service = task.init.get("service")
    fixed = service and options.get("robot") != "standin"
    if fixed:
        from ..robots.clearance import check_fixed, require_fixed_pose

        require_fixed_pose(service, options.get("robot_pose"))
    lumen = options.get("images") == "lumen"
    options.pop("step_wall_us", None)
    realtime = options.pop("realtime", False)
    room_in_home = options.pop("full_home", False) and task.scene != "home"
    if room_in_home:
        if not fixed or task.scene not in ("s01", "s02", "s03", "s04", "s05", "s06"):
            raise ValueError("Apartment mode requires a fixed room service")
        if any(realized.get(k) for k in ("placements", "distractors", "jitter")):
            raise ValueError("Unsupported randomized room placement")
        b = scene_module("home").build_room_task(task, options)
    else:
        with anny_session():  # one Anny child process serves every resident of this build
            b = scene_module(task.scene, task.meta.get("adapter")).build(
                scene_state=task.role["posture"],
                persona=rules.persona(realized["persona"]),
                options=clock_time_options(task, resident_sleep_options(task, options)),
            )
    if lumen:
        from .observe import check_renderer

        check_renderer("lumen", b.images)
        if early:
            early.set_source(b.images)
            b.images = early
        b.images.realtime = realtime
        if "render_cache_gb" in options:
            b.images.cache_gib = float(options["render_cache_gb"])
        b.info["images"] = "lumen"
    C = task.constants
    jit = realized.get("jitter")
    if jit:
        rng = random.Random(jit["seed"])
        ex = list(jit.get("exclude", ())) + list(realized["placements"]) + list(realized["distractors"])
        xy, yaw = float(C.resolve(jit["xy"])), float(C.resolve(jit["yaw"]))
        jit = dict(
            jit,
            offsets={
                n: (rng.uniform(-xy, xy), rng.uniform(-xy, xy), rng.uniform(-yaw, yaw))
                for n in b.jitter_candidates(ex, C.get("jitter_max_mass_kg"))
            },
        )
        realized = dict(realized, jitter=jit)
    if fixed:

        def validate_start(backend):
            check_fixed(backend.model, backend.data, service, "staged")
            if before_settle is not None:
                before_settle(backend)

        b.apply_initial(task.init, realized, C, before_settle=validate_start)
        check_fixed(b.model, b.data, service, "settled")
    else:
        b.apply_initial(task.init, realized, C, before_settle=before_settle)
    return b, realized


def _prewarm_live(b):
    """Start renderer work first, then warm contact and spill kernels outside agent time."""
    prewarm_images(b)
    from ..behaviors.fields import LiquidField
    from ..physics.step import prewarm_contacts

    if getattr(b, "model", None) is not None:
        prewarm_contacts(b.model)

    sim = getattr(b, "sim", None)
    rooms = getattr(sim, "rooms", None)
    for world in rooms.values() if isinstance(rooms, dict) else (sim,):
        liquid = getattr(world, "fields", {}).get("liquid")
        if isinstance(liquid, LiquidField) and liquid.p["grid"]:
            from ..behaviors.liquid_grid import prewarm

            prewarm()
            break


def prewarm_images(b):
    """Prepare the chosen renderer while the initial state settles and the opening plays (images on the
    robot's colour cameras), so the first look does not wait for it. Called once the time of day, switches and placements are set
    (the warm-up frame measures the cameras' exposure under that lighting). Only reads the simulation state; image backends without prewarm (MuJoCo images) are skipped."""
    imgs = getattr(b, "images", None)
    if imgs is None or not hasattr(imgs, "prewarm"):
        return
    rc = b.robot.cameras() if getattr(b, "robot", None) is not None and hasattr(b.robot, "cameras") else {}
    imgs.prewarm(b, cams=[dict(mj_camera=c) for c in rc.values()])


BATCH_LIBRARIES = "ROBOCARE_BATCH_LIBRARIES"


def _render_options(manifest, live):
    """Resolve the worker's temporary libraries without recording a machine-local scratch path."""
    options = manifest["scene"].get("options")
    if not options:
        return options
    if manifest.get("formal") is not False:
        # Old formal manifests may name a shared directory. Always start cold.
        return dict(options, render_cache=None) if "render_cache" in options else options
    if (
        live
        and manifest.get("retention") == "minimal-batch"
        and options.get("images") == "lumen"
        and not options.get("render_cache")
        and (libraries := os.environ.get(BATCH_LIBRARIES))
    ):
        return dict(options, render_cache=libraries)
    return options


def apply_overrides(task, manifest):
    """Use the same development constants before opening a live or recorded world."""
    for key, value in manifest.get("config", {}).get("overrides", {}).items():
        task.constants.table[key] = dict(task.constants.table[key], value=value, source="manifest")


def build_episode(run_dir, manifest, log=None, play_opening=True, prewarm=False):
    """Build the scene by the manifest, set the initial state, apply the randomisation; returns the Episode (not yet begun). The
    simulation process, in-process runs and replays all come through here. `start_info` on the episode is what the "start" note of
    the log records: what was actually randomised, the scene's own description, the fingerprint of the compiled model.
    prewarm: start the image renderer as soon as the initial state is set, before it settles, and load liquid kernels on scratch data. Runs that take
    images pass True, replay does not render.
    """
    from .episode import Episode
    from .task import Task

    verify_runtime(manifest)
    debug = records.debug_mode(manifest)
    depth_archive = manifest.get("depth_archive", "raw")
    _check_depth_archive(depth_archive, manifest.get("formal"))
    if run_dir is not None:
        saved = records.online_manifest(run_dir)
        if saved.get("runtime") != manifest.get("runtime"):
            raise records.RunModeError("Recorded runtime differs from the requested runtime")
        if saved.get("review") != manifest.get("review"):
            raise records.RunModeError("Recorded review mode differs from the requested mode")
        if records.debug_mode(saved) != debug:
            raise records.RunModeError("Recorded debug setting differs from the requested mode")
        if saved.get("depth_archive", "raw") != depth_archive or (
            depth_archive == "quantized" and saved.get("formal") is not False
        ):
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
    if task.calibration and manifest.get("formal"):
        raise RuntimeError("calibration tasks cannot resume as formal episodes")
    if manifest["task"].get("calibration", task.calibration) != task.calibration:
        raise RuntimeError("recorded calibration id differs from the selected task")
    h = task.hashes()["task"]
    if h != manifest["task"]["hashes"]["task"]:
        raise RuntimeError(
            f"the files of task {task.id} do not match the hash recorded in the manifest (manifest {manifest['task']['hashes']['task'][:12]}, "
            f"now {h[:12]}); a changed task needs a new episode"
        )
    live = run_dir is not None
    options = _render_options(manifest, live)
    _check_images(task.scene, options, manifest.get("formal"))
    fetch.require_robot_sources([(options or {}).get("robot")])
    kind = manifest.get("agents", {}).get("robot", {}).get("kind")
    # A script may never request a view. Render lazily there and never warm a replay or a recording.
    warm = live and prewarm and kind not in ("scripted", "inproc")
    apply_overrides(task, manifest)
    b, realized = build_backend(task, manifest["randomization"], options, before_settle=_prewarm_live if warm else None)
    expected = (options or {}).get("images") if live else None
    if expected in ("lumen", "mujoco_proxy"):
        from .observe import check_renderer

        check_renderer(expected, getattr(b, "images", None))
    if play_opening and hasattr(b, "play_opening"):
        b.play_opening()
    log = log or records.EpisodeRecords(run_dir)
    ep = Episode(
        task,
        b,
        log,
        realized,
        overrides=manifest["config"]["overrides"],
        observation=manifest.get("observation"),
        tool_profile=manifest.get("tool_profile"),
        timeout_s=manifest.get("timeout_s", DEFAULT_TIMEOUT_S),
        debug=debug,
    )
    ep.continuous = manifest.get("clock") == "continuous"
    if ep.continuous:
        ep.step_wall_us = manifest["scene"]["options"].get("step_wall_us", STEP_WALL_US)
        if manifest.get("protocol", {}).get("step_wall_us", ep.step_wall_us) != ep.step_wall_us:
            raise records.RunModeError("Pacing target differs from the recorded scene options")
    if expected is not None:
        ep.cameras.expected_images = expected
    if depth_archive == "quantized":
        ep.depth_archive = depth_archive
    ep.start_info = dict(
        randomization=realized,
        scene=b.info,
        model_fingerprint=fingerprint(b.model),
        assets_digest=assets_digest(),
        motion_binding=motion_binding(b.model),
    )
    return ep


def motion_binding(model):
    """Bind pose coordinates to named bodies, joints, mocap slots and camera mounts once at startup."""
    h = hashlib.sha256(model.names)
    for key in (
        "name_bodyadr",
        "body_parentid",
        "body_mocapid",
        "body_jntadr",
        "body_jntnum",
        "name_jntadr",
        "jnt_bodyid",
        "jnt_type",
        "jnt_qposadr",
        "jnt_pos",
        "jnt_axis",
        "qpos0",
        "name_camadr",
        "cam_bodyid",
        "cam_mode",
        "cam_targetbodyid",
        "cam_pos",
        "cam_quat",
        "cam_fovy",
    ):
        h.update(getattr(model, key).tobytes())
    return dict(schema=1, coordinates=h.hexdigest(), assets=paths.pack_release()["manifest_sha256"])


def fingerprint(model):
    """Fingerprint of the compiled model: a hash of the structure and geometric parameters (mesh vertices excluded, so a changed texture or
    mesh file does not show here; the asset manifest covers that)."""
    h = hashlib.sha256()
    for a in (
        "body_pos",
        "body_quat",
        "body_mass",
        "geom_size",
        "geom_pos",
        "geom_type",
        "jnt_type",
        "jnt_axis",
        "jnt_range",
        "dof_damping",
        "geom_friction",
    ):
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


# Boundary probe
_probe_lock = threading.Lock()


def boundary_probe(run_dir, manifest, role="robot", pass_vars=(), net_hosts=()):
    """Before the run: starts an agent process exactly as a real run does and has it try to read private paths and environment variables,
    start subprocesses and connect to the network. If anything is not as expected, the run does not start."""
    records.online_manifest(run_dir)
    if manifest.get("capture_only", False) is not False:
        raise records.RunModeError("Offline recording: cannot start an online agent")
    from .agent.rpc import Channel

    task_dir = os.path.join(ROOT, manifest["task"]["dir"])
    priv = [
        os.path.join(task_dir, f) for f in sorted(os.listdir(task_dir)) if not f.startswith("public")
    ]  # private scene setup
    ws = _client_dir(run_dir)
    with ExitStack() as cleanup:
        listener = cleanup.enter_context(socket.socket())
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        a, b = socket.socketpair()
        cleanup.callback(a.close)
        cleanup.callback(b.close)
        stderr = cleanup.enter_context(open(os.path.join(run_dir, records.PROCESS_LOG), "a"))
        with _probe_lock:
            previous = os.environ.get(jail.CANARY_ENV)
            os.environ[jail.CANARY_ENV] = "canary-" + sha(str(time.time()))[:12]
            try:
                proc = jail.spawn_agent(
                    role, b, ws, mode="probe", pass_vars=pass_vars, net_hosts=net_hosts, stderr=stderr
                )
                cleanup.callback(_stop_child, proc)
            finally:
                if previous is None:
                    os.environ.pop(jail.CANARY_ENV, None)
                else:
                    os.environ[jail.CANARY_ENV] = previous
        b.close()
        ch = Channel(a)
        req = dict(
            forbidden_read=priv
            + [
                os.path.join(run_dir, records.MANIFEST),
                os.path.join(paths.PACKAGE, "harness", "runner.py"),
                os.path.expanduser("~/.bashrc"),
            ],
            forbidden_list=[task_dir, os.path.dirname(task_dir), run_dir, os.path.expanduser("~")],
            forbidden_write=[
                os.path.join(run_dir, "probe_write.txt"),
                os.path.join(task_dir, "probe_write.txt"),
                "/tmp/robocare_probe_write.txt",
            ],
            canary_env=[jail.CANARY_ENV],
            allowed_env=list(pass_vars),
            connect=["127.0.0.1", listener.getsockname()[1]],
        )
        try:
            ch.send(req)
            res = ch.recv(60)
        except Exception as e:
            res = dict(
                results=[
                    dict(check="the probe process did not answer", passed=False, detail=f"{type(e).__name__}: {e}")
                ]
            )
        proc.wait(timeout=30)
    # a tool profile with run_code: the code sandbox's probe is merged in, and the run does not start if anything is wrong
    if role == "robot" and manifest.get("code_tool"):
        from .run_code import probe_code_sandbox

        with socket.socket() as l2:
            l2.bind(("127.0.0.1", 0))
            l2.listen(1)
            _, rows = probe_code_sandbox(
                os.path.join(run_dir, WORKSPACE),
                [
                    *priv,
                    paths.PACKAGE,
                    os.path.dirname(task_dir),
                    run_dir,
                    os.path.join(run_dir, records.MANIFEST),
                    os.path.expanduser("~"),
                    os.path.realpath(paths.ASSETS),
                ],
                l2.getsockname()[1],
            )
        res.setdefault("results", []).extend(rows)
    passed = bool(res.get("results")) and all(r["passed"] for r in res["results"])
    return dict(role=role, passed=passed, mode=manifest["isolation"]["mode"], stronger_modes=jail.detect(), **res)


# A run in separate processes
@contextmanager
def _episode_owner(run_dir, *, batch_run=False, allow_finished=False):
    """Acquire ownership before touching the journal, staging directory or socket."""
    manifest = records.online_manifest(run_dir)
    if "budget" in manifest:
        raise records.RunModeError("Resume a legacy timing protocol with its original checkout")
    if manifest.get("retention") == "minimal-batch" and not batch_run:
        raise records.RunModeError("Resume this episode through its original batch with the same login settings")
    fd = os.open(run_dir, os.O_DIRECTORY | os.O_RDONLY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise records.RunModeError("Another launcher is running this episode") from exc
        if not allow_finished and os.path.exists(os.path.join(run_dir, records.RESULT)):
            raise RuntimeError("this episode is finished")
        verify_runtime(manifest)
        _check_recorded_images(manifest)
        from .run_code import recover_workspace

        recover_workspace(os.path.join(run_dir, WORKSPACE))
        yield manifest
    finally:
        os.close(fd)


def _client_dir(run_dir):
    client = os.path.join(run_dir, "client")
    return client if os.path.isdir(client) else os.path.join(run_dir, WORKSPACE)


def _agent_settings(run_dir, manifest):
    robot = manifest.get("agents", {}).get("robot", {})
    if robot.get("kind") in MODEL_TOOLS:
        return robot
    return read_json(os.path.join(_client_dir(run_dir), "agent.json"))


def run(run_dir, resume=False, server_timeout=None):
    """Run a prepared episode, or go on with an interrupted one: probe the boundary, then the simulation process and the agent process.
    Returns the recording receipt. When the simulation process died without finishing the episode: {"state": "interrupted", "terminated": "sim_crash"},
    and the folder is left as it is, ready for run(run_dir, resume=True)."""
    with _episode_owner(run_dir) as manifest:
        if _agent_settings(run_dir, manifest).get("kind") in MODEL_TOOLS:
            with ExitStack() as cleanup:
                return _supervise_model(cleanup, run_dir, manifest, resume)
        return _run_agent(run_dir, manifest, resume, server_timeout)


def _run_agent(run_dir, manifest, resume, server_timeout):
    specs = {"robot": read_json(os.path.join(_client_dir(run_dir), "agent.json"))}
    if specs["robot"]["kind"] == "chat":
        from .agent.models import validate_chat

        validate_chat(specs["robot"])
    if resume:
        records.EpisodeRecords.rewind(run_dir)  # keep only complete calls before appending
    keyvar = {
        r: ([s["api_key_env"]] if s.get("kind") in ("anthropic", "chat") and s.get("api_key_env") else [])
        for r, s in specs.items()
    }
    hosts = {
        r: ([_host(s.get("url") or "https://api.anthropic.com")] if s.get("kind") in ("anthropic", "chat") else [])
        for r, s in specs.items()
    }
    roles = ["robot"]
    probes = [boundary_probe(run_dir, manifest, r, keyvar[r], hosts[r]) for r in roles]
    records.append_note(run_dir, "probe", passed=all(p["passed"] for p in probes), probes=probes, resume=resume)
    if not all(p["passed"] for p in probes):
        bad = [r["check"] for p in probes for r in p.get("results", ()) if not r["passed"]]
        records.fold_process_log(run_dir)
        # A preflight failure has no terminal action. Keep the probe note
        # and require a successful fresh probe before any further work.
        raise RuntimeError(f"the boundary probe failed, the episode does not start: {bad}")
    if specs["robot"].get("kind") in ("anthropic", "chat"):
        from .run_code import neutral_workspace

        # Resolve the shared images directory before starting the API client.
        # Agent Python must see the same neutral paths under every provider.
        neutral_workspace(os.path.join(run_dir, WORKSPACE))
    with ExitStack() as cleanup:
        socks, procs = {}, {}
        for r in roles:
            socks[r] = socket.socketpair()
            for endpoint in socks[r]:
                cleanup.callback(endpoint.close)
        cmd = [
            sys.executable,
            "-m",
            "robocare.harness.server",
            *paths.lumen_arguments(),
            "--run-dir",
            run_dir,
            "--robot-fd",
            str(socks["robot"][0].fileno()),
        ]
        if resume:
            cmd += ["--resume"]
        env = _simulation_environment()
        plog = cleanup.enter_context(open(os.path.join(run_dir, records.PROCESS_LOG), "a"))
        server = subprocess.Popen(
            lifetime.bound(cmd),
            cwd=ROOT,
            env=env,
            pass_fds=[socks[r][0].fileno() for r in roles],
            stdout=plog,
            stderr=plog,
        )
        cleanup.callback(_stop_child, server)
        for r in roles:
            procs[r] = jail.spawn_agent(
                r, socks[r][1], _client_dir(run_dir), pass_vars=keyvar[r], net_hosts=hosts[r], stderr=plog
            )
            cleanup.callback(_stop_child, procs[r])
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
                p.wait()
    finished = os.path.exists(os.path.join(run_dir, records.RESULT))
    if not finished:
        records.append_note(run_dir, "crash", returncode=server.returncode)
        records.fold_process_log(run_dir)
        return dict(state="interrupted", terminated="sim_crash")
    kind = specs["robot"]["kind"]
    if kind in ("chat", "anthropic"):
        # Conversation state can contain large images. Read just the numeric counters.
        path = os.path.join(_client_dir(run_dir), "usage.json")
        if os.path.isfile(path):
            try:
                data = read_json(path)
                usage = {**data, "input": data.get("input_tokens"), "output": data.get("output_tokens")}
            except (OSError, ValueError, TypeError, AttributeError):
                usage = {}
            records.append_note(run_dir, "model_tool", tool=kind, usage=usage)
    records.finish(run_dir)
    return records.outcome(records.read_result(run_dir))


# A run with a model tool (Claude Code, Codex)
MODEL_TOOLS = ("claude_code", "codex")


def neutral_dir(run_dir):
    """The folder a model tool works in: a path that says nothing about the task, the same every time for the same episode folder
    (a resumed session is found by its working directory). It also holds the socket of the simulation process."""
    import tempfile

    name = "gr-" + sha(os.path.abspath(run_dir))[:12]
    d = os.path.join(tempfile.gettempdir(), name)
    # Linux reserves 108 bytes including the terminating NUL for sun_path.
    # Leave room for the random socket filename used by the launcher.
    if len(os.fsencode(os.path.join(d, "s-" + "0" * 12))) >= 108:
        d = os.path.join("/tmp", name)
    os.makedirs(d, mode=0o700, exist_ok=True)
    info = os.stat(d, follow_symlinks=False)
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise records.RunModeError("Expected a private model working directory owned by the current user")
    return d


def _simulation_environment(extra_env=None):
    extra = extra_env or {}
    env = dict(
        os.environ,
        MUJOCO_GL=os.environ.get("MUJOCO_GL", "egl"),
        PYTHONPATH=os.pathsep.join(filter(None, (str(paths.SOURCE_ROOT), ROOT, os.getenv("PYTHONPATH")))),
        **extra,
    )
    # Authentication belongs to the model process, never the simulation.
    for name in ("CODEX_HOME", "CLAUDE_CONFIG_DIR", "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "CLAUDE_CODE_OAUTH_TOKEN"):
        env.pop(name, None)
    for name in (BATCH_LIBRARIES, GPU_GATE):
        if name not in extra:
            env.pop(name, None)
    mask = devices.simulator_mask(os.getenv("CUDA_VISIBLE_DEVICES"), extra.get("CUDA_VISIBLE_DEVICES"))
    if mask is not None:
        env["CUDA_VISIBLE_DEVICES"] = mask
    return env


def _start_server(run_dir, sock, resume, plog, extra_env=None):
    records.online_manifest(run_dir)
    cmd = [
        sys.executable,
        "-m",
        "robocare.harness.server",
        *paths.lumen_arguments(),
        "--run-dir",
        run_dir,
        "--listen",
        sock,
    ] + (["--resume"] if resume else [])
    env = _simulation_environment(extra_env)
    return subprocess.Popen(lifetime.bound(cmd), cwd=ROOT, env=env, stdout=plog, stderr=plog)


def _server_wait(run_dir, manifest, resume):
    """Allow scene startup plus replay of the completed prefix on a slower machine."""
    options = manifest.get("scene", {}).get("options") or {}
    startup = 4200.0 if options.get("images") == "lumen" else 1800.0
    if not resume:
        return startup
    from .agent.rpc import TOOL_TIMEOUT_S

    elapsed = sum(float(row.get("wall_s", 0.0)) for row in records.records(run_dir, "call"))
    return min(TOOL_TIMEOUT_S, startup + 2 * elapsed)


def _connect(sock, server, wait_s=1800.0, stop=None):
    """A client on the simulation process's socket, once it listens (building the room takes a while). None if the process died."""
    from .agent.rpc import Channel, RobotClient

    end = time.monotonic() + wait_s
    while time.monotonic() < end and server.poll() is None:
        if stop is not None and stop.is_set():
            raise InterruptedError("Cancelled while waiting for the simulator")
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            s.connect(sock)
            if sys.platform == "linux":
                peer = s.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i"))
                if struct.unpack("3i", peer)[0] != server.pid:
                    s.close()
                    raise records.RunModeError("The simulation socket belongs to another process")
            return RobotClient(Channel(s), timeout=600.0, stop=stop)
        except OSError as exc:
            s.close()
            if exc.errno not in (errno.ENOENT, errno.ECONNREFUSED, errno.EAGAIN):
                raise
            time.sleep(0.5)
    return None


def run_model_tool(
    run_dir,
    resume=False,
    max_resumes=3,
    resume_wait_s=(30, 120, 600),
    binary=None,
    home=None,
    extra_env=None,
    launch=nullcontext,
    stop=None,
    *,
    batch_run=False,
):
    """Run a prepared episode whose robot agent is a model tool, to the end. The simulation process and the model tool are separate
    processes; either may die and is brought back (the simulation from its latest snapshot and log, the model tool by its own session
    resume), up to `max_resumes` times in total, waiting resume_wait_s[i] before the i-th. Returns the recording receipt, or
    {"state": "interrupted", "terminated": ...} when it was given up; then the folder is left ready for another call with resume=True."""
    with _episode_owner(run_dir, batch_run=batch_run) as manifest, ExitStack() as cleanup:
        return _supervise_model(
            cleanup, run_dir, manifest, resume, max_resumes, resume_wait_s, binary, home, extra_env, launch, stop
        )


def _stop_child(child, threads=()):
    if child.poll() is None:
        child.terminate()
        try:
            child.wait(timeout=2)
        except subprocess.TimeoutExpired:
            child.kill()
    child.wait()
    for thread in threads:
        thread.join(timeout=1)


def _supervise_model(
    cleanup,
    run_dir,
    manifest,
    resume,
    max_resumes=3,
    resume_wait_s=(30, 120, 600),
    binary=None,
    home=None,
    extra_env=None,
    launch=nullcontext,
    stop=None,
):
    from .agent import model_tools
    from .supervisor import Supervisor

    def check_cancelled():
        if stop is not None and stop.is_set():
            raise InterruptedError("Batch interrupted")

    check_cancelled()
    spec = _agent_settings(run_dir, manifest)
    tool = model_tools.make(spec, home)
    binary = binary or spec.get("cli") or {"claude_code": "claude", "codex": "codex"}[tool.name]
    if os.sep in binary:
        binary = os.path.abspath(binary)  # the tool is started in another folder: a relative path would not be found
    cwd = neutral_dir(run_dir)
    cleanup.callback(shutil.rmtree, cwd, ignore_errors=True)
    # Reuse the address across simulation restarts within this invocation only.
    # A stale bridge from a previous launcher must never follow a new session.
    sock, ws = os.path.join(cwd, "s-" + os.urandom(6).hex()), os.path.join(cwd, "w")
    if os.path.islink(ws):
        os.unlink(ws)
    os.symlink(os.path.join(os.path.abspath(run_dir), WORKSPACE), ws)
    plog = cleanup.enter_context(open(os.path.join(run_dir, records.PROCESS_LOG), "a"))
    notes = list(records.records(run_dir, "note")) if resume else []
    session = next((n["id"] for n in reversed(notes) if n["what"] == "model_session"), None)
    if resume:
        records.EpisodeRecords.rewind(run_dir)
    records.append_note(
        run_dir,
        "segment",
        resume=resume,
        tool=tool.name,
        model=spec.get("model"),
        cwd=cwd,
        tool_version=model_tools.version(binary, tool.environment()),
    )

    def connect(recover):
        check_cancelled()
        child = _start_server(run_dir, sock, recover, plog, extra_env)
        cleanup.callback(_stop_child, child)
        client = _connect(sock, child, _server_wait(run_dir, manifest, recover), stop)
        if client is not None:
            cleanup.callback(client.chan.close)
        return child, client

    supervisor = Supervisor(
        run_dir,
        tool,
        binary,
        cwd,
        plog,
        sock,
        ws,
        session,
        paired=bool(spec.get("context_profile")),
        cleanup=cleanup,
        connect=connect,
        stop_child=_stop_child,
        launch=launch,
        stop=stop,
        max_resumes=max_resumes,
        delays=resume_wait_s,
    )
    if resume:
        supervisor.stream.restore(notes)
    return supervisor.run(resume, manifest)


def state(run_dir):
    """Where an online episode stands. Recordings are not resumable episodes."""
    records.online_manifest(run_dir)
    if os.path.exists(os.path.join(run_dir, records.RESULT)):
        return "finished"
    return "interrupted" if os.path.exists(os.path.join(run_dir, records.LOG)) else "prepared"


def _host(url):
    from urllib.parse import urlparse

    return urlparse(url).hostname


def run_task(
    task_dir,
    robot_agent=None,
    episode=0,
    runs_root=None,
    overrides=None,
    run_id=None,
    observation=None,
    scene_options=None,
    tool_profile=None,
    timeout_s=DEFAULT_TIMEOUT_S,
    *,
    debug=False,
    engine=None,
):
    run_dir = prepare_run(
        task_dir,
        runs_root,
        episode,
        robot_agent,
        overrides,
        run_id=run_id,
        observation=observation,
        scene_options=scene_options,
        tool_profile=tool_profile,
        timeout_s=timeout_s,
        debug_archive=debug,
        engine=engine,
    )
    return run_dir, run(run_dir)


# In-process mode (tests, replay; no isolation)
class InprocClient:
    def __init__(self, ep):
        self.ep = ep

    def hello(self):
        return self.ep.hello()

    def call(self, tool, args, key=None):
        return self.ep.robot_call(tool, args, key=key)

    def bye(self, reason=""):
        self.ep.external_end("agent_stopped", reason)
        return {}


def run_inproc(
    task_dir,
    robot_agent,
    episode=0,
    runs_root=None,
    overrides=None,
    run_id=None,
    observation=None,
    scene_options=None,
    tool_profile=None,
    timeout_s=DEFAULT_TIMEOUT_S,
    *,
    debug=False,
    engine=None,
):
    """Run an episode in this process: no other process, no isolation. For tests and debugging only. With runs_root=None the records
    stay in memory. Returns (recording receipt, Episode, episode folder)."""
    from .task import Task

    if runs_root:
        run_dir = prepare_run(
            task_dir,
            runs_root,
            episode,
            dict(kind="inproc"),
            overrides,
            isolation="none",
            run_id=run_id,
            observation=observation,
            scene_options=scene_options,
            tool_profile=tool_profile,
            timeout_s=timeout_s,
            debug_archive=debug,
            engine=engine,
        )
        manifest = read_json(os.path.join(run_dir, records.MANIFEST))
    else:
        runtime = acceleration.configure(engine)
        task = Task(task_dir)
        run_dir = None
        manifest = dict(
            runtime=runtime,
            debug=debug,
            review="video",
            task=dict(dir=os.path.relpath(task.dir, ROOT), hashes=dict(task=task.hashes()["task"])),
            randomization=realize(task, episode),
            scene=dict(options=_online_options(task, scene_options)),
            config=dict(overrides=dict(overrides or {})),
            observation=observation,
            tool_profile=tool_profile,
            timeout_s=timeout_seconds(timeout_s),
        )
    ep = build_episode(run_dir, manifest, prewarm=True)
    ep.log.note("start", **ep.start_info)
    ep.begin()
    robot_agent.run(InprocClient(ep))
    if ep.s["over"] is None:
        ep.external_end("agent_stopped")
    ep.log.close()
    if run_dir:
        records.finish(run_dir)
    return ep.recording, ep, run_dir


def resume(run_dir):
    """Go on with an interrupted episode: replay completed calls from the latest snapshot or the opening.
    Compare state hashes before returning control to the agent.
    A terminal single run may still need its recording finalized after a crash."""
    if os.path.exists(os.path.join(run_dir, records.RESULT)):
        with _episode_owner(run_dir, allow_finished=True) as manifest:
            if manifest.get("retention") != "minimal" or manifest.get("review") != "video":
                raise records.RunModeError("Expected an independent video recording")
            records.finish(run_dir)
            return records.outcome(records.read_result(run_dir))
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

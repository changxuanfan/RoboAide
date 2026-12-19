"""The batch configuration: what to run and how to run it on this machine. Read, validate, freeze.

A batch is described by one YAML file (see docs/running.md for the scope of this checkout):

    name: pilot-01
    engine: rm                       # or official, fixed across the batch
    scene: s01
    select:   {tasks: all, robots: all, models: [opus], episodes: 3}       what to run; frozen when the batch starts
    models:   {opus: {harness: claude_code, model: claude-opus-5-5, effort: high}}
    machine:  {parallel: 4, threads: 1, gpu: 0, ...}                       how to run it here; may be replaced when a batch moves
    dev:      {...}                                                         development knobs; using any marks the batch not formal

For the public development requests of one scene use `select: {tasks: primary, models: [opus]}`
and `dev: {profile: standard}`. The catalog fixes one robot and opening per request.

Settings fall into four kinds and only two of them are in this file:
  - what the benchmark IS (physics, image sizes, the 24 h budget, the tools) is in the repository and cannot be set here;
  - what to run (`select`, `models`) and how to run it on this machine (`machine`) are set here;
  - model tools use their own login. Credentials do not belong in the batch configuration.

Rules this module enforces:
  - an unknown key is an error, at every level: a typo must not silently become a default;
  - `freeze()` writes every effective value, including the defaults that were not written out, to <batch folder>/batch.json; a batch that
    is continued reads only that file, so later edits of the YAML do not change it;
  - continuing a batch may replace `machine` (another machine, another parallelism) but never `scene`, `select`, `models` or `dev`;
  - anything under `dev` makes the batch not formal (`formal: false` in the frozen file); the stand-in robot is only allowed there;
  - none of these settings is read from an environment variable.
"""
import copy
import json
import os
import re
from pathlib import Path

HARNESSES = ("claude_code", "codex")
RENDER_DEVICES = ("auto", "optix", "cuda", "cpu")  # auto prefers OptiX then CUDA; CPU is explicit
STAND_IN = "standin"
IMAGE_MODES = ("blender", "lumen", "mujoco", "mujoco_proxy")
PROXY_SCENES = ("s02", "s06", "home")
NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,62}$")

MACHINE_DEFAULTS = dict(
    parallel=1,                     # episodes running at the same time
    threads=1,                      # simulation threads per episode (bit-identical to one thread)
    gpu=0,                          # GPU index for rendering, or a list of indices to spread the episodes over
    render_device="auto",
    render_cache=None,             # set a directory only to reuse render libraries during development
    render_cache_gb=80,             # how much the shard libraries may take; beyond it the ones used longest ago are removed
    runs_dir="runs",                # relative paths are relative to the repository
    cache_dir=".cache",
    claude="claude",                # where the Claude Code command is
    codex="codex",                  # where the Codex command is
    model_home="own",               # own: the model tools log in once in their own folders under cache_dir, apart from the user's
                                    # personal Claude Code and Codex history; user: use the user's own login and history
    max_resumes=3,                  # automatic resumes of one episode after a crash or an outage
    resume_wait_s=[30, 120, 600],   # wait before the 1st, 2nd, 3rd... resume (the last value repeats)
    wall_limit_h=96.0,              # loose wall-clock backstop per episode; hitting it voids the episode, it is not a loss
)
SELECT_DEFAULTS = dict(tasks="all", robots="all", models=None, episodes=1)
DEV_KEYS = dict(
    rgb_samples=int,
    realtime=bool,
    debug=bool,                     # retain the requested RGB and depth files in Debug
    depth_archive=str,              # quantized: convert depth copies at final sealing, never live observations
    robot=str,                      # e.g. the stand-in robot, for checks of the task files
    images=str,                     # another image back end
    profile=str,                    # a tool profile other than the task's
    budget_h=(int, float),          # another budget than the benchmark's 24 h
    set=dict,                       # overrides of scene constants
)
TOP_KEYS = ("name", "engine", "scene", "select", "models", "machine", "dev")
FROZEN_KEYS = ("engine", "runtime", "scene", "select", "models", "dev")                  # may never change once a batch exists


class ConfigError(ValueError):
    """The configuration is wrong. `problems` is a list of (where, what) pairs; all of them are reported at once."""

    def __init__(self, problems):
        self.problems = list(problems)
        super().__init__("batch configuration: " + "; ".join(f"{w}: {m}" for w, m in self.problems))


def _unknown(section, given, allowed, problems):
    for k in given:
        if k not in allowed:
            problems.append((f"{section}.{k}" if section else str(k), f"unknown key (allowed: {', '.join(sorted(allowed))})"))


def _is_int(v, lo):
    return isinstance(v, int) and not isinstance(v, bool) and v >= lo


def _names(value, known, where, problems):
    """`all` or a list of names out of `known` -> the list, in the order of `known` for `all` and as written otherwise."""
    if value == "all":
        if not known:
            problems.append((where, "no names available for this selection"))
        return list(known)
    if not (isinstance(value, list) and value and all(isinstance(x, str) for x in value)):
        problems.append((where, "must be `all` or a non-empty list of names"))
        return []
    if len(set(value)) != len(value):
        problems.append((where, "a name is listed twice"))
    for x in value:
        if x not in known:
            problems.append((where, f"no such name: {x!r} (known: {', '.join(known)})"))
    return list(value)


def debug_mode(cfg):
    dev = cfg["dev"]
    return dev.get("debug", "depth_archive" in dev)


def depth_archive(cfg):
    """Missing is the unmarked legacy format. Never infer opt-in from the machine or an episode folder."""
    mode = cfg["dev"].get("depth_archive", "raw")
    if mode not in ("raw", "quantized") or (mode == "quantized" and cfg["formal"] is not False):
        raise ConfigError([("dev.depth_archive", "expected raw or quantized (development only)")])
    return mode


def selection_problems(tasks, calibration, formal):
    """Keep explicitly requested calibration cases in their own development batch."""
    if any(name in calibration for name in tasks):
        if formal:
            yield ("select.tasks", "calibration tasks require an explicit task list and a nonempty dev section")
        if any(name not in calibration for name in tasks):
            yield ("select.tasks", "run calibration tasks separately from legacy comparisons")
        ids = [calibration[name] for name in tasks if name in calibration]
        if len(ids) != len(set(ids)):
            yield ("select.tasks", "two revisions of the same service cannot share a batch")


def _primary(scene, tasks):
    """Resolve the catalog assignments once, including task folders whose names differ from their service IDs."""
    from .. import catalog
    from .task import current_services

    try:
        rows = [r for r in catalog.requests() if r["scene"] == scene]
    except (OSError, ValueError) as exc:
        raise ConfigError([("select.tasks", f"cannot verify public catalog: {exc}")]) from exc
    assigned = {Path(r["file"]).parent.name: r for r in rows}
    if not rows or current_services(scene, tasks) != {t: r["id"] for t, r in assigned.items()}:
        raise ConfigError([("select.tasks", "primary requires the current task folders for every catalog request in the scene")])
    if any(type(r["ordinal"]) is not int or not 0 <= r["ordinal"] < r["starts"] for r in rows):
        raise ConfigError([("select.tasks", "invalid primary opening in the public catalog")])
    return [dict(task=t, robot=r["robot"], episode=r["ordinal"]) for t, r in assigned.items()]


def validate(raw, known_tasks, known_robots):
    """Check a configuration as read from YAML and return the effective one: every key present, defaults filled in, `all` expanded.
    known_tasks / known_robots: the names that exist for the scene (the caller looks them up; this module does not import the scene).
    Raises ConfigError listing every problem."""
    problems = []
    if not isinstance(raw, dict):
        raise ConfigError([("", "the file must be a mapping")])
    _unknown("", raw, TOP_KEYS, problems)
    cfg = dict(name=raw.get("name"), scene=raw.get("scene", "s01"))
    if "engine" in raw and raw["engine"] not in ("rm", "official"):
        problems.append(("engine", "must be rm or official"))
    if not (isinstance(cfg["name"], str) and NAME_RE.match(cfg["name"])):
        problems.append(("name", "required: lower-case letters, digits, - and _, starting with a letter or digit, at most 63 characters"))
    if not (isinstance(cfg["scene"], str) and NAME_RE.match(cfg["scene"])):
        problems.append(("scene", "must be a scene id such as s01 (benchmark/scenes.yaml)"))

    dev_raw = raw.get("dev") or {}
    dev = {}
    if not isinstance(dev_raw, dict):
        problems.append(("dev", "must be a mapping"))
        dev_raw = {}
    _unknown("dev", dev_raw, DEV_KEYS, problems)
    for k, typ in DEV_KEYS.items():
        if k in dev_raw:
            if (typ is not bool and isinstance(dev_raw[k], bool)) or not isinstance(dev_raw[k], typ):
                problems.append((f"dev.{k}", "wrong type"))
            else:
                dev[k] = copy.deepcopy(dev_raw[k])

    if dev.get("debug") is False and "depth_archive" in dev:
        problems.append(("dev.depth_archive", "requires debug mode"))
    if dev.get("depth_archive", "raw") not in ("raw", "quantized"):
        problems.append(("dev.depth_archive", "must be raw or quantized"))
    if "images" in dev and dev["images"] not in IMAGE_MODES:
        problems.append(("dev.images", f"must be one of {IMAGE_MODES}"))
    if dev.get("images") == "mujoco_proxy" and cfg["scene"] not in PROXY_SCENES:
        problems.append(("dev.images", "mujoco_proxy is a development diagnostic for S02, S06 and HOME only"))
    if "realtime" in dev and dev.get("images") != "lumen":
        problems.append(("dev.realtime", "requires Lumen images"))
    if "rgb_samples" in dev and (dev.get("images") != "blender" or not _is_int(dev["rgb_samples"], 1) or dev["rgb_samples"] > 6):
        problems.append(("dev.rgb_samples", "requires Blender and an integer from 1 to 6"))
    models_raw = raw.get("models")
    models = {}
    if not (isinstance(models_raw, dict) and models_raw):
        problems.append(("models", "required: at least one entry `<key>: {harness: ..., model: ...}`"))
        models_raw = {}
    for key, m in models_raw.items():
        where = f"models.{key}"
        if not (isinstance(key, str) and NAME_RE.match(key)):
            problems.append((where, "the key must be a short lower-case name"))
        if not isinstance(m, dict):
            problems.append((where, "must be a mapping"))
            continue
        _unknown(where, m, ("harness", "model", "effort"), problems)
        if m.get("harness") not in HARNESSES:
            problems.append((where + ".harness", f"must be one of {', '.join(HARNESSES)}"))
        if not (isinstance(m.get("model"), str) and m["model"]):
            problems.append((where + ".model", "required: the model id"))
        if "effort" in m and not (isinstance(m["effort"], str) and m["effort"]):
            problems.append((where + ".effort", "must be a word such as high"))
        models[key] = dict(harness=m.get("harness"), model=m.get("model"), effort=m.get("effort"))

    sel_raw = raw.get("select")
    if not isinstance(sel_raw, dict):
        problems.append(("select", "required: {tasks, robots, models, episodes}"))
        sel_raw = {}
    _unknown("select", sel_raw, (*SELECT_DEFAULTS, "primary_ids"), problems)
    if "primary_ids" in sel_raw and sel_raw.get("tasks") != "primary":
        problems.append(("select.primary_ids", "requires tasks: primary"))
    sel = dict(SELECT_DEFAULTS, **{k: v for k, v in sel_raw.items() if k in SELECT_DEFAULTS})
    robots_known = list(known_robots) + ([STAND_IN] if dev.get("robot") == STAND_IN else [])
    from .task import DEVELOPMENT, current_services
    calibration = DEVELOPMENT.get(cfg["scene"], {}) if isinstance(cfg["scene"], str) else {}
    # Adding calibration tasks must never expand an existing batch, including a development batch.
    tasks = [name for name in known_tasks if sel["tasks"] != "all" or name not in calibration]
    primary = None
    if sel["tasks"] == "primary":
        for key in ("robots", "episodes"):
            if key in sel_raw:
                problems.append((f"select.{key}", "omit this key; primary uses the catalog assignment"))
        if "robot" in dev:
            problems.append(("dev.robot", "primary cannot override the catalog robot"))
        primary = _primary(cfg["scene"], tasks)
        if "primary_ids" in sel_raw:
            by_id = {row["task"]: row for row in primary}
            selected = _names(sel_raw["primary_ids"], list(by_id), "select.primary_ids", problems)
            primary = [by_id[t] for t in selected if t in by_id]
        sel["tasks"] = [row["task"] for row in primary]
        sel["robots"] = list(dict.fromkeys(row["robot"] for row in primary))
    elif sel["tasks"] == "services" and isinstance(cfg["scene"], str):
        tasks = list(current_services(cfg["scene"], tasks))
        sel["tasks"] = "all"
    select = dict(tasks=_names(sel["tasks"], tasks, "select.tasks", problems),
                  robots=[dev["robot"]] if "robot" in dev else _names(sel["robots"], list(known_robots), "select.robots", problems),
                  models=_names(sel["models"] if sel["models"] is not None else "all", list(models), "select.models", problems),
                  episodes=sel["episodes"])
    if primary is not None:
        select["primary"] = primary
    if primary is not None and not dev:
        problems.append(("select.tasks", "primary requires a nonempty dev section"))
    else:
        problems.extend(selection_problems(select["tasks"], calibration, not dev))
    if "robot" in dev and dev["robot"] not in robots_known:
        problems.append(("dev.robot", f"no such robot: {dev['robot']!r}"))
    if "robot" in dev and "robots" in sel_raw:
        problems.append(("select.robots", "leave it out when dev.robot is set"))
    if not _is_int(select["episodes"], 1):
        problems.append(("select.episodes", "must be a whole number, at least 1"))

    mach_raw = raw.get("machine") or {}
    if not isinstance(mach_raw, dict):
        problems.append(("machine", "must be a mapping"))
        mach_raw = {}
    machine = _machine(mach_raw, problems)
    if machine["render_device"] == "cpu" and dev.get("images") != "blender":
        problems.append(("machine.render_device", "cpu requires dev.images: blender"))

    if problems:
        raise ConfigError(problems)
    return dict(name=cfg["name"], engine=raw.get("engine"), scene=cfg["scene"], select=select, models=models, machine=machine, dev=dev, formal=not dev)


def _machine(mach_raw, problems):
    _unknown("machine", mach_raw, MACHINE_DEFAULTS, problems)
    m = dict(copy.deepcopy(MACHINE_DEFAULTS), **{k: copy.deepcopy(v) for k, v in mach_raw.items() if k in MACHINE_DEFAULTS})
    for k, lo in (("parallel", 1), ("threads", 1), ("max_resumes", 0)):
        if not _is_int(m[k], lo):
            problems.append((f"machine.{k}", f"must be a whole number, at least {lo}"))
    g = m["gpu"]
    if not (_is_int(g, 0) or (isinstance(g, list) and g and all(_is_int(x, 0) for x in g))):
        problems.append(("machine.gpu", "must be a GPU index or a list of indices"))
    if m["render_device"] not in RENDER_DEVICES:
        problems.append(("machine.render_device", f"must be one of {', '.join(RENDER_DEVICES)}"))
    if m["model_home"] not in ("own", "user"):
        problems.append(("machine.model_home", "must be own or user"))
    if not (isinstance(m["render_cache_gb"], (int, float)) and not isinstance(m["render_cache_gb"], bool) and m["render_cache_gb"] >= 4):
        problems.append(("machine.render_cache_gb", "must be a number of gigabytes, at least 4"))
    if m["render_cache"] is not None and not (isinstance(m["render_cache"], str) and m["render_cache"]):
        problems.append(("machine.render_cache", "must be a directory or null"))
    for k in ("runs_dir", "cache_dir", "claude", "codex"):
        if not (isinstance(m[k], str) and m[k]):
            problems.append((f"machine.{k}", "must be a path or a command name"))
    w = m["resume_wait_s"]
    if not (isinstance(w, list) and w and all(isinstance(x, (int, float)) and not isinstance(x, bool) and x >= 0 for x in w)):
        problems.append(("machine.resume_wait_s", "must be a non-empty list of seconds"))
    if isinstance(m["wall_limit_h"], bool) or not isinstance(m["wall_limit_h"], (int, float)) or m["wall_limit_h"] <= 0:
        problems.append(("machine.wall_limit_h", "must be a positive number of hours"))
    return m


def with_machine(cfg, overrides):
    """The configuration with some `machine` values replaced (command-line overrides, or another machine's section). Validated."""
    problems = []
    machine = _machine(dict(cfg["machine"], **overrides), problems)
    if machine["render_device"] == "cpu" and cfg["dev"].get("images") != "blender":
        problems.append(("machine.render_device", "cpu requires dev.images: blender"))
    if problems:
        raise ConfigError(problems)
    return dict(cfg, machine=machine)


def load(path, known_tasks, known_robots, machine_overrides=None):
    """Read and validate a batch YAML file."""
    import yaml
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    cfg = validate(raw, known_tasks, known_robots)
    return with_machine(cfg, machine_overrides) if machine_overrides else cfg


def episodes(cfg):
    """The episodes of a batch, in a fixed order: [{task, robot, model, episode}], episode counted from 0. The random variation of an
    episode follows from (task, episode) alone and cannot be configured."""
    sel = cfg["select"]
    if "primary" in sel:
        return [dict(row, model=m) for row in sel["primary"] for m in sel["models"]]
    return [dict(task=t, robot=r, model=m, episode=e)
            for t in cfg["select"]["tasks"] for r in cfg["select"]["robots"] for m in cfg["select"]["models"] for e in range(cfg["select"]["episodes"])]


def episode_name(ep):
    """Folder name of one episode inside the batch folder. Only the simulation side sees it; the model's workspace is elsewhere."""
    return f"{ep['task']}__{ep['robot']}__{ep['model']}__{ep['episode']:02d}"


def batch_dir(cfg, root):
    d = cfg["machine"]["runs_dir"]
    return os.path.join(d if os.path.isabs(d) else os.path.join(root, d), cfg["name"])


def freeze(cfg, folder, release=None, check_only=False):
    """Write the effective configuration to <folder>/batch.json when the batch starts. If the file exists the batch is being
    continued: everything except `machine` must be the same as what is frozen (otherwise ConfigError), and `machine` is replaced.
    Each (re)start is appended to `segments` with the machine section it used. Returns the frozen dict."""
    mode = depth_archive(cfg)
    path = os.path.join(folder, "batch.json")
    seg = dict(machine=cfg["machine"])
    if os.path.exists(path):
        old = load_frozen(folder)
        diff = [k for k in ("name", "formal") + FROZEN_KEYS if old.get(k) != cfg.get(k)]
        if diff:
            raise ConfigError([(k, "differs from the frozen batch; a batch cannot change what it runs once started") for k in diff])
        if release is not None and old.get("release") != release:
            raise ConfigError([("release", "the benchmark version differs from the one this batch was started with")])
        frozen = dict(old, machine=cfg["machine"], segments=old.get("segments", []) + [seg])
    else:
        if mode == "quantized" and os.path.isdir(folder) and os.listdir(folder):
            raise ConfigError([("dev.depth_archive", "start a new batch; refusing to adopt an unfrozen directory")])
        frozen = dict(name=cfg["name"], engine=cfg.get("engine"), runtime=cfg.get("runtime"), scene=cfg["scene"], formal=cfg["formal"], release=release, select=cfg["select"], models=cfg["models"],
                      dev=cfg["dev"], machine=cfg["machine"], segments=[seg])
    if check_only:                  # validate before probing a model or recording a new segment
        return frozen
    os.makedirs(folder, exist_ok=True)
    tmp = path + f".{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(frozen, f, ensure_ascii=False, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return frozen


def load_frozen(folder):
    """The frozen configuration of an existing batch (the only thing a continued batch reads)."""
    with open(os.path.join(folder, "batch.json"), encoding="utf-8") as f:
        return json.load(f)


def plan_text(cfg):
    """What `--dry-run` prints: the effective values and the number of episodes."""
    from .task import scene_label
    eps = episodes(cfg)
    sel = cfg["select"]
    if "primary" in sel:
        plan = f"{len(sel['primary'])} primary requests (assigned robot and opening) x {len(sel['models'])} models"
    else:
        plan = f"{len(sel['tasks'])} tasks x {len(sel['robots'])} robots x {len(sel['models'])} models x {sel['episodes']} episodes"
    lines = [f"batch {cfg['name']}  scene {scene_label(cfg['scene'])}  {'formal' if cfg['formal'] else 'NOT formal (dev section used)'}",
             f"  {plan} = {len(eps)} episodes"]
    for k, m in cfg["models"].items():
        lines.append(f"  model {k}: {m['harness']} {m['model']}" + (f" effort {m['effort']}" if m.get("effort") else ""))
    lines += [f"  engine: {cfg.get('engine') or 'rm'}"]
    lines += [f"  machine.{k}: {v}" for k, v in cfg["machine"].items()]
    lines += [f"  dev.{k}: {v}" for k, v in cfg["dev"].items()]
    return "\n".join(lines)

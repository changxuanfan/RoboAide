"""Validate per-scene batch settings and freeze the effective plan in batch.json.

The public launcher resolves user settings before calling this layer. A resumed
batch keeps its task selection, models, timing, runtime, release and login mode.
Each restart records its machine settings in a separate segment. See docs/running.md.
"""

import copy
import math
import os
import re
from pathlib import Path

from .. import acceleration
from ..render import DEFAULT_LUMEN_CACHE_GIB
from . import rules
from .agent import PAIRED_CONTEXT
from .agent.serialization import read_json, write_json
from .timing import DEFAULT_TIMEOUT_S, timeout_seconds

HARNESSES = ("claude_code", "codex")
SUITE_MODEL = "gpt-6.3-astra"
SUITE_EFFORT = "high"
RENDER_DEVICES = ("auto",)
STAND_IN = "standin"
IMAGE_MODES = ("lumen", "mujoco", "mujoco_proxy")
PROXY_SCENES = ("s02", "s06", "home")
NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,62}$")

MACHINE_DEFAULTS = dict(
    parallel=1,  # episodes running at the same time
    threads="auto",  # total including the caller
    gpu="auto",  # GPU index for rendering, or a list of indices to spread the episodes over
    render_device="auto",
    render_cache=None,  # set a directory only to reuse render libraries during development
    render_cache_gb=DEFAULT_LUMEN_CACHE_GIB,
    runs_dir="runs",  # relative paths are relative to the repository
    cache_dir=".cache",
    claude="claude",  # where the Claude Code command is
    codex="codex",  # where the Codex command is
    model_home="own",  # own: the model tools log in once in their own folders under cache_dir, apart from the user's
    # personal Claude Code and Codex history; user: use the user's own login and history
    max_resumes=3,  # automatic resumes of one episode after a crash or an outage
    resume_wait_s=[30, 120, 600],  # wait before the 1st, 2nd, 3rd... resume (the last value repeats)
)
SELECT_DEFAULTS = dict(tasks="all", robots="all", models=None, episodes=1)
DEV_KEYS = dict(
    realtime=bool,
    step_wall_us=int,
    full_home=bool,
    debug=bool,  # retain the requested RGB and depth files in Debug
    depth_archive=str,  # quantized: convert depth copies at final sealing, never live observations
    robot=str,  # e.g. the stand-in robot, for checks of the task files
    images=str,  # another image back end
    profile=str,  # a tool profile other than the task's
    set=dict,  # overrides of scene constants
)
TOP_KEYS = ("timeout_s", "name", "engine", "scene", "select", "models", "machine", "dev")
FROZEN_KEYS = (
    "timeout_s",
    "engine",
    "runtime",
    "scene",
    "select",
    "models",
    "dev",
)  # may never change once a batch exists


class ConfigError(ValueError):
    """The configuration is wrong. `problems` is a list of (where, what) pairs; all of them are reported at once."""

    def __init__(self, problems):
        self.problems = list(problems)
        super().__init__("batch configuration: " + "; ".join(f"{w}: {m}" for w, m in self.problems))


def load_batch(path):
    """Use safe YAML and report duplicate settings before applying CLI overrides."""
    import yaml

    class BatchLoader(yaml.SafeLoader):
        def construct_mapping(self, node, deep=False):
            seen = set()
            for key_node, _ in node.value:
                key = self.construct_object(key_node)
                if not isinstance(key, str):
                    raise ConfigError([("line " + str(key_node.start_mark.line + 1), "expected a string key")])
                if key in seen:
                    raise ConfigError([(key, "duplicate YAML key at line " + str(key_node.start_mark.line + 1))])
                seen.add(key)
            return super().construct_mapping(node, deep)

    with open(path, encoding="utf-8") as stream:
        return yaml.load(stream, Loader=BatchLoader)


def _unknown(section, given, allowed, problems):
    for k in given:
        if k not in allowed:
            problems.append(
                (f"{section}.{k}" if section else str(k), f"unknown key (allowed: {', '.join(sorted(allowed))})")
            )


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
    for name in tasks:
        if re.fullmatch(r"[dx]0[1-6]-[0-9]{2}", name, re.IGNORECASE):
            yield ("select.tasks", f"retired request {name!r} cannot run in this release")
    if any(name in calibration for name in tasks):
        if formal:
            yield ("select.tasks", "calibration tasks require an explicit task list and a nonempty dev section")
        if any(name not in calibration for name in tasks):
            yield ("select.tasks", "run calibration tasks separately from legacy comparisons")
        ids = [calibration[name] for name in tasks if name in calibration]
        if len(ids) != len(set(ids)):
            yield ("select.tasks", "two revisions of the same service cannot share a batch")


def _primary(scene, tasks):
    """Resolve the catalog assignments once, before freezing the batch."""
    from .. import catalog
    from .task import current_services

    try:
        rows = [r for r in catalog.requests() if r["scene"] == scene]
    except (OSError, ValueError) as exc:
        raise ConfigError([("select.tasks", f"cannot verify public catalog: {exc}")]) from exc
    assigned = {Path(r["file"]).parent.name: r for r in rows}
    if not rows or current_services(scene, tasks) != {t: r["id"] for t, r in assigned.items()}:
        raise ConfigError(
            [("select.tasks", "primary requires the current task folders for every catalog request in the scene")]
        )
    if any(type(r["ordinal"]) is not int or not 0 <= r["ordinal"] < r["starts"] for r in rows):
        raise ConfigError([("select.tasks", "invalid primary opening in the public catalog")])
    return [dict(task=t, robot=r["robot"], episode=r["ordinal"]) for t, r in assigned.items()]


def _development(raw, scene, problems):
    dev_raw = raw.get("dev", {})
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

    if "profile" in dev:
        expected = "standin_skills" if dev.get("robot") == STAND_IN else "standard"
        if dev["profile"] != expected:
            problems.append(("dev.profile", f"expected {expected} for this robot"))
    for key, value in dev.get("set", {}).items():
        if key in ("timeout_s", "episode_budget_s", "wall_cap_s", "agent_timeout_s"):
            problems.append((f"dev.set.{key}", "use top-level timeout_s"))
            continue
        try:
            rules.validate_override(key, value)
        except ValueError as exc:
            problems.append((f"dev.set.{key}", str(exc)))
    if dev.get("debug") is False and "depth_archive" in dev:
        problems.append(("dev.depth_archive", "requires debug mode"))
    if dev.get("depth_archive", "raw") not in ("raw", "quantized"):
        problems.append(("dev.depth_archive", "must be raw or quantized"))
    if "images" in dev and dev["images"] not in IMAGE_MODES:
        problems.append(("dev.images", f"must be one of {IMAGE_MODES}"))
    if dev.get("images") == "mujoco_proxy" and scene not in PROXY_SCENES:
        problems.append(("dev.images", "mujoco_proxy is a development diagnostic for S02, S06 and HOME only"))
    if "step_wall_us" in dev and (type(dev["step_wall_us"]) is not int or not 1000 <= dev["step_wall_us"] <= 100000):
        problems.append(("dev.step_wall_us", "expected 1000 to 100000 microseconds per 1 ms step"))
    if "step_wall_us" in dev and dev.get("images", "lumen") != "lumen":
        problems.append(("dev.step_wall_us", "requires Lumen images"))
    if "realtime" in dev and dev.get("images", "lumen") != "lumen":
        problems.append(("dev.realtime", "requires Lumen images"))
    return dev


def _models(raw, problems):
    models_raw = raw.get("models")
    models = {}
    if not (isinstance(models_raw, dict) and models_raw):
        problems.append(("models", "required: at least one entry `<key>: {harness: ..., model: ...}`"))
        models_raw = {}
    for key, m in models_raw.items():
        where = f"models.{key}"
        if not (isinstance(key, str) and NAME_RE.fullmatch(key)):
            problems.append((where, "the key must be a short lower-case name"))
        if not isinstance(m, dict):
            problems.append((where, "must be a mapping"))
            continue
        _unknown(where, m, ("harness", "model", "effort", "context_profile"), problems)
        if m.get("harness") not in HARNESSES:
            problems.append((where + ".harness", f"must be one of {', '.join(HARNESSES)}"))
        harness = m.get("harness")
        model = m.get("model", SUITE_MODEL if harness == "codex" else None)
        if not (isinstance(model, str) and model.strip()):
            problems.append((where + ".model", "expected a nonempty model id"))
        else:
            model = model.strip()
        default = SUITE_EFFORT if harness == "codex" else "auto"
        effort = m.get("effort", default)
        if effort is None:  # An explicit empty YAML value delegates to the client.
            effort = "auto"
        if not isinstance(effort, str):
            problems.append((where + ".effort", "expected an effort level or auto"))
        else:
            effort = effort.strip() or "auto"
            if effort in ("undefined", "null") or not re.fullmatch(r"[a-z][a-z0-9_-]*", effort):
                problems.append((where + ".effort", "expected one effort level or auto"))
        models[key] = dict(harness=harness, model=model, effort=None if effort == "auto" else effort)

        if "context_profile" in m:
            if m["context_profile"] != PAIRED_CONTEXT:
                problems.append((where + ".context_profile", f"expected {PAIRED_CONTEXT}"))
            else:
                models[key]["context_profile"] = PAIRED_CONTEXT
    return models


def _selection(raw, scene, dev, models, known_tasks, known_robots, problems):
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

    calibration = DEVELOPMENT.get(scene, {}) if isinstance(scene, str) else {}
    # Adding calibration tasks must never expand an existing batch, including a development batch.
    tasks = [name for name in known_tasks if sel["tasks"] != "all" or name not in calibration]
    primary = None
    if sel["tasks"] == "primary":
        for key in ("robots", "episodes"):
            if key in sel_raw:
                problems.append((f"select.{key}", "omit this key; primary uses the catalog assignment"))
        if "robot" in dev:
            problems.append(("dev.robot", "primary cannot override the catalog robot"))
        primary = _primary(scene, tasks)
        if "primary_ids" in sel_raw:
            by_id = {row["task"]: row for row in primary}
            selected = _names(sel_raw["primary_ids"], list(by_id), "select.primary_ids", problems)
            primary = [by_id[t] for t in selected if t in by_id]
        sel["tasks"] = [row["task"] for row in primary]
        sel["robots"] = list(dict.fromkeys(row["robot"] for row in primary))
    elif sel["tasks"] == "services" and isinstance(scene, str):
        tasks = list(current_services(scene, tasks))
        sel["tasks"] = "all"
    select = dict(
        tasks=_names(sel["tasks"], tasks, "select.tasks", problems),
        robots=[dev["robot"]]
        if "robot" in dev
        else _names(sel["robots"], list(known_robots), "select.robots", problems),
        models=_names(sel["models"] if sel["models"] is not None else "all", list(models), "select.models", problems),
        episodes=sel["episodes"],
    )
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
    return select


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
    if not (isinstance(cfg["name"], str) and NAME_RE.fullmatch(cfg["name"])):
        problems.append(
            (
                "name",
                "required: lower-case letters, digits, - and _, starting with a letter or digit, at most 63 characters",
            )
        )
    if not (isinstance(cfg["scene"], str) and NAME_RE.fullmatch(cfg["scene"])):
        problems.append(("scene", "must be a scene id such as s01 (benchmark/scenes.yaml)"))

    dev = _development(raw, cfg["scene"], problems)
    models = _models(raw, problems)
    select = _selection(raw, cfg["scene"], dev, models, known_tasks, known_robots, problems)
    mach_raw = raw.get("machine", {})
    if not isinstance(mach_raw, dict):
        problems.append(("machine", "must be a mapping"))
        mach_raw = {}
    try:
        timeout = timeout_seconds(raw.get("timeout_s", DEFAULT_TIMEOUT_S))
    except ValueError as exc:
        problems.append(("timeout_s", str(exc)))
    machine = _machine(mach_raw, problems)

    if problems:
        raise ConfigError(problems)
    return dict(
        name=cfg["name"],
        timeout_s=timeout,
        engine=raw.get("engine"),
        scene=cfg["scene"],
        select=select,
        models=models,
        machine=machine,
        dev=dev,
        formal=not dev,
    )


def _machine(mach_raw, problems):
    _unknown("machine", mach_raw, MACHINE_DEFAULTS, problems)
    m = dict(
        copy.deepcopy(MACHINE_DEFAULTS), **{k: copy.deepcopy(v) for k, v in mach_raw.items() if k in MACHINE_DEFAULTS}
    )
    if m["threads"] == "auto" and _is_int(m["parallel"], 1):
        m["threads"] = acceleration.auto_threads(m["parallel"])
    if m["gpu"] == "auto":
        from . import devices

        visible = devices.visible_ids(os.getenv("CUDA_VISIBLE_DEVICES"))
        m["gpu"] = visible or [0]
    for k, lo in (("parallel", 1), ("threads", 1), ("max_resumes", 0)):
        if not _is_int(m[k], lo):
            problems.append((f"machine.{k}", f"must be a whole number, at least {lo}"))
    if _is_int(m["threads"], 1) and m["threads"] > acceleration.MAX_THREADS:
        problems.append(("machine.threads", f"maximum is {acceleration.MAX_THREADS} total threads per episode"))
    g = m["gpu"]
    if not (_is_int(g, 0) or (isinstance(g, list) and g and all(_is_int(x, 0) for x in g))):
        problems.append(("machine.gpu", "use auto, a GPU index or a list of indices"))
    if m["render_device"] not in RENDER_DEVICES:
        problems.append(("machine.render_device", f"must be one of {', '.join(RENDER_DEVICES)}"))
    if m["model_home"] not in ("own", "user"):
        problems.append(("machine.model_home", "must be own or user"))
    if not (
        isinstance(m["render_cache_gb"], (int, float))
        and not isinstance(m["render_cache_gb"], bool)
        and math.isfinite(m["render_cache_gb"])
        and m["render_cache_gb"] >= 4
    ):
        problems.append(("machine.render_cache_gb", "must be a number of GiB, at least 4"))
    if m["render_cache"] is not None and not (isinstance(m["render_cache"], str) and m["render_cache"]):
        problems.append(("machine.render_cache", "must be a directory or null"))
    for k in ("runs_dir", "cache_dir", "claude", "codex"):
        if not (isinstance(m[k], str) and m[k].strip()):
            problems.append((f"machine.{k}", "must be a path or a command name"))
    w = m["resume_wait_s"]
    if not (
        isinstance(w, list)
        and w
        and all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x >= 0 for x in w)
    ):
        problems.append(("machine.resume_wait_s", "must be a non-empty list of seconds"))
    return m


def with_machine(cfg, overrides):
    """The configuration with some `machine` values replaced (command-line overrides, or another machine's section). Validated."""
    problems = []
    machine = _machine(dict(cfg["machine"], **overrides), problems)
    if problems:
        raise ConfigError(problems)
    return dict(cfg, machine=machine)


def load(path, known_tasks, known_robots, machine_overrides=None):
    """Read and validate a batch YAML file."""
    cfg = validate(load_batch(path), known_tasks, known_robots)
    return with_machine(cfg, machine_overrides) if machine_overrides else cfg


def episodes(cfg):
    """The episodes of a batch, in a fixed order: [{task, robot, model, episode}], episode counted from 0. The random variation of an
    episode follows from (task, episode) alone and cannot be configured."""
    sel = cfg["select"]
    if "primary" in sel:
        return [dict(row, model=m) for row in sel["primary"] for m in sel["models"]]
    return [
        dict(task=t, robot=r, model=m, episode=e)
        for t in cfg["select"]["tasks"]
        for r in cfg["select"]["robots"]
        for m in cfg["select"]["models"]
        for e in range(cfg["select"]["episodes"])
    ]


def episode_name(ep):
    """Folder name of one episode inside the batch folder. Only the simulation side sees it; the model's workspace is elsewhere."""
    return f"{ep['task']}__{ep['robot']}__{ep['model']}__{ep['episode']:02d}"


def batch_dir(cfg, root):
    d = cfg["machine"]["runs_dir"]
    return os.path.join(d if os.path.isabs(d) else os.path.join(root, d), cfg["name"])


def freeze(cfg, folder, release=None, check_only=False):
    """Write the effective configuration to <folder>/batch.json when the batch starts. If the file exists the batch is being
    continued: the login mode and everything outside `machine` must match. Other machine settings may change.
    Each (re)start is appended to `segments` with the machine section it used. Returns the frozen dict."""
    mode = depth_archive(cfg)
    path = os.path.join(folder, "batch.json")
    seg = dict(machine=cfg["machine"])
    if os.path.lexists(path):
        old = load_frozen(folder)
        if old.get("protocol") != "offline-v1":
            raise ConfigError([("protocol", "resume this batch with the original checkout")])
        if old["machine"].get("model_home", "own") != cfg["machine"].get("model_home", "own"):
            raise ConfigError([("machine.model_home", "resume with the original login mode or use a new batch name")])
        diff = [k for k in ("name", "formal") + FROZEN_KEYS if old.get(k) != cfg.get(k)]
        if diff:
            raise ConfigError(
                [(k, "differs from the frozen batch; a batch cannot change what it runs once started") for k in diff]
            )
        if release is not None and old.get("release") != release:
            raise ConfigError([("release", "the benchmark version differs from the one this batch was started with")])
        frozen = dict(old, machine=cfg["machine"], segments=old.get("segments", []) + [seg])
    else:
        if mode == "quantized" and os.path.isdir(folder) and os.listdir(folder):
            raise ConfigError([("dev.depth_archive", "start a new batch; refusing to adopt an unfrozen directory")])
        frozen = dict(
            protocol="offline-v1",
            name=cfg["name"],
            timeout_s=cfg["timeout_s"],
            engine=cfg.get("engine"),
            runtime=cfg.get("runtime"),
            scene=cfg["scene"],
            formal=cfg["formal"],
            release=release,
            select=cfg["select"],
            models=cfg["models"],
            dev=cfg["dev"],
            machine=cfg["machine"],
            segments=[seg],
        )
    if check_only:  # validate before probing a model or recording a new segment
        return frozen
    write_json(path, frozen)
    return frozen


def load_frozen(folder):
    """Read the persisted plan without following a link to a different batch."""
    path = Path(folder) / "batch.json"
    if path.is_symlink() or not path.is_file():
        raise ConfigError([("batch.json", f"expected a regular file at {path}")])
    saved = read_json(path)
    if (
        not isinstance(saved, dict)
        or not isinstance(saved.get("machine"), dict)
        or not isinstance(saved.get("segments", []), list)
    ):
        raise ConfigError([("batch.json", f"invalid batch configuration at {path}")])
    return saved


def plan_text(cfg):
    """What `--dry-run` prints: the effective values and the number of episodes."""
    from .task import scene_label

    eps = episodes(cfg)
    sel = cfg["select"]
    if "primary" in sel:
        plan = f"{len(sel['primary'])} primary requests (assigned robot and opening) x {len(sel['models'])} models"
    else:
        plan = f"{len(sel['tasks'])} tasks x {len(sel['robots'])} robots x {len(sel['models'])} models x {sel['episodes']} episodes"
    label = "formal" if cfg["formal"] else "primary catalog" if "primary" in sel else "development"
    lines = [
        f"batch {cfg['name']}  scene {scene_label(cfg['scene'])}  {label}  offline-v1",
        f"  {plan} = {len(eps)} episodes, timeout {cfg['timeout_s']:g} s per episode",
    ]
    for k, m in cfg["models"].items():
        lines.append(
            f"  model {k}: {m['harness']} {m['model']}"
            + (f" effort {m['effort']}" if m.get("effort") else " effort auto")
            + (f" context {m['context_profile']}" if m.get("context_profile") else "")
        )
    lines += [f"  engine: {cfg.get('engine') or 'rm'}"]
    lines += [f"  machine.{k}: {v}" for k, v in cfg["machine"].items()]
    lines += [f"  dev.{k}: {v}" for k, v in cfg["dev"].items()]
    return "\n".join(lines)

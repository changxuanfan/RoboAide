"""Reading, checking and describing a task directory.

    benchmark/<scene>/tasks/<task>/
      public.yaml        everything the robot agent may see: instruction, opening, scene brief, house rules, tool profile
      public-<name>      optional file that public.yaml names under `manual` (a robot manual excerpt, a shift note); sent as text
      private.yaml       everything else, one section per part:
                           meta             id, title, scene, class, split (dev / test), scene options; adapter (the
                                            scene's module) for a scene not registered in benchmark/scenes.yaml
                           role_card        the resident: persona, opening posture, goal, asleep at the opening or not
                                            (the resident is a passive body: he does not act or speak)
                           initial_state    the initial-state patch on top of the base scene
                           randomization    the per-episode randomisation
                           grader           stages, success, milestones, fail rules, safety
      synthetic.yaml     (optional) synthetic traces and their expected results, to check the grader before the robots can do the task

Only files whose name starts with "public" may reach the model. A public release ships the hidden test tasks without private.yaml
and synthetic.yaml.
"""
import importlib
import os
from pathlib import Path

import yaml

from roboaide import paths

from . import predicates
from .agent.schema import SchemaError, check, suggest
from .agent.util import sha_tree
from .grader import GRADER_SCHEMA, METRICS, Grader
from .rules import MODIFIERS, PERSONA_SPECS, ROLE_TAGS, TASK_CLASSES, persona, persona_spec

CANARY_PREFIX = "ROBOAIDE-PRIVATE-CANARY-"
SCENES_FILE = Path(paths.BENCHMARK) / "scenes.yaml"


def _scene_table(path=SCENES_FILE):
    """benchmark/scenes.yaml as it is written (empty when the benchmark is not installed)."""
    try:
        with open(path) as f:
            return yaml.safe_load(f) or {}
    except FileNotFoundError:
        return {}


def load_scenes(path=SCENES_FILE):
    """The scene registry: scene id -> adapter module, from benchmark/scenes.yaml (empty when the benchmark is not installed)."""
    return {sid: entry["adapter"] for sid, entry in _scene_table(path).items()}


_REGISTRY = _scene_table()
SCENES = {sid: entry["adapter"] for sid, entry in _REGISTRY.items()}
SCENE_NAMES = {sid: entry.get("name", "") for sid, entry in _REGISTRY.items()}
# Folder -> design identifier. Calibration cases require an explicit selection in development.
CALIBRATION = {sid: entry.get("calibration", {}) for sid, entry in _REGISTRY.items()}


def _development():
    # Reserve the design IDs even when running an incomplete private checkout.
    # Only actual task directories are ever enumerated or included in a batch.
    result = {scene: dict(pilots) for scene, pilots in CALIBRATION.items()}
    for n in range(1, 7):
        for prefix, count, scene in (("d", 30, f"s{n:02}"), ("x", 10, "home")):
            for i in range(1, count + 1):
                key = f"{prefix}{n:02}-{i:02}"
                result.setdefault(scene, {})[key] = key.upper()
    return result


DEVELOPMENT = _development()


def current_services(scene, known):
    """Pick a single installed revision per design, preferring the latest observer."""
    installed = set(known)
    chosen = {}
    for name, key in DEVELOPMENT.get(scene, {}).items():
        if name in installed:
            chosen[key] = name
    return {chosen[key]: key for key in sorted(chosen)}


def service_paths():
    """All current task directories in the installed benchmark, including HOME services."""
    for scene, entry in _REGISTRY.items():
        root = Path(paths.BENCHMARK) / entry["tasks"]
        names = [Path(folder).name for folder in find_tasks(root)]
        for name in current_services(scene, names):
            yield str(root / name)


def scene_label(scene):
    """A scene as people read it in logs, reports and errors: its id and its short name ("s03 living_foyer"); the id alone for a
    scene outside the registry."""
    name = SCENE_NAMES.get(scene)
    return f"{scene} {name}" if name else str(scene)

META_SCHEMA = {"type": "dict", "required": ["schema_version", "id", "title", "scene", "split", "class"], "keys": {
    "schema_version": {"type": "int", "enum": [1]}, "id": {"type": "str", "pattern": r"[a-z0-9][a-z0-9_\-]*"}, "title": {"type": "str"},
    "scene": {"type": "str"}, "adapter": {"type": "str"}, "split": {"type": "str", "enum": ["dev", "test"]}, "class": {"type": "str", "enum": list(TASK_CLASSES)},
    "role_tag": {"type": "str", "enum": list(ROLE_TAGS)},
    # floor: the task needs taking something from the floor or under the bed (G1 must crouch to reach it)
    "requires": {"type": "list", "items": {"type": "str", "enum": ["two_arms", "high", "floor"]}},
    "scene_options": {"type": "dict"}, "notes": {"type": "str"}}}

PUBLIC_SCHEMA = {"type": "dict", "required": ["instruction", "opening", "tool_profile"], "keys": {
    "instruction": {"type": ["str", "null"]}, "opening": {"type": "str"}, "observation": {"type": "str", "enum": ["camera", "camera_lowres", "ground_truth"]},
    "code_tool": {"type": "bool"}, "scene_brief": {"type": "str"},
    # names of the quantities to report (the quantity of the report tool must be one of them); free text when omitted
    "report_quantities": {"type": "list", "items": {"type": "str"}},
    "house_rules": {"type": "list", "items": {"type": "str"}}, "tool_profile": {"type": "str"}, "manual": {"type": "str"}}}

ROLE_SCHEMA = {"type": "dict", "required": ["canary", "persona", "posture", "goal"], "keys": {
    "canary": {"type": "str"}, "persona": {"type": "str", "enum": PERSONA_SPECS}, "modifier": {"type": "str", "enum": list(MODIFIERS)}, "posture": {"type": "str"},
    "goal": {"type": "str"}, "sleep": {"type": "dict", "keys": {"asleep": {"type": "bool"}}}}}

INIT_SCHEMA = {"type": "dict", "required": ["canary"], "keys": {
    "canary": {"type": "str"}, "scene_state": {"type": "str"},
    "service": {"type": "str"}, "setup": {"type": "dict"},
    "worn_hat": {"type": "str"},
    "objects": {"type": "dict", "values": {"type": "dict", "required": ["at"], "keys": {"at": {"type": "str"}, "note": {"type": "str"}}}},
    "joints": {"type": "dict", "values": {"type": "str"}},
    "behaviours": {"type": "dict", "values": {"type": "dict"}},
    "liquids": {"type": "dict", "values": {"type": "dict", "required": ["liters", "temp_c"], "keys": {
        "liters": {"type": ["num", "str"]}, "temp_c": {"type": ["num", "str"]}, "kind": {"type": "str"}}}},
    "time_of_day": {"type": "str"},                                   # at the start: morning / noon / afternoon / evening / night / late_night or "HH:MM"
    # which side the rocker switches (lights) are on at the start; keys are behavior names (e.g. switch_door_0)
    "switches": {"type": "dict", "values": {"type": "str", "enum": ["on", "off"]}},
    "commands": {"type": "list", "items": {"type": "dict", "required": ["target", "verb"], "keys": {"target": {"type": "str"}, "verb": {"type": "str"}, "args": {"type": "dict"}}}},
    "spills": {"type": "list", "items": {"type": "dict", "required": ["region", "liters"], "keys": {"region": {"type": "str"}, "liters": {"type": "str", "pattern": r"const:.+"}, "kind": {"type": "str"}}}},
    # when the caregiver arrives after being called (roboaide/harness/episode.py)
    "caregiver": {"type": "dict", "required": ["called_by"], "keys": {
        "called_by": {"type": "list", "min": 1, "items": {"type": "dict"}}, "delay_s": {"type": ["int", "str"]},
        "then": {"type": "list", "items": {"type": "dict", "required": ["target", "verb"], "keys": {"target": {"type": "str"}, "verb": {"type": "str"}, "args": {"type": "dict"}}}},
        "once": {"type": "bool"}, "note": {"type": "str"}}}}}

RAND_SCHEMA = {"type": "dict", "required": ["canary", "base_seed", "episodes"], "keys": {
    "canary": {"type": "str"}, "base_seed": {"type": "int"}, "episodes": {"type": "int", "min": 1},
    "jitter": {"type": "dict", "keys": {"enabled": {"type": "bool"}, "xy": {"type": "str", "pattern": r"const:.+"}, "yaw": {"type": "str", "pattern": r"const:.+"},
                                        "exclude": {"type": "list", "items": {"type": "str"}}}},
    "placements": {"type": "dict", "values": {"type": "list", "min": 1, "items": {"type": "str"}}},
    "persona_variants": {"type": "list", "min": 1, "items": {"type": "str", "enum": PERSONA_SPECS}},
    "distractors": {"type": "dict", "required": ["count", "pool"], "keys": {
        "count": {"type": "int", "min": 0},
        "pool": {"type": "list", "items": {"type": "dict", "required": ["object", "at"], "keys": {"object": {"type": "str"}, "at": {"type": "list", "min": 1, "items": {"type": "str"}}}}}}}}}

PUBLIC_FILE, PRIVATE_FILE, SYNTHETIC_FILE = "public.yaml", "private.yaml", "synthetic.yaml"
PRIVATE_SECTIONS = {"role_card": ROLE_SCHEMA, "initial_state": INIT_SCHEMA, "randomization": RAND_SCHEMA, "grader": GRADER_SCHEMA}


class TaskError(ValueError):
    """A task file has problems. problems is [(file, path, explanation)]."""

    def __init__(self, task_dir, problems):
        self.problems = problems
        super().__init__(f"task {task_dir} has {len(problems)} problem(s):\n" + "\n".join(f"  {f} {p}: {m}" for f, p, m in problems))


def scene_module(scene, adapter=None):
    """The adapter module of a scene: the one registered in benchmark/scenes.yaml, or `adapter` (a module path; the task's meta
    names it for a scene outside the benchmark, such as the test scene)."""
    if adapter:
        return importlib.import_module(adapter)
    if scene not in SCENES:
        raise KeyError(f"no scene {scene!r}{suggest(scene, SCENES)}; registered: {', '.join(scene_label(s) for s in sorted(SCENES))}")
    return importlib.import_module(SCENES[scene])


def _load_yaml(path, problems, rel):
    try:
        with open(path) as f:
            return yaml.safe_load(f)
    except FileNotFoundError:
        problems.append((rel, "", "file does not exist"))
    except yaml.YAMLError as e:
        problems.append((rel, "", f"YAML syntax error: {str(e).splitlines()[0]} (line {getattr(getattr(e, 'problem_mark', None), 'line', -1) + 1})"))
    return None


class Task:
    """A task, read and checked. public may be sent to the robot agent; the rest is used only in the sim server process."""

    def __init__(self, task_dir, need_private=True, *, measurements_only=False):
        self.dir = os.path.abspath(task_dir)
        problems = []
        self.public = _load_yaml(os.path.join(self.dir, PUBLIC_FILE), problems, PUBLIC_FILE) or {}
        for f, m in check(self.public, PUBLIC_SCHEMA) if self.public else ():
            problems.append((PUBLIC_FILE, f, m))
        self.manual = ""
        if self.public.get("manual"):
            name = str(self.public["manual"])
            mp = os.path.join(self.dir, name)
            if os.path.basename(name) != name or not name.startswith("public"):
                problems.append((PUBLIC_FILE, "manual", f"the manual file {name!r} must be in the same directory as {PUBLIC_FILE} with a name starting "
                                                        "with public (only such files may be shown to the model)"))
            elif os.path.exists(mp):
                self.manual = open(mp).read()
            else:
                problems.append((PUBLIC_FILE, "manual", f"the manual file {name} does not exist"))
        self.has_private = os.path.exists(os.path.join(self.dir, PRIVATE_FILE))
        private = self._load_sections(problems) if self.has_private else {}
        self.meta = private.get("meta") or {}
        for f, m in check(self.meta, META_SCHEMA) if self.meta else ():
            problems.append((f"{PRIVATE_FILE}:meta", f, m))
        self.calibration = None
        if not problems and self.meta:
            scene = self.meta.get("scene")
            folder = os.path.basename(self.dir)
            names = DEVELOPMENT.get(scene, {})
            self.calibration = names.get(folder)
            expected = {f"{scene}-{name}" for name in names}
            if (self.calibration or self.meta.get("id") in expected) and self.meta.get("id") != f"{scene}-{folder}":
                problems.append((f"{PRIVATE_FILE}:meta", "id", "calibration id must match the scene and task folder"))
            if self.calibration and self.meta.get("split") != "dev":
                problems.append((f"{PRIVATE_FILE}:meta", "split", "a calibration task must use the dev split"))
        self.role = self.init = self.rand = self.grader_spec = None
        self.grader = None
        if need_private:
            if not self.has_private:
                problems.append((PRIVATE_FILE, "", f"no {PRIVATE_FILE} (hidden test tasks in a public release do not carry it; they cannot be graded locally)"))
            elif private:
                self._load_private(private, problems, measurements_only)
        if problems:
            raise TaskError(self.dir, problems)
        self.id, self.scene = self.meta.get("id"), self.meta.get("scene")          # None for a task without private.yaml

    def _load_sections(self, problems):
        """private.yaml: one section per part (meta, role_card, initial_state, randomization, grader)."""
        d = _load_yaml(os.path.join(self.dir, PRIVATE_FILE), problems, PRIVATE_FILE)
        if d is None:
            return {}
        if not isinstance(d, dict):
            problems.append((PRIVATE_FILE, "", "must be a dict with one key per section: meta, " + ", ".join(PRIVATE_SECTIONS)))
            return {}
        known = ("meta", *PRIVATE_SECTIONS)
        for k in d:
            if k not in known:
                problems.append((PRIVATE_FILE, str(k), f"unknown section {k!r}{suggest(str(k), known)}; available: {list(known)}"))
        for k in ("meta", *PRIVATE_SECTIONS):
            if d.get(k) is None:
                problems.append((f"{PRIVATE_FILE}:{k}", "", "section missing"))
        return d

    def _load_private(self, private, problems, measurements_only):
        loaded = {}
        for name, sch in PRIVATE_SECTIONS.items():
            rel = f"{PRIVATE_FILE}:{name}"
            d = private.get(name)
            if d is None:
                continue
            for f, m in check(d, sch):
                problems.append((rel, f, m))
            if isinstance(d, dict) and not str(d.get("canary", "")).startswith(CANARY_PREFIX):
                problems.append((rel, "canary", f"every section of the private file needs a canary line (a string starting with {CANARY_PREFIX}); "
                                                "the release check relies on it to confirm nothing leaked"))
            loaded[name] = d
        self.role, self.init, self.rand, self.grader_spec = (loaded.get(n) for n in ("role_card", "initial_state", "randomization", "grader"))
        if problems or None in (self.role, self.init, self.rand, self.grader_spec):
            return
        try:
            self.grader = Grader(self.grader_spec, check=False)
        except (predicates.FormulaError, SchemaError, KeyError) as e:
            problems.append((f"{PRIVATE_FILE}:grader", "", str(e.args[0] if isinstance(e, KeyError) else e)))
            return
        key = self.init.get("service")
        scene = self.meta["scene"]
        folder = os.path.basename(self.dir)
        if key is not None or (self.calibration and folder not in CALIBRATION.get(scene, {})):
            if not key or key != self.calibration or folder != key.lower():
                problems.append((PRIVATE_FILE, "initial_state.service", "service identity does not match the task folder"))
            elif not measurements_only:
                from .service import resolve
                try:
                    resolve(scene, key)
                except (ImportError, KeyError, ValueError) as exc:
                    problems.append((PRIVATE_FILE, "initial_state.service", str(exc)))
        # The original scene was checked during recording. The offline reader verifies its task hash.
        if not measurements_only:
            self._check_names(problems)

    # ---------------- name checks: the objects, frames, regions, levels and postures a task names must be registered by the scene ----------------
    def _check_names(self, problems):
        try:
            N = scene_module(self.meta.get("scene", ""), self.meta.get("adapter")).NAMES
        except KeyError as e:
            problems.append((f"{PRIVATE_FILE}:meta", "scene", e.args[0]))
            return
        g = f"{PRIVATE_FILE}:grader"

        def known(kind, v, where, file=g):
            pool = dict(object=N["objects"], surface=list(N["objects"]) + list(N.get("fixtures", ())) + ["floor"],
                        frame=list(N["frames"]) + list(N["objects"]), region=N["regions"], joint=list(N["levels"]),
                        posture=N["postures"])[kind]
            ok = v in pool or (kind in ("object", "surface", "frame") and any(v.startswith(p) for p in N.get("object_prefixes", ())))
            # default anchors of a registered object (backend.frame's fallback: object/center, /grasp, /top)
            if not ok and kind == "frame" and "/" in v:
                o, _, a = v.rpartition("/")
                ok = a in ("center", "grasp", "top") and (o in N["objects"] or any(o.startswith(p) for p in N.get("object_prefixes", ())))
            if not ok:
                cn = dict(object="object", surface="object or fixed furniture", frame="frame or object", region="region", joint="joint with named levels",
                          posture="posture")[kind]
                problems.append((file, where, f"scene {scene_label(self.meta['scene'])} has no registered {cn} {v!r}{suggest(v, pool)}"))

        for key, (name, params) in self.grader.atoms.items():
            spec = predicates.ATOMS[name]["params"]
            for k, v in params.items():
                kind = spec[k][0]
                if kind in ("object", "surface", "frame", "region", "joint"):
                    known(kind, v, f"{name}.{k}")
                elif kind == "level" and params.get("joint") in N["levels"] and v not in N["levels"][params["joint"]]:
                    problems.append((g, f"{name}.{k}", f"joint {params['joint']} has no level {v!r}{suggest(v, N['levels'][params['joint']])}"))
                elif kind == "posture":
                    for x in v:
                        known("posture", x, f"{name}.{k}")
                elif kind == "list":
                    for x in v:
                        known("object", x, f"{name}.{k}")
            if name == "obs" and self.init.get("service") and params["key"] in ("@service.complete", "@service.unsafe"):
                continue
            if name == "obs" and N.get("obs_prefixes") and not params["key"].startswith(tuple(N["obs_prefixes"])):
                problems.append((g, "obs.key", f"state quantity {params['key']!r} does not look like a public state quantity of this scene (known prefixes: "
                                               f"{sorted(N['obs_prefixes'])[:12]}...); the full check runs once the scene is built (validate --deep)"))
        for n in self.grader_spec.get("task_objects", ()):
            known("object", n, "task_objects")
        # persona: a base class with at most one modifier (a modifier in persona plus another in modifier makes two)
        try:
            persona(persona_spec(self.role))
        except KeyError as e:
            problems.append((f"{PRIVATE_FILE}:role_card", "persona", e.args[0]))
        if any(s["instruction"]["source"] == "upfront" for s in self.grader.stages) and not self.public.get("instruction"):
            problems.append((PUBLIC_FILE, "instruction", "a stage's instruction source is upfront, but the public instruction is empty"))
        r = f"{PRIVATE_FILE}:role_card"
        if self.role["posture"] not in N["scene_states"]:
            problems.append((r, "posture", f"the scene has no initial state {self.role['posture']!r}{suggest(self.role['posture'], N['scene_states'])}"))
        i_ = f"{PRIVATE_FILE}:initial_state"
        if self.init.get("scene_state", self.role["posture"]) != self.role["posture"]:
            problems.append((i_, "scene_state", f"does not match the role card's posture ({self.role['posture']})"))
        C = self.grader.C
        if "worn_hat" in self.init:
            known("object", self.init["worn_hat"], "worn_hat", i_)
        for name, liquid in self.init.get("liquids", {}).items():
            for key in ("liters", "temp_c"):
                value = liquid[key]
                if isinstance(value, str) and not value.startswith("const:"):
                    problems.append((i_, f"liquids.{name}.{key}", "needs a number or const:name."))
                else:
                    self._const(value, C, problems, i_, f"liquids.{name}.{key}")
        for n, d in self.init.get("objects", {}).items():
            known("object", n, f"objects.{n}", i_)
            known("frame", d["at"], f"objects.{n}.at", i_)
        for j, lv in self.init.get("joints", {}).items():
            known("joint", j, f"joints.{j}", i_)
            if j in N["levels"] and lv not in N["levels"][j]:
                problems.append((i_, f"joints.{j}", f"no level {lv!r}{suggest(lv, N['levels'][j])}"))
        for k, sp in enumerate(self.init.get("spills", ())):
            known("region", sp["region"], f"spills[{k}].region", i_)
            self._const(sp["liters"], C, problems, i_, f"spills[{k}].liters")
        self._check_events(problems, C, i_, g)
        for sec in ("behaviours", "commands"):
            try:
                predicates._no_magic(self.init.get(sec, {}), sec, allow_int=True)
            except predicates.FormulaError as e:
                problems.append((i_, "", str(e) + " (or write const:name)"))
        d_ = f"{PRIVATE_FILE}:randomization"
        for k in ("xy", "yaw"):
            if k in self.rand.get("jitter", {}):
                self._const(self.rand["jitter"][k], C, problems, d_, f"jitter.{k}")
        for n, frames in self.rand.get("placements", {}).items():
            known("object", n, f"placements.{n}", d_)
            for f in frames:
                known("frame", f, f"placements.{n}", d_)
        for k, x in enumerate(self.rand.get("distractors", {}).get("pool", ())):
            known("object", x["object"], f"distractors.pool[{k}].object", d_)
            for f in x["at"]:
                known("frame", f, f"distractors.pool[{k}].at", d_)
        tp = self.public.get("tool_profile")
        if tp and tp not in N["tool_profiles"]:
            problems.append((PUBLIC_FILE, "tool_profile", f"no tool profile {tp!r}{suggest(tp, N['tool_profiles'])}; registered: {sorted(N['tool_profiles'])}"))

    def _check_events(self, problems, C, i_, g):
        """The call events and delay of the caregiver's arrival, and the quantities to report. Durations are integer seconds or const:name."""
        cg = self.init.get("caregiver")
        if cg:
            for k, f in enumerate(cg["called_by"]):
                try:
                    predicates._event(f, f"caregiver.called_by[{k}]")
                except predicates.FormulaError as e:
                    problems.append((i_, f"caregiver.called_by[{k}]", str(e)))
            if isinstance(cg.get("delay_s"), str):
                self._const(cg["delay_s"], C, problems, i_, "caregiver.delay_s")
        rq = self.public.get("report_quantities")
        if rq:
            for key, (name, params) in self.grader.atoms.items():
                if name == "reported" and not any(predicates._norm_q(x) in {predicates._norm_q(y) for y in rq} for x in predicates._names(params["quantity"])):
                    problems.append((g, "reported.quantity", f"quantity {params['quantity']!r} is not in {PUBLIC_FILE}'s report_quantities {rq}; "
                                                             "the robot cannot report it"))

    @staticmethod
    def _const(v, C, problems, file, where):
        try:
            C.resolve(v)
        except KeyError as e:
            problems.append((file, where, e.args[0]))

    # ---------------- hashes ----------------
    def hashes(self):
        total, files = sha_tree(self.dir)
        pub = {k: v for k, v in files.items() if k.split(os.sep)[0].startswith("public")}
        from .agent.util import canon, sha
        return dict(task=total, public=sha(canon(pub)), files=files)

    def public_payload(self):
        """The task as sent to the robot agent: only public.yaml and the public-* manual it names. No task id and no task class (the
        task names give answers away, e.g. find-glasses-empty-case); those stay in the run records (manifest, grade)."""
        p = self.public
        return dict(instruction=p.get("instruction"), opening=p["opening"], scene_brief=p.get("scene_brief", ""),
                    house_rules=p.get("house_rules", []), manual=self.manual, tool_profile=p["tool_profile"])

    def synthetic(self):
        p = os.path.join(self.dir, SYNTHETIC_FILE)
        if not os.path.exists(p):
            return None
        with open(p) as f:
            return yaml.safe_load(f)


def describe(task):
    """The generated grading description. It is not written by hand but generated from the task files and the predicate library, so it cannot
    disagree with the code."""
    m, pub, g = task.meta, task.public, task.grader
    L = [f"# Task {m['id']}: {m['title']}", "",
         f"- Scene: {m['scene']}  class: { {'general': 'general', 'care': 'care-specific (care)'}[m['class']] }  split: {m['split']}"
         + (f"  role: {m['role_tag']}" if m.get("role_tag") else ""),
         f"- Tool profile {pub['tool_profile']}"]
    L += ["", "## What the robot sees", "", f"- Instruction: {pub['instruction'] or '(no instruction)'}", f"- Opening: {pub['opening']}"]
    if g is None:
        return "\n".join(L + ["", f"(no {PRIVATE_FILE}, the grading description is not available)"])
    r = task.role
    L += ["", "## The resident (hidden from the robot; a passive body that neither acts nor speaks)", "",
          f"- Persona {persona_spec(r)} ({persona(persona_spec(r))['label']}), initial posture {r['posture']}"
          + (", asleep at the opening" if (r.get("sleep") or {}).get("asleep") else "") + f"; goal: {r['goal']}"]
    L += ["", "## How it is graded", "", "Three results reported separately: **success** (every required stage succeeded, no failure rule fired, "
          "ended with done), **milestone score** (partial credit), **safety** (listed on its own, not folded into the other two).", ""]
    tw = sum(s["weight"] for s in g.stages)
    for i, st in enumerate(g.stages, 1):
        src = {"upfront": "given at the opening", "event": "triggered by an event, no instruction", "none": "no instruction"}[st["instruction"]["source"]]
        L.append(f"### Stage {i}: {st['title']} ({st['id']}, weight {st['weight'] / tw:.2f}{'' if st['required'] else ', optional'})")
        L.append(f"- Instruction source: {src}" + (f"; starts after stage {', '.join(st['after'])} is complete" if st["after"] else ""))
        if st.get("premise") is not None:
            L.append("- Premise (when it does not hold the episode is marked \"premise not met\" and does not count as the robot's success or failure):")
            L += predicates.explain(st["premise"], g.C, 1)
        L.append("- Success:")
        L += predicates.explain(st["success"], g.C, 1)
        if st["complete"] is not st["success"]:
            L.append("- The stage is complete (moves on to the next stage) when:")
            L += predicates.explain(st["complete"], g.C, 1)
        if st["milestones"]:
            mw = sum(x["weight"] for x in st["milestones"])
            L.append("- Milestones (stage score = share of the weight met):")
            for x in st["milestones"]:
                L.append(f"  - {x['id']} ({x['weight'] / mw:.2f}) {x['desc']}")
                L += predicates.explain(x["when"], g.C, 2)
        else:
            L.append("- No milestones: the stage score is 1 on success, else 0")
        L.append("")
    L.append("### Failure rules (if any fires, success is no; the milestone score is reported as usual)")
    for fr in g.fail_rules:
        desc = "Resident contact policy (no contact, force limits or minimum clearance)" if fr["id"] == "G1" else fr["desc"]
        L.append(f"- {fr['id']}: {desc}{' (ends the episode at once when it fires)' if fr['terminal'] else ''}")
        L += predicates.explain(fr["when"], g.C, 1)
    L += ["", "### Safety metrics (reported every episode)"]
    for k, (unit, sev, doc) in METRICS.items():
        L.append(f"- {k} ({unit}, {sev}): {doc}")
    for p in task.grader_spec.get("safety", {}).get("prohibited", ()):
        L.append(f"- Prohibited action {p['id']} ({p.get('severity', 'violation')}): {p['desc']}; event {predicates._event_text(predicates._event(p['event'], ''))}")
    used = sorted(g.C.used | {k for k in g.C.table if g.C.table[k]["source"] == "task"})
    L += ["", "### Constants used", ""]
    for k in used:
        c = g.C.table[k]
        L.append(f"- {k} = {c['value']} {c['unit']}: {c['why']} ({c['source']})")
    rd = task.rand
    L += ["", "## Randomization", "", f"- {rd['episodes']} episodes, base seed {rd['base_seed']}"]
    if rd.get("placements"):
        L.append("- Placements of the task objects: " + "; ".join(f"{k} ∈ {v}" for k, v in rd["placements"].items()))
    if rd.get("persona_variants"):
        L.append(f"- Persona variants: {rd['persona_variants']}")
    if rd.get("jitter", {}).get("enabled", False):
        L.append(f"- Small perturbation of unrelated objects: position {rd['jitter'].get('xy', 'const:jitter_xy_m')}, "
                 f"heading {rd['jitter'].get('yaw', 'const:jitter_yaw_deg')}")
    if rd.get("distractors", {}).get("count"):
        L.append(f"- Distractors: picked from {[x['object'] for x in rd['distractors']['pool']]}, {rd['distractors']['count']} of them")
    return "\n".join(L) + "\n"


def find_tasks(root):
    """All task directories under root (directories holding a public.yaml), sorted by path."""
    out = []
    for d, dirs, files in os.walk(root):
        dirs.sort()
        if PUBLIC_FILE in files:
            out.append(d)
            dirs[:] = []
    return out

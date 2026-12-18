"""Command line: python -m roboaide.harness <command>.

    validate [task dir ...]         checks task files (all under benchmark/ when no directory is given); --deep also builds the scene,
                                    checks the keys of state quantities and evaluates every predicate once
    validate services --public     check public requests, without private definitions or a simulator
    validate services              check development definitions with installed simulator packages
    synthetic services             check examples with scene-name validation
    describe <task dir>             prints the generated grading description
    run <batch.yaml> [--dry-run]    checks a batch configuration and prints the plan; without --dry-run runs the batch (or continues it)
    run <task dir> --script F.json  runs one episode with a scripted agent (multiprocess, isolated); --robot-model uses a real model;
                                    --robot changes the robot, --profile the tool profile, --images the image backend, --budget-s the
                                    budget (all written to the manifest)
    review <dir or tar>             inspect production motion, contact and instability records without replay
    grade <dir or tar>              score a production run or batch offline, writing JSON lines to stdout
    replay <episode dir>            explicitly re-simulate a production run or check an existing Debug grade
    resume <episode dir>            continues an interrupted episode
    synthetic [task dir ...]        checks the grading logic with the hand-written traces a task carries
    catalog                         prints the catalogue of predicates, operators, metrics and constants (Markdown)
    sandbox                         reports the isolation means available on this machine
    fetch [--check] [--assets-from URL|dir] [--assets-only] [--assets-dir DIR]
                                    checks local files; without --check it may also download robot inputs or listed asset shards.
                                    A file check is not a scene test. For asset-free grading examples, run python -m roboaide.examples.
"""
import argparse
import json
import os

from roboaide.paths import BENCHMARK, ROOT


def _tasks(paths):
    from .task import find_tasks, service_paths
    if paths == ["services"]:
        selected = list(service_paths())
        if not selected:
            raise SystemExit("no registered services")
        return selected
    out = []
    for p in paths or [BENCHMARK]:
        out += find_tasks(p) or [p]
    return out


def cmd_validate(a):
    from .task import PRIVATE_FILE, Task, TaskError
    if a.public and a.deep:
        raise SystemExit("--public checks request files only; it cannot be combined with --deep")
    folders = _tasks(a.paths)
    if not folders:
        raise SystemExit("No request directories found")
    if a.public and a.paths == ["services"]:
        from roboaide.catalog import requests
        expected = {os.path.dirname(os.path.join(BENCHMARK, r["file"])) for r in requests()}
        if set(folders) != expected:
            raise SystemExit("Installed services differ from the public request index")
    if not a.public and any(not os.path.isfile(os.path.join(td, PRIVATE_FILE)) for td in folders):
        raise SystemExit("Evaluator definitions not installed. Use validate services --public to check requests only.")
    bad = 0
    for td in folders:
        try:
            if a.public:
                import yaml

                from .agent.schema import check
                from .task import PUBLIC_FILE, PUBLIC_SCHEMA
                try:
                    with open(os.path.join(td, PUBLIC_FILE), encoding="utf-8") as stream:
                        public = yaml.safe_load(stream)
                except (OSError, yaml.YAMLError) as e:
                    raise TaskError(td, [(PUBLIC_FILE, "", str(e))]) from e
                problems = [(PUBLIC_FILE, path, msg) for path, msg in check(public, PUBLIC_SCHEMA)]
                if problems:
                    raise TaskError(td, problems)
                print(f"PASS  {os.path.relpath(td, ROOT)}  [public request only]")
                continue
            t = Task(td)
            extra = ""
            if a.deep:
                extra = "; deep check " + deep_check(t)
            print(f"PASS  {os.path.relpath(td, ROOT)}  [{t.meta['class']}/{t.meta['split']}, {len(t.grader.stages)} stages, {len(t.grader.atoms)} predicates]{extra}")
        except TaskError as e:
            bad += 1
            print(f"FAIL  {e}")
            if any(field == "inside.region" and "has no registered region" in message for _, field, message in e.problems):
                print("  Container regions can depend on object descriptions. Check the region name and the matching "
                      "asset pack with fetch --check, then retry validation in a new process.")
    return 1 if bad else 0


def deep_check(task):
    """Builds the scene once and evaluates every predicate the task uses (checks that the state-quantity keys, objects and frames really exist)."""
    from .records import EpisodeRecords
    from .runner import build_episode, realize
    m = dict(task=dict(dir=os.path.relpath(task.dir, ROOT), hashes=dict(task=task.hashes()["task"])), randomization=realize(task, 0),
             scene=dict(options=task.meta.get("scene_options", {})), config=dict(overrides={}))
    ep = build_episode(None, m, log=EpisodeRecords(None))
    keys = set(ep.b.obs_keys())
    for key, (name, params) in ep.grader.atoms.items():
        if name == "obs" and params["key"] not in keys:
            from .agent.schema import suggest
            raise SystemExit(f"FAIL  {task.dir}: state quantity {params['key']!r} does not exist{suggest(params['key'], keys)}")
    ep.begin()
    return f"passed ({len(ep.grader.atoms)} predicates evaluated once each, {len(keys)} state quantities)"


def cmd_describe(a):
    from .task import Task, describe
    print(describe(Task(a.task)))
    return 0


def cmd_batch(a):
    """`run <batch.yaml>`: check the batch configuration against the tasks and robots that exist, print the plan, check that the
    model tools are installed and logged in, and run the batch (or continue it). With --dry-run nothing is started."""
    import yaml

    from roboaide import acceleration

    from . import batch, config
    from .task import SCENES, find_tasks
    try:
        with open(a.task, encoding="utf-8") as f:
            raw = yaml.safe_load(f)
        scene = raw.get("scene", "s01") if isinstance(raw, dict) else "s01"
        if not isinstance(scene, str) or scene not in SCENES:
            raise config.ConfigError([("scene", f"unknown scene {scene!r}, choose from {', '.join(SCENES)}")])
        tasks_root = os.path.join(BENCHMARK, scene, "tasks")
        if getattr(a, "engine", None) and isinstance(raw, dict):
            if "engine" in raw and raw["engine"] != a.engine:
                raise config.ConfigError([("engine", "CLI and batch engines differ")])
            raw["engine"] = a.engine
        if isinstance(raw, dict):
            if "engine" in raw and raw["engine"] not in acceleration.ENGINES:
                raise config.ConfigError([("engine", "must be rm or official")])
            acceleration.configure(raw.get("engine"))
        from roboaide.robots.interface import NAMES
        cfg = config.validate(raw, [os.path.basename(d) for d in find_tasks(tasks_root)], NAMES)
    except (config.ConfigError, yaml.YAMLError, OSError) as e:
        print(f"error  {e}")
        return 2
    print(config.plan_text(cfg))
    print("  batch folder:", os.path.relpath(config.batch_dir(cfg, ROOT), ROOT))
    from .. import cores
    n = cores.cores(getattr(a, "cores", None))             # says once which number and why
    if getattr(a, "cores", None):                          # the episodes' processes inherit it
        os.environ[cores.ENV] = str(n)
    for line in batch.cpu_notes(cfg) + batch.gpu_notes(cfg):
        print("  " + line)
    try:
        if a.dry_run:
            runtime = acceleration.configure(cfg.get("engine"))
            print(f"  {runtime['engine']} physics with {runtime['dispatch']} device dispatch")
            batch.check_inputs(cfg)
            _check_tools(cfg, dry_run=True)
            return 0
        out = batch.run(cfg, tasks_root, before_start=_check_tools)
    except (config.ConfigError, RuntimeError, OSError) as e:
        print(f"cannot start  {e}")
        return 2
    print(f"{out['sealed']} of {out['episodes']} episodes sealed in {os.path.relpath(out['folder'], ROOT)}" + (f"; not finished: {', '.join(out['open'])}" if out["open"] else ""))
    return 0 if not out["open"] and out["sealed"] == out["episodes"] else 1


def _check_tools(cfg, dry_run=False):
    from . import batch
    problems = batch.preflight(cfg)
    if problems:
        raise RuntimeError(", ".join(f"{what}: {why}" for what, why in problems))
    if dry_run:
        return
    failed = False
    for key, r in batch.probe_models(cfg):                 # one short real request per model, before any room is built
        used = r["usage"] or {}
        print(f"  model {key}: " + (f"answered in {r['seconds']} s" + (f" as {r['model']}" if r["model"] else "") + (f" ({used.get('input', 0) + used.get('cached_input', 0) + used.get('cache_write', 0)} "
                                    f"tokens in, {used.get('output', 0)} out)" if used else "") if r["ok"] else f"cannot start: {r['error']}"))
        failed = failed or not r["ok"]
    if failed:
        raise RuntimeError("model probe failed")


def cmd_run(a):
    if a.task.endswith((".yaml", ".yml")):
        if getattr(a, "debug", False):
            raise SystemExit("For a batch, set dev.debug to true in the YAML")
        if a.render_device:
            raise SystemExit("For a batch, set machine.render_device: cpu and dev.images: blender in the YAML")
        if a.images is not None:
            raise SystemExit(f"For a batch, set dev.images: {a.images} in the YAML instead of --images")
        return cmd_batch(a)
    from . import runner
    if a.render_device and a.images != "blender":
        raise SystemExit("--render-device cpu requires --images blender")
    robot = None
    if a.script:
        with open(a.script) as stream:
            robot = dict(kind="scripted", calls=json.load(stream))
    if a.robot_model:
        robot = dict(kind=a.robot_api, model=a.robot_model, api_key_env=a.robot_key_env, **({"url": a.robot_url} if a.robot_url else {}), **({"effort": a.effort} if a.effort else {}))
    if robot is None:
        raise SystemExit("give --script or --robot-model")
    ov = dict(kv.split("=") for kv in a.set or ())
    so = {k: v for k, v in (("robot", a.robot), ("images", a.images), ("render_device", a.render_device)) if v}
    run_dir, grade = runner.run_task(a.task, robot, episode=a.episode, runs_root=a.runs, overrides={k: float(v) if "." in v else int(v) for k, v in ov.items()},
                                     scene_options=so or None, tool_profile=a.profile, budget=dict(time_s=a.budget_s) if a.budget_s else None,
                                     debug=getattr(a, "debug", False), engine=getattr(a, "engine", None))
    from .grader import summary_line
    print("episode folder:", run_dir)
    if grade.get("graded") is False:
        print("Recorded. Awaiting offline grading.")
        return 0
    print(summary_line(grade) if grade.get("valid") else f"invalid: {grade}")
    return 0 if grade.get("valid") else 2


def cmd_grade(a):
    import contextlib
    import sys

    from roboaide.acceleration import fast_devices

    from .production_grade import reports
    try:
        with contextlib.ExitStack() as stack:
            output = stack.enter_context(open(a.output, "x", encoding="utf-8")) if a.output else sys.stdout
            stack.enter_context(contextlib.redirect_stdout(sys.stderr))
            if a.fast_devices:
                stack.enter_context(fast_devices())
            for result in reports(a.run_dir, reuse=a.reuse, review_only=a.review_only):
                print(json.dumps(result, ensure_ascii=False, allow_nan=False), file=output, flush=True)
    except (ValueError, RuntimeError, OSError, KeyError, TypeError) as exc:
        print(f"Cannot read or grade recording: {exc}", file=sys.stderr)
        return 2
    return 0


def cmd_replay(a):
    from .runner import replay
    r = replay(a.run_dir)
    if "graded" in r:
        print(json.dumps(r, ensure_ascii=False, allow_nan=False))
        return 0 if r["verified"] else 2
    if r.get("scene_changed"):
        for key in ("model_fingerprint", "assets_digest", "asset_manifest_sha256"):
            pair = r[key]
            if pair["logged"] is not None and pair["logged"] != pair["replayed"]:
                print(f"note: scene changed ({key}: {pair['logged']} -> {pair['replayed'] or '<unreadable>'})")
    print(("match" if r["match"] else "MISMATCH") + f": {r['calls']} calls, {r['steps']} steps; {len(r['grade_diffs'])} grade differences, "
          f"{len(r['state_hash_mismatches'])} state hash mismatches")
    for d in r["grade_diffs"][:20]:
        print("  ", d)
    for d in r["state_hash_mismatches"][:20]:
        print(f"  call {d['call']}: state hash logged {d['logged'] or '<missing>'}, replayed {d['replayed'] or '<missing>'}")
    return 0 if r["match"] else 1


def cmd_resume(a):
    from .grader import summary_line
    from .runner import resume
    g = resume(a.run_dir)
    if g.get("graded") is False:
        print("Recorded. Awaiting offline grading.")
        return 0
    print(summary_line(g) if g.get("valid") else f"invalid: {g}")
    return 0 if g.get("valid") else 2


def cmd_synthetic(a):
    from .grader import check_task
    from .task import PRIVATE_FILE, SYNTHETIC_FILE, Task
    folders = _tasks(a.paths)
    if not folders or any(not os.path.isfile(os.path.join(td, name)) for td in folders for name in (PRIVATE_FILE, SYNTHETIC_FILE)):
        raise SystemExit("Synthetic grading check development definitions with installed simulator packages and fixtures; public requests are not scores.")
    bad = 0
    for td in folders:
        t = Task(td)
        if not (t.synthetic() or {}).get("cases"):
            raise SystemExit("No synthetic grading cases in the supplied fixture")
        for name, ok, msg in check_task(t):
            bad += not ok
            print(f"{'PASS' if ok else 'FAIL'}  {t.id} / {name}  {msg}")
    return 1 if bad else 0


def catalog_markdown():
    """The catalogue of predicates, operators, metrics and constants as Markdown, generated from the code (command `catalog`)."""
    from roboaide.harness import predicates, rules
    from roboaide.harness.grader import GLOBAL_FAIL_RULES, METRICS

    parameter_kinds = {
        "object": "object name",
        "surface": "object or fixed furniture",
        "frame": "frame or object",
        "region": "region name",
        "obs": "state-quantity key",
        "joint": "joint name",
        "level": "level name",
        "const": "constant or literal",
        "str": "string",
        "list": "list",
        "posture": "list of posture names",
        "any": "any",
    }

    def parameter_list(params):
        parts = []
        for name, (kind, required, description, *_) in params.items():
            optional = "" if required else ", optional"
            parts.append(f"`{name}` ({parameter_kinds[kind]}{optional}) {description}")
        return "; ".join(parts) or "none"

    lines = ["### State predicates", "", "| Predicate | Parameters | Meaning |", "|---|---|---|"]
    for name, atom in predicates.ATOMS.items():
        lines.append(f"| `{name}` | {parameter_list(atom['params'])} | {atom['doc']} |")

    lines += [
        "",
        "### Combinations and temporal operators",
        "",
        "| Operator | Meaning |",
        "|---|---|",
        "| `all` / `any` / `not` | Boolean combinations. When the subformulas are state formulas they combine "
        "sample by sample, and the result is a state formula |",
        f"| `event` | {predicates.EVENT_DOC} |",
    ]
    for name, meaning in predicates.TEMPORAL_OPS.items():
        lines.append(f"| `{name}` | {meaning} |")

    lines += [
        "",
        "### Global failure rules (every task carries them)",
        "",
        "| Id | Rule | When it fires |",
        "|---|---|---|",
    ]
    for rule in GLOBAL_FAIL_RULES:
        outcome = "the episode ends at once" if rule["terminal"] else "goes on, success is no"
        lines.append(f"| {rule['id']} | {rule['desc']} | {outcome} |")

    lines += [
        "",
        "### Safety and efficiency metrics (reported every episode, in safety.metrics of grade.json)",
        "",
        "| Metric | Unit | Category | Meaning |",
        "|---|---|---|---|",
    ]
    for name, (unit, category, meaning) in METRICS.items():
        lines.append(f"| `{name}` | {unit} | {category} | {meaning} |")

    lines += [
        "",
        "### Named constants (rules.py; tasks refer to them as `const:name`)",
        "",
        "| Name | Value | Unit | Meaning |",
        "|---|---|---|---|",
    ]
    for name, (value, unit, meaning) in rules.CONSTANTS.items():
        lines.append(f"| `{name}` | {value} | {unit} | {meaning} |")

    lines += [
        "",
        "### Resident personas (up to one supported modifier; the resident is a passive body, so a persona "
        "sets only the label and the usable hands)",
        "",
        "| Code | Persona | English name | Usable hands |",
        "|---|---|---|---|",
    ]
    for code, persona in rules.PERSONAS.items():
        hands = ", ".join(persona["hands"])
        lines.append(f"| {code} | {persona['label']} | `{persona['resident']}` | {hands} |")

    lines += ["", "| Modifier | Meaning | What the harness changes |", "|---|---|---|"]
    for name, modifier in rules.MODIFIERS.items():
        changes = ", ".join(f"{key}={value}" for key, value in modifier.items() if key != "label")
        lines.append(f"| `{name}` | {modifier['label']} | {changes or '- (only a label)'} |")
    lines += [
        "",
        "How to write it: role card `persona: P1`, optionally `modifier: hemiplegia`; "
        "randomization `persona_variants: [P1, P1+hemiplegia]`.",
    ]
    return "\n".join(lines)


def cmd_catalog(a):
    print(catalog_markdown())
    return 0


def cmd_sandbox(a):
    from .agent.jail import detect
    for k, v in detect().items():
        print(f"{k:9s} {'yes' if v['path'] else 'no':3s} {'usable' if v['usable'] else 'not usable':10s} {v['note']}")
    return 0


def _mobile_structure(assets):
    """Compare the checked destination with this build's self-contact data, without loading a scene."""
    try:
        with open(os.path.join(assets, "objects", "crib_mobile", "object.json"), encoding="utf-8") as f:
            meta = json.load(f)
        from roboaide.physics import selfcollide
        row = selfcollide.table()["assets"]["crib_mobile"]
        return selfcollide.signature(meta) == row["signature"] and len(selfcollide.geom_names(meta)) == row["n_geoms"]
    except (OSError, ImportError, RuntimeError, ValueError, KeyError, TypeError, AttributeError):
        # An offline file check can precede installation of the native physics dependencies.
        return None


def _fetch_summary(mobile_matches, *, assets_only, custom_destination):
    if mobile_matches is False:
        return ("File check passed. INCOMPATIBLE: crib_mobile object.json does not match the self-contact table. "
                "Do not run this scene. Obtain matching source and assets (including collision.npz); see docs/crib-mobile.md.")
    if mobile_matches is None:
        return "File check passed. Scene compatibility not tested. Crib mobile structure check unavailable; see docs/crib-mobile.md."
    if assets_only or custom_destination:
        return "File check passed. Scene compatibility not tested."
    return "ready"


def cmd_fetch(a):
    from . import fetch
    problems = fetch.run(check_only=a.check, assets_from=a.assets_from, assets_only=a.assets_only, assets_dir=a.assets_dir)
    for what, why in problems[:40]:
        print(f"PROBLEM  {what}: {why}")
    if problems:
        print(f"{len(problems)} problem(s)")
    else:
        matches = _mobile_structure(a.assets_dir or fetch.ASSETS)
        print(_fetch_summary(matches, assets_only=a.assets_only, custom_destination=a.assets_dir is not None))
    return 1 if problems else 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m roboaide.harness", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("validate"); p.add_argument("paths", nargs="*"); p.add_argument("--deep", action="store_true")
    p.add_argument("--public", action="store_true", help="check public requests only"); p.set_defaults(fn=cmd_validate)
    p = sub.add_parser("describe"); p.add_argument("task"); p.set_defaults(fn=cmd_describe)
    p = sub.add_parser("run"); p.add_argument("task"); p.add_argument("--script"); p.add_argument("--episode", type=int, default=0); p.add_argument("--runs")
    p.add_argument("--robot-model"); p.add_argument("--robot-api", default="anthropic", choices=["anthropic", "chat"]); p.add_argument("--robot-key-env", default="ANTHROPIC_API_KEY")
    p.add_argument("--robot-url"); p.add_argument("--effort")
    p.add_argument("--engine", choices=("rm", "official"), help="default RM with native dispatch")
    p.add_argument("--debug", action="store_true", help="retain full replies and the workspace for inspection")
    p.add_argument("--set", action="append", help="override a constant: name=value (written to the manifest)")
    p.add_argument("--robot", help="change the robot (scene option robot): stretch3 / tiago_dual / rby1a / g1; the task file's when not given")
    p.add_argument("--profile", help="change the tool profile: standard (the robot's own interface) / standin_skills (the scripted stand-in of the tests); the task file's when not given")
    p.add_argument("--images", choices=["mujoco", "blender", "mujoco_proxy"],
                   help="lineup default: Blender Cycles; mujoco and mujoco_proxy (S02/S06/HOME only) are development diagnostics")
    p.add_argument("--render-device", choices=["cpu"], help="explicit CPU Cycles and denoising; requires --images blender")
    p.add_argument("--budget-s", type=float, help="development only: the episode budget in seconds (simulated plus model time) instead of the benchmark's 24 hours")
    p.add_argument("--cores", type=int, help="batch only: planning budget for depth rays (default up to 32); does not cap processes or MuJoCo threads")
    p.add_argument("--dry-run", action="store_true", help="with a batch file: only check it and print the plan"); p.set_defaults(fn=cmd_run)
    p = sub.add_parser("grade", help="score a trusted production directory, tar or batch offline")
    p.add_argument("run_dir")
    p.add_argument("--fast-devices", action="store_true", help="use the original compiled device dispatch")
    p.add_argument("--output", help="new JSON Lines file, defaults to stdout")
    p.add_argument("--reuse", help="trusted prior grade JSONL, score only recordings missing a matching verified result")
    p.set_defaults(fn=cmd_grade, review_only=False)
    p = sub.add_parser("review", help="report production facts without simulation or scoring")
    p.add_argument("run_dir")
    p.add_argument("--output", help="new JSON Lines file, defaults to stdout")
    p.set_defaults(fn=cmd_grade, fast_devices=False, reuse=None, review_only=True)
    p = sub.add_parser("replay"); p.add_argument("run_dir"); p.set_defaults(fn=cmd_replay)
    p = sub.add_parser("resume"); p.add_argument("run_dir"); p.set_defaults(fn=cmd_resume)
    p = sub.add_parser("synthetic"); p.add_argument("paths", nargs="*"); p.set_defaults(fn=cmd_synthetic)
    p = sub.add_parser("catalog"); p.set_defaults(fn=cmd_catalog)
    p = sub.add_parser("sandbox"); p.set_defaults(fn=cmd_sandbox)
    p = sub.add_parser("fetch"); p.add_argument("--check", action="store_true")
    p.add_argument("--assets-from", help="where the asset shards are: a URL base or a local folder (default: the dataset URL in roboaide/data/asset_release.json)")
    p.add_argument("--assets-only", action="store_true", help="only the asset pack")
    p.add_argument("--assets-dir", help="unpack or check here; the simulator still reads assets/"); p.set_defaults(fn=cmd_fetch)
    a = ap.parse_args(argv)
    if a.cmd in ("run", "resume", "replay"):
        import sys

        from .records import RunModeError
        try:
            return a.fn(a)
        except (RunModeError, RuntimeError) as exc:
            print(str(exc), file=sys.stderr)
            return 2
    return a.fn(a)

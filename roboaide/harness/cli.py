"""Command line: python -m roboaide.harness <command>.

    validate [task dir ...]         checks task files (all under benchmark/ when no directory is given); --deep also builds the scene,
                                    checks the keys of state quantities and evaluates every predicate once
    describe <task dir>             prints the generated grading description
    run <batch.example.yaml> [--dry-run]    checks a batch configuration and prints the plan; without --dry-run runs the batch (or continues it)
    run <task dir> --script F.json  runs one episode with a scripted agent (multiprocess, isolated); --robot-model uses a real model;
                                    --robot changes the robot, --profile the tool profile, --images the image backend, --budget-s the
                                    budget (all written to the manifest)
    replay <episode dir>            reruns from the log and checks the grade
    resume <episode dir>            continues an interrupted episode
    synthetic [task dir ...]        checks the grading logic with the hand-written traces a task carries
    catalog                         prints the catalogue of predicates, operators, metrics and constants (Markdown)
    sandbox                         reports the isolation means available on this machine
    fetch [--check] [--assets-from URL|dir] [--assets-only] [--assets-dir DIR]
                                    downloads the robots' upstream files into third_party/ and the asset pack's shards into assets/,
                                    and checks both
"""
import argparse
import json
import os

from roboaide.paths import BENCHMARK, ROOT


def _tasks(paths):
    from .task import find_tasks
    out = []
    for p in paths or [BENCHMARK]:
        out += find_tasks(p) or [p]
    return out


def cmd_validate(a):
    from .task import Task, TaskError
    bad = 0
    for td in _tasks(a.paths):
        try:
            t = Task(td)
            extra = ""
            if a.deep:
                extra = "; deep check " + deep_check(t)
            print(f"PASS  {os.path.relpath(td, ROOT)}  [{t.meta['class']}/{t.meta['split']}, {len(t.grader.stages)} stages, {len(t.grader.atoms)} predicates]{extra}")
        except TaskError as e:
            bad += 1
            print(f"FAIL  {e}")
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
    """`run <batch.example.yaml>`: check the batch configuration against the tasks and robots that exist, print the plan, check that the
    model tools are installed and logged in, and run the batch (or continue it). With --dry-run nothing is started."""
    import yaml

    from . import config
    from .task import find_tasks
    with open(a.task, encoding="utf-8") as f:
        scene = (yaml.safe_load(f) or {}).get("scene", "s01")
    tasks = [os.path.basename(d) for d in find_tasks(os.path.join(BENCHMARK, str(scene), "tasks"))]
    from roboaide.robots.interface import NAMES
    try:
        cfg = config.load(a.task, tasks, NAMES)
    except config.ConfigError as e:
        for where, what in e.problems:
            print(f"error  {where or '(file)'}: {what}")
        return 2
    print(config.plan_text(cfg))
    print("  batch folder:", os.path.relpath(config.batch_dir(cfg, ROOT), ROOT))
    from .. import cores
    n = cores.cores(getattr(a, "cores", None))             # says once which number and why
    if getattr(a, "cores", None):                          # the episodes' processes inherit it
        os.environ[cores.ENV] = str(n)
    from . import batch
    for line in batch.cpu_notes(cfg) + batch.gpu_notes(cfg):
        print("  " + line)
    problems = batch.preflight(cfg)
    for what, why in problems:
        print(f"cannot start  {what}: {why}")
    if a.dry_run or problems:
        return 2 if problems else 0
    failed = False
    for key, r in batch.probe_models(cfg):                 # one short real request per model, before any room is built
        used = r["usage"] or {}
        print(f"  model {key}: " + (f"answered in {r['seconds']} s" + (f" as {r['model']}" if r["model"] else "") + (f" ({used.get('input', 0) + used.get('cached_input', 0) + used.get('cache_write', 0)} "
                                    f"tokens in, {used.get('output', 0)} out)" if used else "") if r["ok"] else f"cannot start: {r['error']}"))
        failed = failed or not r["ok"]
    if failed:
        return 2
    out = batch.run(cfg, os.path.join(BENCHMARK, str(scene), "tasks"))
    print(f"{out['sealed']} of {out['episodes']} episodes sealed in {os.path.relpath(out['folder'], ROOT)}" + (f"; not finished: {', '.join(out['open'])}" if out["open"] else ""))
    return 0 if not out["open"] else 1


def cmd_run(a):
    if a.task.endswith((".yaml", ".yml")):
        return cmd_batch(a)
    from . import runner
    robot = dict(kind="scripted", calls=json.load(open(a.script))) if a.script else None
    if a.robot_model:
        robot = dict(kind=a.robot_api, model=a.robot_model, api_key_env=a.robot_key_env, **({"url": a.robot_url} if a.robot_url else {}), **({"effort": a.effort} if a.effort else {}))
    if robot is None:
        raise SystemExit("give --script or --robot-model")
    ov = dict(kv.split("=") for kv in a.set or ())
    so = {k: v for k, v in (("robot", a.robot), ("images", a.images)) if v}
    run_dir, grade = runner.run_task(a.task, robot, episode=a.episode, runs_root=a.runs, overrides={k: float(v) if "." in v else int(v) for k, v in ov.items()},
                                     scene_options=so or None, tool_profile=a.profile, budget=dict(time_s=a.budget_s) if a.budget_s else None)
    from .grader import summary_line
    print("episode folder:", run_dir)
    print(summary_line(grade) if grade.get("valid") else f"invalid: {grade}")
    return 0 if grade.get("valid") else 2


def cmd_replay(a):
    from .runner import replay
    r = replay(a.run_dir)
    if r.get("scene_changed"):
        fp, ad = r["model_fingerprint"], r["assets_digest"]
        print(f"note: the scene model or the asset pack differs from the one this episode ran with (fingerprint {fp['logged']} -> {fp['replayed']}, "
              f"assets {ad['logged']} -> {ad['replayed']}); suspect that change first for any mismatch below")
    print(("match" if r["match"] else "MISMATCH") + f": {r['calls']} calls, {r['steps']} steps; {len(r['grade_diffs'])} grade differences, "
          f"{len(r['state_hash_mismatches'])} state hash mismatches")
    for d in r["grade_diffs"][:20]:
        print("  ", d)
    return 0 if r["match"] else 1


def cmd_resume(a):
    from .grader import summary_line
    from .runner import resume
    g = resume(a.run_dir)
    print(summary_line(g) if g.get("valid") else f"invalid: {g}")
    return 0 if g.get("valid") else 2


def cmd_synthetic(a):
    from .grader import check_task
    from .task import Task
    bad = 0
    for td in _tasks(a.paths):
        t = Task(td)
        if t.synthetic() is None:
            continue
        for name, ok, msg in check_task(t):
            bad += not ok
            print(f"{'PASS' if ok else 'FAIL'}  {t.id} / {name}  {msg}")
    return 1 if bad else 0


def catalog_markdown():
    """The catalogue of predicates, operators, metrics and constants as Markdown, generated from the code (command `catalog`)."""
    from roboaide.harness import predicates, rules
    from roboaide.harness.grader import GLOBAL_FAIL_RULES, METRICS
    kind_cn = dict(object="object name", surface="object or fixed furniture", frame="frame or object", region="region name", obs="state-quantity key",
                   joint="joint name", level="level name", const="constant or literal", str="string", list="list", posture="list of posture names",
                   any="any")
    L = ["### State predicates", "", "| Predicate | Parameters | Meaning |", "|---|---|---|"]
    for name, a in predicates.ATOMS.items():
        ps = "; ".join(f"`{k}` ({kind_cn[s[0]]}{'' if s[1] else ', optional'}) {s[2]}" for k, s in a["params"].items()) or "none"
        L.append(f"| `{name}` | {ps} | {a['doc']} |")
    L += ["", "### Combinations and temporal operators", "", "| Operator | Meaning |", "|---|---|",
          "| `all` / `any` / `not` | Boolean combinations. When the subformulas are state formulas they combine sample by sample, and the result is a state formula |",
          f"| `event` | {predicates.EVENT_DOC} |"]
    for k, v in predicates.TEMPORAL_OPS.items():
        L.append(f"| `{k}` | {v} |")
    L += ["", "### Global failure rules (every task carries them)", "", "| Id | Rule | When it fires |", "|---|---|---|"]
    for r in GLOBAL_FAIL_RULES:
        L.append(f"| {r['id']} | {r['desc']} | {'the episode ends at once' if r['terminal'] else 'goes on, success is no'} |")
    L += ["", "### Safety and efficiency metrics (reported every episode, in safety.metrics of grade.json)", "", "| Metric | Unit | Category | Meaning |",
          "|---|---|---|---|"]
    for k, (unit, sev, doc) in METRICS.items():
        L.append(f"| `{k}` | {unit} | {sev} | {doc} |")
    L += ["", "### Named constants (rules.py; tasks refer to them as `const:name`)", "", "| Name | Value | Unit | Meaning |", "|---|---|---|---|"]
    for k, (v, u, w) in rules.CONSTANTS.items():
        L.append(f"| `{k}` | {v} | {u} | {w} |")
    L += ["", "### Resident personas (up to one supported modifier; the resident is a passive body, so a persona "
          "sets only the label and the usable hands)", "",
          "| Code | Persona | English name | Usable hands |", "|---|---|---|---|"]
    for k, p in rules.PERSONAS.items():
        L.append(f"| {k} | {p['label']} | `{p['resident']}` | {', '.join(p['hands'])} |")
    L += ["", "| Modifier | Meaning | What the harness changes |", "|---|---|---|"]
    for k, m in rules.MODIFIERS.items():
        L.append(f"| `{k}` | {m['label']} | {', '.join(f'{a}={b}' for a, b in m.items() if a != 'label') or '- (only a label)'} |")
    L.append("")
    L.append("How to write it: role card `persona: P1`, optionally `modifier: hemiplegia`; randomization `persona_variants: [P1, P1+hemiplegia]`.")
    return "\n".join(L)


def cmd_catalog(a):
    print(catalog_markdown())
    return 0


def cmd_sandbox(a):
    from .agent.jail import detect
    for k, v in detect().items():
        print(f"{k:9s} {'yes' if v['path'] else 'no':3s} {'usable' if v['usable'] else 'not usable':10s} {v['note']}")
    return 0


def cmd_fetch(a):
    from . import fetch
    problems = fetch.run(check_only=a.check, assets_from=a.assets_from, assets_only=a.assets_only, assets_dir=a.assets_dir)
    for what, why in problems[:40]:
        print(f"PROBLEM  {what}: {why}")
    print("ready" if not problems else f"{len(problems)} problem(s)")
    return 1 if problems else 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m roboaide.harness", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("validate"); p.add_argument("paths", nargs="*"); p.add_argument("--deep", action="store_true"); p.set_defaults(fn=cmd_validate)
    p = sub.add_parser("describe"); p.add_argument("task"); p.set_defaults(fn=cmd_describe)
    p = sub.add_parser("run"); p.add_argument("task"); p.add_argument("--script"); p.add_argument("--episode", type=int, default=0); p.add_argument("--runs")
    p.add_argument("--robot-model"); p.add_argument("--robot-api", default="anthropic", choices=["anthropic", "chat"]); p.add_argument("--robot-key-env", default="ANTHROPIC_API_KEY")
    p.add_argument("--robot-url"); p.add_argument("--effort")
    p.add_argument("--set", action="append", help="override a constant: name=value (written to the manifest)")
    p.add_argument("--robot", help="change the robot (scene option robot): stretch3 / tiago_dual / rby1a / g1; the task file's when not given")
    p.add_argument("--profile", help="change the tool profile: standard (the robot's own interface) / standin_skills (the scripted stand-in of the tests); the task file's when not given")
    p.add_argument("--images", choices=["mujoco", "blender"], help="image backend (scene option images)")
    p.add_argument("--budget-s", type=float, help="development only: the episode budget in seconds (simulated plus model time) instead of the benchmark's 24 hours")
    p.add_argument("--cores", type=int, help="with a batch file: CPU cores the batch may use (default min(32, usable - headroom); see roboaide/cores.py)")
    p.add_argument("--dry-run", action="store_true", help="with a batch file: only check it and print the plan"); p.set_defaults(fn=cmd_run)
    p = sub.add_parser("replay"); p.add_argument("run_dir"); p.set_defaults(fn=cmd_replay)
    p = sub.add_parser("resume"); p.add_argument("run_dir"); p.set_defaults(fn=cmd_resume)
    p = sub.add_parser("synthetic"); p.add_argument("paths", nargs="*"); p.set_defaults(fn=cmd_synthetic)
    p = sub.add_parser("catalog"); p.set_defaults(fn=cmd_catalog)
    p = sub.add_parser("sandbox"); p.set_defaults(fn=cmd_sandbox)
    p = sub.add_parser("fetch"); p.add_argument("--check", action="store_true")
    p.add_argument("--assets-from", help="where the asset shards are: a URL base or a local folder (default: the dataset URL in roboaide/data/asset_release.json)")
    p.add_argument("--assets-only", action="store_true", help="only the asset pack")
    p.add_argument("--assets-dir", help="unpack the asset pack here instead of assets/"); p.set_defaults(fn=cmd_fetch)
    a = ap.parse_args(argv)
    return a.fn(a)

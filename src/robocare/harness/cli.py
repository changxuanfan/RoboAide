"""Record robot episodes and inspect the video inputs without stepping physics."""

import argparse
import json
import os

from robocare import acceleration, paths
from robocare.paths import BENCHMARK, ROOT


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
        from robocare.catalog import requests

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
            print(f"PASS  {os.path.relpath(td, ROOT)}  [{t.meta['class']}/{t.meta['split']}]{extra}")
        except TaskError as e:
            bad += 1
            print(f"FAIL  {e}")
            if any(
                field == "inside.region" and "has no registered region" in message for _, field, message in e.problems
            ):
                print(
                    "  Container regions can depend on object descriptions. Check the region name and the matching "
                    "asset pack with fetch --check, then retry validation in a new process."
                )
    return 1 if bad else 0


def deep_check(task):
    """Build the registered physical opening."""
    from .runner import build_backend, realize, scene_options

    count = task.rand["episodes"]
    for number in range(count):
        b, _ = build_backend(task, realize(task, number), scene_options(task))
        if b.unstable:
            raise RuntimeError(f"Unstable scene opening {number}")
    return f"passed ({count} openings, {b.model.nbody} bodies)"


def cmd_describe(a):
    from .task import Task, describe

    print(describe(Task(a.task)))
    return 0


def cmd_batch(a, *, prepare=None):
    """`run <batch.yaml>`: check the batch configuration against the tasks and robots that exist, print the plan, check that the
    model tools are installed and logged in, and run the batch (or continue it). With --dry-run nothing is started."""
    import yaml

    from . import batch, config, devices
    from .task import SCENES, find_tasks

    try:
        raw = config.load_batch(a.task)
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
            if not getattr(a, "plan_only", False):
                runtime = acceleration.configure(raw.get("engine"))
        from robocare.robots.interface import NAMES

        if isinstance(raw, dict) and getattr(a, "timeout", None) is not None:
            raw["timeout_s"] = a.timeout
        cfg = config.validate(raw, [os.path.basename(d) for d in find_tasks(tasks_root)], NAMES)
        if getattr(a, "plan_only", False):
            print(config.plan_text(cfg))
            return 0
        episodes = config.episodes(cfg)
        slots = min(cfg["machine"]["parallel"], len(episodes))
        visible = devices.visible_ids(os.getenv("CUDA_VISIBLE_DEVICES"))
        if cfg["dev"].get("images", "lumen") == "lumen" and cfg["dev"].get("robot") != config.STAND_IN:
            machine = cfg["machine"]
            cards = batch.lumen_cards(
                machine["threads"],
                slots,
                (raw.get("machine") or {}).get("gpu"),
                action="check" if a.dry_run else "run",
                allowed=visible,
            )
            cfg = config.with_machine(cfg, {"gpu": cards})
        elif visible and "gpu" in (raw.get("machine") or {}):
            gpu = cfg["machine"]["gpu"]
            devices.check_assignment(visible, gpu if isinstance(gpu, list) else [gpu])
    except (ValueError, yaml.YAMLError, OSError, RuntimeError) as e:
        print(f"error  {e}")
        return 2
    print(config.plan_text(cfg))
    folder = config.batch_dir(cfg, ROOT)
    print("  batch folder:", os.path.relpath(folder, ROOT))
    from .. import cores

    n = cores.cores(getattr(a, "cores", None))  # says once which number and why
    if getattr(a, "cores", None):  # the episodes' processes inherit it
        os.environ[cores.ENV] = str(n)
    for line in batch.cpu_notes(cfg) + batch.gpu_notes(cfg):
        print("  " + line)
    try:
        cores.check_allocation(cfg["machine"]["threads"], slots)
        batch.check_queue_resources([(cfg, folder, episodes)])
        if a.dry_run:
            batch.check_frozen(cfg, folder, runtime)
            batch.check_index(folder, episodes)
        if prepare is not None:
            prepare(cfg)
        if paths.LUMEN_ASSETS and "primary" in cfg["select"]:
            from robocare.render import lumen_bundle

            lumen_bundle.check([(cfg, episodes)], paths.LUMEN_ASSETS)
        if a.dry_run:
            print(f"  {runtime['engine']} physics with {runtime['dispatch']} device dispatch")
            batch.check_inputs(cfg)
            _check_tools(cfg)
            return 0
        out = batch.run(cfg, tasks_root, before_start=_check_tools)
    except (config.ConfigError, ValueError, RuntimeError, OSError) as e:
        print(f"cannot start  {e}")
        return 2
    print(
        f"{out['sealed']} of {out['episodes']} episodes sealed in {os.path.relpath(out['folder'], ROOT)}"
        + (f"; not finished: {', '.join(out['open'])}" if out["open"] else "")
    )
    return 0 if not out["open"] and out["sealed"] == out["episodes"] else 1


def _check_tools(cfg):
    from . import batch

    problems = batch.preflight(cfg)
    if problems:
        raise RuntimeError(", ".join(f"{what}: {why}" for what, why in problems))


def check_lumen_sources(folder, *, publishing=False):
    """Check source bytes once per launch, outside the physics and camera loops."""
    from robocare.render import lumen_bundle

    from . import fetch

    if folder is not None:
        lumen_bundle.check_revision(folder)
    if problems := fetch.check_manifest():
        name, issue = problems[0]
        raise ValueError(
            f"Asset source mismatch: {name} ({issue}). Restore matching assets or rebuild from the updated release."
        )
    if publishing:
        lumen_bundle.record_revision(folder)


def cmd_run(a):
    paths.configure_lumen_inputs(a.lumen_assets, a.no_lumen_cache)
    if paths.LUMEN_ASSETS:
        try:
            check_lumen_sources(paths.LUMEN_ASSETS)
        except (OSError, RuntimeError, ValueError) as exc:
            raise SystemExit(str(exc)) from exc
    if a.task.endswith((".yaml", ".yml")):
        ignored = [
            key
            for key in (
                "script",
                "episode",
                "runs",
                "robot_model",
                "robot_url",
                "robot_key_env",
                "effort",
                "set",
                "robot",
                "profile",
            )
            if getattr(a, key, None)
        ]
        if ignored:
            raise SystemExit(f"Set these options in the batch YAML instead: {', '.join(ignored)}")
        if getattr(a, "debug", False):
            raise SystemExit("For a batch, set dev.debug to true in the YAML")
        if getattr(a, "single_room", False):
            raise SystemExit("For a batch, set dev.full_home to false in the YAML")
        if a.images is not None:
            raise SystemExit(f"For a batch, set dev.images: {a.images} in the YAML instead of --images")
        return cmd_batch(a)
    if a.dry_run:
        raise SystemExit("--dry-run requires a YAML batch. No task or model was started.")
    from . import runner

    robot = None
    if a.script:
        with open(a.script) as stream:
            robot = dict(kind="scripted", calls=json.load(stream))
    elif a.robot_model:
        if a.robot_url and not a.robot_key_env:
            raise SystemExit("Set --robot-key-env explicitly for a custom --robot-url")
        robot = dict(
            kind=a.robot_api,
            model=a.robot_model,
            api_key_env=a.robot_key_env or ("OPENAI_API_KEY" if a.robot_api == "chat" else "ANTHROPIC_API_KEY"),
            **({"url": a.robot_url} if a.robot_url else {}),
            **({"effort": a.effort} if a.effort else {}),
        )
        if a.robot_api == "chat":
            from .agent.models import validate_chat

            try:
                validate_chat(robot)
            except ValueError as exc:
                raise SystemExit(str(exc)) from exc
    if robot is None:
        raise SystemExit("give --script or --robot-model")
    ov = dict(kv.split("=") for kv in a.set or ())
    so = {k: v for k, v in (("robot", a.robot), ("images", a.images)) if v}
    if getattr(a, "single_room", False):
        so["full_home"] = False
    run_dir, receipt = runner.run_task(
        a.task,
        robot,
        episode=a.episode,
        runs_root=a.runs,
        overrides={k: float(v) if "." in v else int(v) for k, v in ov.items()},
        scene_options=so or None,
        tool_profile=a.profile,
        timeout_s=a.timeout if a.timeout is not None else runner.DEFAULT_TIMEOUT_S,
        debug=getattr(a, "debug", False),
        engine=getattr(a, "engine", None),
    )
    print(run_dir)
    print(json.dumps(receipt, ensure_ascii=False))
    return 0 if receipt.get("review") == "video" else 2


def cmd_resume(a):
    from .runner import resume

    receipt = resume(a.run_dir)
    print(json.dumps(receipt, ensure_ascii=False))
    return 0 if receipt.get("review") == "video" else 2


def cmd_review(a):
    import sys
    import tarfile

    from .review import inspect

    try:
        summary = inspect(a.run_dir)
    except (OSError, EOFError, tarfile.TarError, KeyError, TypeError, ValueError) as exc:
        print(f"Cannot verify recording {a.run_dir} ({exc})", file=sys.stderr)
        return 2
    print(json.dumps(summary, ensure_ascii=False, indent=2))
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
        from robocare.physics import selfcollide

        row = selfcollide.table()["assets"]["crib_mobile"]
        return selfcollide.signature(meta) == row["signature"] and len(selfcollide.geom_names(meta)) == row["n_geoms"]
    except (OSError, ImportError, RuntimeError, ValueError, KeyError, TypeError, AttributeError):
        # An offline file check can precede installation of the native physics dependencies.
        return None


def _fetch_summary(mobile_matches, *, assets_only, custom_destination):
    if mobile_matches is False:
        return (
            "File check passed. INCOMPATIBLE: crib_mobile object.json does not match the self-contact table. "
            "Do not run this scene. Obtain matching source and assets (including collision.npz); see docs/crib-mobile.md."
        )
    if mobile_matches is None:
        return "File check passed. Scene compatibility not tested. Crib mobile structure check unavailable; see docs/crib-mobile.md."
    if assets_only or custom_destination:
        return "File check passed. Scene compatibility not tested."
    return "ready"


def cmd_fetch(a):
    from . import fetch

    problems = fetch.run(
        check_only=a.check, assets_from=a.assets_from, assets_only=a.assets_only, assets_dir=a.assets_dir
    )
    for what, why in problems[:40]:
        print(f"PROBLEM  {what}: {why}")
    if problems:
        print(f"{len(problems)} problem(s)")
        return 1
    matches = _mobile_structure(a.assets_dir or fetch.ASSETS)
    print(_fetch_summary(matches, assets_only=a.assets_only, custom_destination=a.assets_dir is not None))
    return 1 if matches is False else 0


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="python -m robocare.harness", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("validate")
    p.add_argument("paths", nargs="*")
    p.add_argument("--deep", action="store_true")
    p.add_argument("--public", action="store_true", help="check public requests only")
    p.set_defaults(fn=cmd_validate)
    p = sub.add_parser("describe")
    p.add_argument("task")
    p.set_defaults(fn=cmd_describe)
    p = sub.add_parser("run")
    p.add_argument("task")
    source = p.add_mutually_exclusive_group()
    source.add_argument("--script")
    p.add_argument("--episode", type=int, default=0)
    p.add_argument("--runs")
    paths.add_lumen_options(p)
    source.add_argument("--robot-model")
    p.add_argument("--robot-api", default="anthropic", choices=["anthropic", "chat"])
    p.add_argument("--robot-key-env")
    p.add_argument("--robot-url")
    p.add_argument("--effort")
    p.add_argument("--engine", choices=acceleration.ENGINES, help="default RM with native dispatch")
    p.add_argument("--debug", action="store_true", help="retain requested RGB and depth images after the run")
    p.add_argument("--set", action="append", help="override a constant: name=value (written to the manifest)")
    p.add_argument(
        "--robot",
        help="change the robot (scene option robot): stretch3 / tiago_dual / rby1a / g1; the task file's when not given",
    )
    p.add_argument(
        "--profile",
        help="change the tool profile: standard (the robot's own interface) / standin_skills (the scripted stand-in of the tests); the task file's when not given",
    )
    p.add_argument(
        "--single-room",
        action="store_true",
        help="Use the standalone room for an S request. H requests always use HOME.",
    )
    p.add_argument(
        "--images",
        choices=["mujoco", "mujoco_proxy", "lumen"],
        help="lineup default: Unreal Lumen; mujoco and mujoco_proxy (S02/S06/HOME only) are development diagnostics",
    )
    p.add_argument("--timeout", type=float, help="Wall time in seconds per task, overrides YAML timeout_s")
    p.add_argument(
        "--cores",
        type=int,
        help="batch only: planning budget for depth rays (default up to 32); does not cap processes or MuJoCo threads",
    )
    p.add_argument("--dry-run", action="store_true", help="with a batch file: only check it and print the plan")
    p.set_defaults(fn=cmd_run)
    p = sub.add_parser("review", help="verify motion and summarize the saved video timeline")
    p.add_argument("run_dir")
    p.set_defaults(fn=cmd_review)
    p = sub.add_parser("resume")
    p.add_argument("run_dir")
    p.set_defaults(fn=cmd_resume)
    p = sub.add_parser("sandbox")
    p.set_defaults(fn=cmd_sandbox)
    p = sub.add_parser("fetch")
    p.add_argument("--check", action="store_true")
    p.add_argument(
        "--assets-from",
        help="where the asset shards are: a URL base or a local folder (default: the dataset URL in src/robocare/data/asset_release.json)",
    )
    p.add_argument("--assets-only", action="store_true", help="only the asset pack")
    p.add_argument("--assets-dir", help="unpack or check here; the simulator still reads assets/")
    p.set_defaults(fn=cmd_fetch)
    a = ap.parse_args(argv)
    if a.cmd in ("run", "resume"):
        import sys

        from .records import RunModeError

        try:
            return a.fn(a)
        except (RunModeError, RuntimeError) as exc:
            print(str(exc), file=sys.stderr)
            return 2
    return a.fn(a)

"""Plan and run the public RoboCare catalog with Codex or Claude Code. Only run/resume use model credits."""

import argparse
import collections
import concurrent.futures
import fcntl
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from robocare import acceleration, catalog, paths
from robocare.harness import batch, config, devices, record_io, records, review
from robocare.harness.agent.serialization import atomic_text, sha_file, write_json
from robocare.harness.cli import check_lumen_sources as check_sources
from robocare.harness.task import find_tasks
from robocare.render import DEFAULT_LUMEN_CACHE_GIB

MODEL = config.SUITE_MODEL
SCENES = list(dict.fromkeys(scene for _, scene in catalog.services()))


def resources(args):
    """Conservative automatic placement. Respect scheduler-visible device IDs."""
    if getattr(args, "action", None) == "prepare-lumen" and getattr(args, "lumen_assets", None):
        return "auto", [0], 1  # Exporting portable inputs only needs the CPU compiler.
    if args.device != "auto":
        raise ValueError("Lumen uses Vulkan. Omit --device.")
    cards = batch.lumen_cards(
        args.threads,
        args.jobs,
        getattr(args, "gpu", None),
        action=getattr(args, "action", "run"),
        allowed=devices.visible_ids(os.getenv("CUDA_VISIBLE_DEVICES")),
    )
    return "auto", cards, len(cards)


def plans(args):
    from robocare.robots.interface import NAMES

    provider = getattr(args, "provider", "codex")
    args.model = args.model.strip()
    effort = getattr(args, "effort", config.SUITE_EFFORT).strip() or "auto"
    selection = args.tasks.lower()
    pilot = selection == "pilot"
    single = None
    if selection not in ("all", *SCENES):
        key = "s02-02" if pilot else selection
        single = next((r for r in catalog.requests() if r["id"].lower() == key), None)
        if not single:
            raise ValueError("Use all, pilot, s01..s06, home or a public task ID.")

    device, cards, jobs = resources(args) if args.action not in ("review", "status") else ("auto", [0], 1)
    if args.threads == "auto":
        args.threads = acceleration.auto_threads(jobs)
    if args.action in ("run", "check", "resume", "plan"):
        batch.cores_.check_allocation(args.threads, jobs, live=args.action != "plan")
        budget = batch.cores_.cores(quiet=True)
        if jobs * args.threads > budget:
            print(
                f"Warning: physics exceeds the {budget}-CPU planning budget. Leave room for rendering.", file=sys.stderr
            )
    prefix = args.name or args.model.lower().replace(".", "-")
    if not config.NAME_RE.fullmatch(prefix):
        raise ValueError("Use --name with a short lowercase name.")
    renderer = getattr(args, "renderer", "lumen")
    if renderer == "lumen" and not args.name:
        prefix += "-lumen-stream" if getattr(args, "realtime", False) else "-lumen"
        if args.debug:
            prefix += "-debug"
    single_room = getattr(args, "single_room", False)
    if single_room and not args.name:
        prefix += "-rooms"
    scenes = SCENES if selection == "all" else [single["scene"] if single else selection]
    counts = collections.Counter()
    result = []
    timeout = getattr(args, "timeout", None)
    if args.action == "resume":
        folders = [ROOT / "runs" / f"{prefix}-{selection if single else scene}" for scene in scenes]
        frozen = [config.load_frozen(folder) for folder in folders if (folder / "batch.json").exists()]
        limits = {item.get("timeout_s") for item in frozen}
        if None in limits or len(limits) > 1:
            raise ValueError("Resume each batch with its original checkout and timing protocol")
        if limits:
            saved = limits.pop()
            if timeout is not None and timeout != saved:
                raise ValueError("Cannot change the original timeout_s on resume")
            timeout = saved
    if timeout is None:
        timeout = 180 if pilot else config.DEFAULT_TIMEOUT_S
    for scene in scenes:
        raw = dict(
            name=f"{prefix}-{selection if single else scene}",
            scene=scene,
            engine="rm",
            select=dict(tasks="primary", models=["agent"]),
            models=dict(agent=dict(harness=provider, model=args.model, effort=effort)),
            dev=dict(profile="standard", images=renderer, debug=args.debug),
            machine=dict(
                model_home="own" if args.isolated else "user",
                parallel=jobs,
                threads=args.threads,
                gpu=cards,
                render_device=device,
            ),
        )
        if scene != "home":
            raw["dev"]["full_home"] = not single_room
        if renderer == "lumen":
            raw["dev"]["realtime"] = getattr(args, "realtime", False)
        if single:
            raw["select"]["primary_ids"] = [Path(single["file"]).parent.name]
        if pilot:
            raw["machine"].update(max_resumes=1, resume_wait_s=[5])
        raw["timeout_s"] = timeout
        tasks = find_tasks(ROOT / "benchmark" / scene / "tasks")
        cfg = config.validate(raw, [Path(t).name for t in tasks], NAMES)
        eps = config.episodes(cfg)
        counts.update(ep["robot"] for ep in eps)
        result.append((raw, eps))
    if selection == "all" and sorted(counts.values()) != [40, 40, 40]:
        raise ValueError(f"Unexpected primary assignments {counts}")
    if args.action in ("check", "run", "resume") and args.jobs == "auto":
        slots = batch.check_queue_resources(((raw, ROOT / "runs" / raw["name"], eps) for raw, eps in result), auto=True)
        if slots < jobs:
            print(f"Using {slots} of {jobs} workers to fit the saved physics thread counts.")
            jobs = slots
            for raw, _ in result:
                raw["machine"].update(parallel=jobs, gpu=cards[:jobs])
    placement = f", {device}, {jobs} worker(s)" if args.action not in ("review", "status") else ""
    if args.action not in ("review", "status", "render", "prepare-lumen"):
        print(f"{provider} {args.model}, effort {effort}, threads={args.threads}, timeout {timeout:g} s per task")
    print("Scene mode", "standalone S rooms and connected H tasks" if single_room else "connected home for every task")
    archive = "Debug (requested RGB and depth)" if args.debug else "standard (Motion, no camera archive)"
    total = counts.total()
    print(
        f"{total} {'episode' if total == 1 else 'episodes'} {dict(counts)}{placement}. Archive: {archive}. Manual video review."
    )
    return result


def _last_activity(journal):
    for rec in record_io.recent_records(journal):
        if rec.get("k") == "call":
            steps = rec.get("steps")
            if type(steps) is int and 0 <= steps < 2**63 and "tool" in rec and "call" in rec:
                return f"call {rec['call']} {rec['tool']}, simulated {steps / 1000:.2f}s"
        if rec.get("k") == "note" and rec.get("what") not in (None, "segment", "start"):
            return rec["what"]
    return "preparing scene and cameras"


def progress(folder):
    for journal in folder.glob("*/log.jsonl"):
        try:
            last = _last_activity(journal)
            age = round(time.time() - journal.stat().st_mtime)
        except FileNotFoundError:
            continue
        print(f"{journal.parent.name} {last}, journal updated {age}s ago", flush=True)


def _verified_rows(folder, raw, episodes, verify):
    try:
        rows = batch.check_index(folder, episodes, mode="review" if verify else "status")
    except records.SealError as exc:
        raise ValueError(f"{folder}: {exc}") from exc
    if not rows:
        return
    frozen = config.load_frozen(folder)
    spec = raw["models"]["agent"]
    effort = spec.get("effort")
    if not isinstance(frozen, dict) or frozen.get("models") != {
        "agent": dict(spec, effort=None if effort == "auto" else effort)
    }:
        raise ValueError(f"Different model in {folder}")
    if frozen.get("dev") != raw["dev"]:
        raise ValueError(f"Batch options differ in {folder}. Check --debug and --realtime.")
    expected = {config.episode_name(ep): ep for ep in episodes}
    for key, row in rows.items():
        path = folder / row["file"]
        if verify:
            if sha_file(path) != row["sha256"]:
                raise ValueError(f"Checksum mismatch {path}")
            try:
                if not frozen.get("release") or frozen["scene"] != raw["scene"] or frozen["name"] != raw["name"]:
                    raise ValueError("Invalid frozen batch identity")
                batch.check_owner(frozen, expected[key], catalog.ROOT / raw["scene"] / "tasks", str(path))
            except (records.SealError, KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"Recording identity mismatch {path}: {exc}") from exc
        yield path, row


def inventory(plan, verify=False):
    for raw, episodes in plan:
        folder = ROOT / "runs" / raw["name"]
        progress(folder)
        items = list(_verified_rows(folder, raw, episodes, verify))
        print(f"{raw['name']}  {len(items)}/{len(episodes)} recorded")
        yield from items


def lumen_args(args):
    if directory := getattr(args, "lumen_assets", None):
        return ["--lumen-assets", str(directory.resolve())]
    if getattr(args, "no_lumen_cache", False):
        return ["--no-lumen-cache"]
    return []


def check_model(args, *, cfg=None):
    """Inspect the account catalog without starting a model completion."""
    from robocare.harness.agent.model_tools import Codex

    home = str(ROOT / ".cache/model_tools/codex") if args.isolated else None
    command = "codex"
    if cfg is not None:
        home = batch.tool_home(cfg, "codex")
        command = cfg["machine"]["codex"]
    catalog = Codex({}, home).read_catalog(command)
    model = next((m for m in catalog["models"] if isinstance(m, dict) and m.get("slug") == args.model), None)
    if model is None:
        raise ValueError(f"{args.model} is absent from this Codex login's model catalog.")
    effort = (args.effort or "").strip()
    levels = model.get("supported_reasoning_levels") or []
    choices = [row.get("effort") if isinstance(row, dict) else row for row in levels]
    supported = [item for item in choices if isinstance(item, str) and item]
    if effort and effort != "auto" and supported and effort not in supported:
        raise ValueError(
            f"{args.model} does not support effort {effort!r}. Choose auto or one of {', '.join(supported)}."
        )


def _save_plan(folder, raw):
    text = yaml.safe_dump(raw, sort_keys=False)
    name = raw["name"]
    suffix = hashlib.sha256(text.encode()).hexdigest()[:12]
    for path in (folder / f"{name}.yaml", folder / f"{name}-{suffix}.yaml"):
        try:
            with atomic_text(path, replace=False) as stream:
                stream.write(text)
        except FileExistsError:
            if path.is_symlink() or not path.is_file():
                raise ValueError(f"Expected a regular plan file: {path}") from None
            if path.read_text(encoding="utf-8") != text:
                continue
        return path
    raise ValueError(f"Plan changed at {path}")


def launch(plan, args):
    configs = ROOT / "out" / "plans"
    configs.mkdir(exist_ok=True, parents=True)
    commands = []
    for raw, eps in plan:
        target = _save_plan(configs, raw)
        print(target.relative_to(ROOT), len(eps))
        commands.append([sys.executable, "-u", "-m", "robocare.harness", "run", str(target)])
    if args.action == "plan":
        return
    scope = [raw["name"] for raw, _ in plan]
    marker = ROOT / "runs" / (".selection-" + scope[0] + ".json")
    if args.action == "resume":
        started = [name for name in scope if (ROOT / "runs" / name / "batch.json").exists()]
        if not started:
            sys.exit("No previous batch for this selection. Check --name, --model and --tasks.")
        if started != scope and (not marker.is_file() or json.loads(marker.read_text()) != scope):
            sys.exit(
                "Resume would add unstarted batches. Specify the original --tasks or explicitly run the larger selection."
            )
    batch.check_queue_resources((raw, ROOT / "runs" / raw["name"], eps) for raw, eps in plan)
    if args.action == "check":
        subprocess.run(["bash", "tools/setup.sh", "--check"], check=True)
    for cmd in commands:
        subprocess.run([*cmd, "--dry-run"], check=True)
    if getattr(args, "provider", "codex") == "codex":
        check_model(args)
    if args.action == "check":
        print("Preflight passed. No live model requests.")
        return
    if args.action == "run" and len(scope) > 1:
        marker.parent.mkdir(parents=True, exist_ok=True)
        write_json(str(marker), scope)
    # Dry runs validated all inputs before a single live queue is opened.
    from robocare import paths
    from robocare.robots.interface import NAMES

    paths.configure_lumen_inputs(args.lumen_assets, args.no_lumen_cache)
    groups = []
    for raw, _ in plan:
        root = ROOT / "benchmark" / raw["scene"] / "tasks"
        cfg = config.validate(raw, [Path(t).name for t in find_tasks(root)], NAMES)
        groups.append((cfg, str(root)))
    outcomes = batch.run_group(groups, say=lambda message: print(message, flush=True))
    pending = sum(len(row["open"]) for row in outcomes)
    print(f"{sum(row['sealed'] for row in outcomes)} recorded, {pending} unfinished")
    if pending:
        sys.exit("Inspect unfinished tasks and resume with the same options.")


def tail_start(motion, seconds):
    """Count output frames including the terminal pose, even for older 10 Hz inputs."""
    steps = round((motion["last_s"] - motion["first_s"]) * 1000)
    frames = (steps + 49) // 50 + 1
    return max(0, frames / 20 - seconds)


def export(args, items, renderer="lumen"):
    """One process per device at a time, sharing prepared libraries within each worker."""
    device, cards, jobs = resources(args)
    compatible = getattr(args, "compatible", False)
    settings = dict(device=device, samples=args.samples, camera=args.camera, view=args.view, tail=args.tail)
    if renderer in ("lumen", "path-tracing"):
        settings.update(renderer=renderer, device="auto", samples=None if renderer == "lumen" else args.samples or 32)
        from tools.motion_preview import render_revision

        settings["render_revision"] = render_revision()
        settings["compatible"] = compatible
    key = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:10]
    folder = ROOT / "out" / "videos" / key
    folder.mkdir(exist_ok=True, parents=True)

    def worker(slot):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="" if device == "cpu" else str(cards[slot]))
        for path, row in items[slot::jobs]:
            dest = folder / f"{path.parent.name}-{path.stem}-{row['sha256'][:12]}"
            start, limit = 0.0, None
            if args.tail:
                info = getattr(args, "recording_info", None) or review.inspect(str(path))
                motion = info["motion"]
                start, limit = tail_start(motion, args.tail), args.tail * 20
            if dest.exists():
                from tools.motion_preview import verify_existing

                if verify_existing(
                    dest,
                    recording_sha256=row["sha256"],
                    renderer=renderer,
                    samples=settings["samples"],
                    camera=args.camera,
                    view=args.view,
                    start=start,
                    limit=limit,
                    compatible=compatible,
                ):
                    print("Verified video", dest)
                    continue
            cmd = [
                sys.executable,
                "tools/motion_preview.py",
                str(path),
                str(dest),
                "--mp4",
                "--renderer",
                renderer,
                "--device",
                settings["device"],
            ]
            if renderer in ("lumen", "path-tracing"):
                cmd.extend(lumen_args(args))
            if compatible:
                cmd.append("--compatible")
            if settings["samples"]:
                cmd.extend(["--samples", str(settings["samples"])])
            if args.camera:
                cmd.extend(["--camera", args.camera])
            if args.view:
                cmd.extend(["--view", *map(str, args.view)])
            if limit is not None:
                cmd.extend(["--start", str(start), "--limit", str(limit)])
            print("Rendering", path, "to", dest)
            subprocess.run(cmd, env=env, check=True)

    with concurrent.futures.ThreadPoolExecutor(jobs) as pool:
        list(pool.map(worker, range(min(len(items), jobs))))


def _write_summary(destination, plan, rows):
    """Export only reviewed archive metadata. Keep model text and host settings out."""
    summary = dict(
        selected=sum(len(episodes) for _, episodes in plan),
        recorded=len(rows),
        reviewed=sum(row["reviewed"] for row in rows),
        termination=collections.Counter(row["terminated"] for row in rows),
        episodes=rows,
    )
    body = json.dumps(summary, allow_nan=False, indent=2) + "\n"
    with atomic_text(destination, replace=False) as stream:
        stream.write(body)


def report(args, plan):
    if getattr(args, "recording", None) is not None:
        src = args.recording
        info = args.recording_info
        digest = sha_file(src)
        items = [(src, dict(sha256=digest, terminated=info["terminated"]))]
    else:
        items = list(inventory(plan, verify=args.action != "status"))
    for path, row in items:
        if not isinstance(row.get("terminated"), str):
            raise ValueError(f"Missing termination reason for {path}")
    counts = collections.Counter(row["terminated"] for _, row in items)
    print("Termination reasons", dict(counts))
    if args.action == "render":
        if not items:
            sys.exit("No sealed recordings to render.")
        export(args, items, args.video_renderer)
        return
    reviewed = 0
    summary = getattr(args, "summary", None)
    rows = []
    for path, row in items:
        info = review.inspect(str(path)) if args.action == "review" or len(items) == 1 else None
        if info is not None and info["terminated"] != row["terminated"]:
            raise ValueError(f"Termination mismatch in index for {path}")
        marker = path.parent / "reviewed" / row["sha256"]
        if args.mark and row["task"] == args.mark.lower():
            marker.parent.mkdir(exist_ok=True)
            marker.touch()
            print("Marked reviewed", path)
            args.mark = None
        marked = marker.is_file()
        reviewed += marked
        if summary:
            rows.append(
                dict(
                    batch=path.parent.name,
                    task=row["task"],
                    robot=row["robot"],
                    sha256=row["sha256"],
                    reviewed=marked,
                    archive_bytes=row["bytes"],
                    terminated=info["terminated"],
                    timing=info["timing"],
                    perf=info["perf"],
                    model_usage=info["model_usage"],
                    tools=info["tools"],
                    recovery=info["recovery"],
                    protocol=info["protocol"],
                    conditions=info["conditions"],
                    frames=info["motion"]["frames"],
                    bytes=info["bytes"],
                )
            )
        if info is not None:
            print(
                row["task"],
                "reviewed" if marked else "awaiting review",
                row["terminated"],
                info["motion"]["frames"],
                "frames",
                path,
            )
            for call in records.records(str(path), "call"):
                if call.get("ok") is False:
                    print("Rejected call", call["call"], call["tool"], call.get("error"))
    if args.mark:
        sys.exit("No matching sealed task in this selection.")
    if summary:
        _write_summary(summary, plan, rows)
    print(f"{len(items)} recorded, {reviewed} reviewed. Recording status does not indicate task success.")


def prepare_openings(plan, args, destination):
    # Bound the lifetime of model and skin workspaces to one opening.
    for raw, episodes in plan:
        for ep in episodes:
            subprocess.run(
                [
                    sys.executable,
                    "-u",
                    str(ROOT / "tools/verify_lumen.py"),
                    ep["task"],
                    "--prepare",
                    "--episode",
                    str(ep["episode"]),
                    "--robot",
                    ep["robot"],
                    "--threads",
                    str(args.threads),
                    "--cache-gib",
                    str(args.cache_gib),
                    *(["--single-room"] if raw["dev"].get("full_home") is False else []),
                    *(["--lumen-assets", str(destination)] if destination else []),
                ],
                check=True,
                env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(raw["machine"]["gpu"][0])),
            )


def wait_for_library(folder):
    """An authoring process may still be committing the first opening."""
    lock = folder / ".build.lock"
    if lock.is_file():
        with lock.open("rb") as stream:
            fcntl.flock(stream, fcntl.LOCK_SH)
            if not any(folder.glob("?" * 64 + ".json")):
                raise ValueError("Incomplete native library. Re-run prepare-lumen --native for this selection.")


def _native_directory(args):
    return ROOT / "out" / ("lumen-rooms" if getattr(args, "single_room", False) else "lumen-library")


def _library(args, parser, enabled, *, publishing=False):
    if enabled and not args.lumen_assets and not args.no_lumen_cache:
        library = _native_directory(args)
        if (library / "library.json").is_file() or (library / ".build.lock").is_file():
            args.lumen_assets = library
    if args.no_lumen_cache or (args.lumen_assets and not publishing):
        if not enabled:
            parser.error("Choose a Lumen run, resume, check or video render for Lumen inputs")
        if args.lumen_assets and not args.lumen_assets.is_dir():
            parser.error("Missing published Lumen directory")


def _validate_library(args, parser):
    from robocare.render.lumen import installation

    try:
        installation()
        if args.lumen_assets:
            wait_for_library(args.lumen_assets)
        if args.lumen_assets and (args.lumen_assets / "library.json").is_file():
            from robocare.render.lumen_bundle import check_native

            check_native(args.lumen_assets)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))


def yaml_batch(argv):
    """YAML controls the batch. Only explicitly supported flags override it."""
    from robocare.harness.cli import cmd_batch

    parser = argparse.ArgumentParser(prog="./robocare", allow_abbrev=False)
    parser.add_argument("action", choices=("plan", "check", "run"))
    parser.add_argument("--config", required=True, dest="task", help="Batch YAML")
    parser.add_argument("--timeout", type=float, help="Override timeout_s in seconds")
    parser.add_argument("--live", action="store_true")
    paths.add_lumen_options(parser)
    args = parser.parse_args(argv)
    if (args.action == "run") != args.live:
        parser.error("Only run requires and accepts --live")
    args.dry_run = args.action == "check"
    args.plan_only = args.action == "plan"

    def prepare(cfg):
        lumen = cfg["dev"].get("images", "lumen") == "lumen" and cfg["dev"].get("robot") != config.STAND_IN
        args.single_room = cfg["dev"].get("full_home") is False
        _library(args, parser, lumen)
        if lumen:
            _validate_library(args, parser)
        if not args.dry_run:
            check_sources(args.lumen_assets)
        paths.configure_lumen_inputs(args.lumen_assets, args.no_lumen_cache)
        if args.dry_run:
            subprocess.run(["bash", "tools/setup.sh", "--check"], check=True)
        for key in cfg["select"]["models"]:
            model = cfg["models"][key]
            if model["harness"] == "codex":
                check_model(
                    argparse.Namespace(model=model["model"], effort=model.get("effort"), isolated=False), cfg=cfg
                )

    try:
        raise SystemExit(cmd_batch(args, prepare=prepare))
    except subprocess.SubprocessError as exc:
        parser.error(str(exc))


def _settings(argv):
    from robocare.harness.settings import defaults

    options = argparse.ArgumentParser(prog="./robocare", add_help=False, allow_abbrev=False)
    options.add_argument("--config", action="append")
    inputs = options.parse_known_args(argv)[0].config or []
    if len(inputs) > 1:
        options.error("Specify only one --config file")
    settings = {}
    if inputs:
        try:
            raw = config.load_batch(inputs[0])
            if isinstance(raw, dict) and raw.keys() & {"scene", "select", "models", "dev"}:
                yaml_batch(argv)
            settings = defaults(raw)
        except (ValueError, OSError, yaml.YAMLError) as exc:
            options.error(str(exc))
    return settings


def _parser(settings):
    parser = argparse.ArgumentParser(prog="./robocare", description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "action", choices=["plan", "check", "run", "resume", "status", "render", "review", "prepare-lumen"]
    )
    parser.add_argument("--provider", choices=config.HARNESSES, default="codex")
    parser.add_argument("--model")
    parser.add_argument("--effort", help="Codex reasoning effort (default high, auto uses client settings)")
    parser.add_argument("--name", help="Batch prefix, default derived from the model")
    parser.add_argument("--config", help="Evaluation YAML. Explicit CLI flags override the file.")
    parser.add_argument("--timeout", type=float, help="Wall time in seconds per task")
    parser.add_argument("--tasks", default="all", help="all, pilot, a scene or primary task ID")
    parser.add_argument(
        "--single-room", action="store_true", help="Load standalone rooms for S tasks. H tasks always use HOME."
    )
    acceleration.add_thread_option(parser, auto=True)
    parser.add_argument(
        "--jobs",
        default="1",
        help="Parallel jobs. Auto uses up to one per GPU. Explicit episode counts may share GPUs.",
    )
    online = parser.add_mutually_exclusive_group()
    online.add_argument("--renderer", choices=["lumen"], help="Online observations, defaults to Lumen on demand")
    online.add_argument(
        "--realtime", action=argparse.BooleanOptionalAction, default=False, help="Use the Lumen stream for observations"
    )
    parser.add_argument(
        "--compatible", action="store_true", help="Checked cross-build Motion review or recording preparation"
    )
    parser.add_argument("--recording", type=Path, help="Render one sealed Motion archive without selecting a batch")
    parser.add_argument(
        "--video-renderer",
        choices=["lumen", "path-tracing"],
        help="Offline video under Unreal Lumen (default), experimental Unreal path tracing",
    )
    parser.add_argument("--device", choices=["auto"], default="auto")
    parser.add_argument("--samples", type=int, help="Offline path tracing samples (2-1024)")
    parser.add_argument("--isolated", action="store_true", help="Use a separate checkout-local Codex login")
    parser.add_argument(
        "--debug", action=argparse.BooleanOptionalAction, default=False, help="Keep requested RGB and depth"
    )
    parser.add_argument("--tail", type=int, help="Render the final N seconds only")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--camera", help="Robot camera name or follow")
    group.add_argument("--view", type=float, nargs=6, help="Camera XYZ followed by target XYZ")
    parser.add_argument("--summary", type=Path, help="Write verified batch metrics to a new JSON file on review")
    parser.add_argument("--mark", help="Mark a task ID as manually reviewed")
    parser.add_argument("--live", action="store_true", help="Allow model usage in run/resume")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument(
        "--native",
        nargs="?",
        type=Path,
        const=True,
        help="prepare-lumen only: export and build an Unreal library in one command",
    )
    inputs.add_argument(
        "--lumen-assets", type=Path, help="Read native or portable inputs, or export portable inputs with prepare-lumen"
    )
    inputs.add_argument(
        "--no-lumen-cache",
        action="store_true",
        help="Compile a temporary Lumen scene at startup without reading or saving a RoboCare scene pack",
    )
    parser.add_argument(
        "--cache-gib", type=int, help="Local scene cache budget, 0 disables eviction. Excludes published libraries."
    )
    parser.set_defaults(**settings)
    return parser


def _validate_run(args, parser, argv):
    if args.model is None:
        if args.provider != "codex":
            parser.error("Choose --model for Claude Code")
        args.model = MODEL
    if args.effort is None:
        args.effort = config.SUITE_EFFORT if args.provider == "codex" else "auto"
    if args.action in ("status", "review", "render", "prepare-lumen") and "--timeout" not in [
        x.split("=")[0] for x in argv
    ]:
        args.timeout = None
    if args.timeout is not None and args.action not in ("plan", "check", "run", "resume"):
        parser.error("--timeout applies to plan, check, run and resume")
    if (args.action in {"run", "resume"}) != args.live:
        parser.error("run and resume require --live and can consume model credits")
    if args.jobs != "auto" and (not args.jobs.isdigit() or int(args.jobs) < 1):
        parser.error("Use positive worker and thread counts")
    if args.summary and (args.action != "review" or args.mark):
        parser.error("Use --summary with review, separately from --mark")
    if args.mark and args.action != "review":
        parser.error("--mark is for review")


def _validate_render(args, parser):
    if args.tail is not None and args.tail <= 0:
        parser.error("--tail must be positive")
    if args.action != "render" and (args.camera or args.view or args.tail):
        parser.error("Use camera options with render")
    if args.view and (not all(map(math.isfinite, args.view)) or args.view[:3] == args.view[3:]):
        parser.error("Choose finite, distinct camera and target positions")
    if args.recording and args.single_room:
        parser.error("--recording uses the archived scene. Omit --single-room.")
    if args.compatible and args.action != "render" and not (args.action == "prepare-lumen" and args.recording):
        parser.error("--compatible requires render or prepare-lumen --recording")
    if args.native is True:
        args.native = _native_directory(args)
    if args.native and (args.action != "prepare-lumen" or args.recording):
        parser.error("--native requires prepare-lumen with a task selection")
    if args.video_renderer is not None and args.action != "render":
        parser.error("--video-renderer requires render")
    if args.action == "render" and args.video_renderer is None:
        args.video_renderer = "lumen"
    if args.video_renderer == "path-tracing":
        if args.device != "auto" or (args.samples is not None and not 2 <= args.samples <= 1024):
            parser.error("Path tracing requires --device auto and 2 to 1024 samples")
    elif args.samples is not None:
        parser.error("--samples requires --video-renderer path-tracing")
    if args.cache_gib is not None and (args.action != "prepare-lumen" or args.cache_gib < 0):
        parser.error("--cache-gib requires prepare-lumen and a nonnegative size")
    if args.cache_gib is not None and (args.lumen_assets or args.native):
        parser.error(
            "--cache-gib only applies to local cache preparation. Published libraries retain every selected opening."
        )
    if args.action == "prepare-lumen":
        args.renderer = "lumen"
        if args.cache_gib is None:
            args.cache_gib = 0 if args.tasks == "all" and not args.recording else DEFAULT_LUMEN_CACHE_GIB
    if args.realtime and args.recording:
        parser.error("Select the offline renderer with --video-renderer")
    if args.realtime:
        args.renderer = "lumen"
    if args.renderer is None:
        args.renderer = "lumen"


def _lumen_inputs(args, parser):
    publishing = args.action == "prepare-lumen" and args.lumen_assets is not None
    if publishing and args.recording:
        parser.error("Export portable assets with --tasks")
    online_lumen = args.action in ("run", "resume", "check") and args.renderer == "lumen"
    offline_lumen = args.action == "render" and args.video_renderer in ("lumen", "path-tracing")
    if offline_lumen and args.recording:
        if args.recording.is_symlink() or not args.recording.is_file():
            parser.error("Choose a sealed Motion archive file")
        args.recording = args.recording.resolve()
        args.recording_info = review.inspect(str(args.recording))
        args.single_room = args.recording_info.get("conditions", {}).get("full_home") is False
    _library(args, parser, online_lumen or offline_lumen, publishing=publishing)
    if args.renderer == "lumen" and args.action != "render" and (args.samples or args.device != "auto"):
        parser.error("Lumen uses Vulkan. Omit --samples and --device.")
    if getattr(args, "recording", None) and args.threads == "auto":
        args.threads = acceleration.auto_threads(1)
    if args.recording is not None and (
        args.action not in ("render", "prepare-lumen") or args.tasks != "all" or args.name
    ):
        parser.error("Use --recording with render or prepare-lumen and omit --tasks and --name")
    if args.video_renderer == "lumen" and (args.samples or args.device != "auto"):
        parser.error("Lumen video uses Vulkan. Omit --samples and --device.")
    if not publishing and (
        (args.renderer == "lumen" and args.action in ("run", "resume", "check", "prepare-lumen")) or offline_lumen
    ):
        _validate_library(args, parser)
    return publishing, online_lumen


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    settings = _settings(argv)
    parser = _parser(settings)
    args = parser.parse_args(argv)
    if settings and args.provider != settings.get("provider", "codex"):
        flags = {arg.split("=", 1)[0] for arg in argv}
        if "--model" not in flags:
            parser.error("Specify --model when changing the configured provider")
        if "--effort" not in flags:
            args.effort = None
    _validate_run(args, parser, argv)
    _validate_render(args, parser)
    # Lumen and the robot registry import MuJoCo. Select RM first for the in-process queue.
    if args.action in ("run", "resume"):
        acceleration.configure("rm")
    publishing, online_lumen = _lumen_inputs(args, parser)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    try:
        # setup --check already verifies every source. Live queues check once before fan-out.
        if args.action in ("run", "resume") or (args.lumen_assets and args.action != "check"):
            check_sources(args.lumen_assets, publishing=publishing)
        plan = [] if args.recording is not None else plans(args)
        if args.lumen_assets and online_lumen:
            from robocare.render.lumen_bundle import check

            check(plan, args.lumen_assets)
        if args.action == "prepare-lumen":
            if args.recording is not None:
                _, devices, _ = resources(args)
                # The child selects the recording's physics engine before importing MuJoCo.
                cmd = [
                    sys.executable,
                    "-u",
                    str(ROOT / "tools/verify_lumen.py"),
                    "--prepare",
                    "--recording",
                    str(args.recording),
                    "--cache-gib",
                    str(args.cache_gib),
                ]
                if args.compatible:
                    cmd.append("--compatible")
                try:
                    subprocess.run(cmd, check=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(devices[0])))
                except subprocess.CalledProcessError as exc:
                    # The child already printed the failure. Keep local command paths out of the summary.
                    raise SystemExit(exc.returncode) from None
                return
            if args.native or publishing:
                from tools.bulk_prepare import prepare

                destination = (args.native or args.lumen_assets).resolve()
                if args.native:
                    check_sources(destination, publishing=False)
                workers = (
                    min(8, batch.cores_.cores(quiet=True), batch.cores_.parallel_limit(1))
                    if args.jobs == "auto"
                    else int(args.jobs)
                )
                batch.cores_.check_allocation(1, workers)
                prepare(
                    plan,
                    destination,
                    native=bool(args.native),
                    workers=workers,
                    gpus=plan[0][0]["machine"]["gpu"] if args.native else None,
                )
            else:
                prepare_openings(plan, args, args.lumen_assets)
        elif args.action in ("status", "review", "render"):
            report(args, plan)
        else:
            launch(plan, args)
    except KeyboardInterrupt:
        print("Interrupted. Repeat the command to reuse completed work.", file=sys.stderr)
        raise SystemExit(130) from None
    except (ValueError, RuntimeError, OSError, subprocess.SubprocessError) as exc:
        sys.exit(str(exc))


if __name__ == "__main__":
    main()

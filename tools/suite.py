"""Plan and run the public RoboAide catalog with Codex. Only run/resume use model credits."""
import argparse
import collections
import concurrent.futures
import contextlib
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from roboaide import catalog
from roboaide.harness import batch, config, records, review
from roboaide.harness.task import find_tasks
from roboaide.robots.interface import NAMES

MODEL = "gpt-6.2-sol"
SCENES = [f"s0{i}" for i in range(1, 7)] + ["home"]


def resources(args):
    """Conservative automatic placement. Respect scheduler-visible device IDs."""
    if getattr(args, "action", None) == "prepare-lumen" and getattr(args, "lumen_assets", None):
        return "auto", [0], 1  # Exporting portable inputs only needs the CPU compiler.
    table = batch.gpu_table()
    mask = os.getenv("CUDA_VISIBLE_DEVICES")
    allowed = None if mask is None else set(mask.split(","))
    usable = [i for i in table if allowed is None or str(i) in allowed]
    usable.sort(key=lambda i: -table[i][1])
    device = args.device
    need_vulkan = (getattr(args, "video_renderer", "cycles") in ("both", "lumen", "path-tracing")
                   or (getattr(args, "renderer", None) == "lumen" and getattr(args, "action", None) != "render"))
    if need_vulkan and (device == "cpu" or not usable):
        raise ValueError("Lumen needs a visible NVIDIA GPU on this platform.")
    if device == "auto" and not usable:
        device = "cpu"
    if device != "cpu" and not usable:
        raise ValueError("No visible NVIDIA GPU with a numeric ID. Check nvidia-smi or use --device cpu.")
    if device == "cpu":
        return device, [0], 1
    lumen_only = need_vulkan and getattr(args, "video_renderer", "cycles") != "both"
    per_worker = batch.LUMEN_GPU_GB if lumen_only else batch.RENDER_GPU_GB
    available = [i for i in usable if table[i][1] >= per_worker]
    if not available and args.device == "auto" and not need_vulkan:
        print("Limited free GPU memory, selecting CPU.")
        return "cpu", [0], 1
    cards = available or usable
    cap = max(1, batch.cores_.cores(quiet=True) // (1 + args.threads))
    jobs = min(cap, len(cards)) if args.jobs == "auto" else int(args.jobs)
    if not 1 <= jobs <= len(cards):
        raise ValueError(f"Choose 1..{len(cards)} workers, one per GPU.")
    return device, cards[:jobs], jobs


def plans(args):
    selection = args.tasks.lower()
    single = None
    if selection not in ("all", "pilot", *SCENES):
        single = next((r for r in catalog.requests() if r["id"].lower() == selection), None)
        if not single:
            raise ValueError("Use all, pilot, s01..s06, home or a public task ID.")

    device, cards, jobs = resources(args) if args.action not in ("review", "status") else ("auto", [0], 1)
    prefix = args.name or args.model.lower().replace(".", "-")
    if not config.NAME_RE.fullmatch(prefix):
        raise ValueError("Use --name with a short lowercase name.")
    renderer = getattr(args, "renderer", "lumen")
    if renderer == "lumen" and not args.name:
        prefix += "-lumen-stream" if getattr(args, "realtime", False) else "-lumen"
    scenes = SCENES if selection == "all" else [single["scene"] if single else "s02" if selection == "pilot" else selection]
    counts = collections.Counter()
    result = []
    for scene in scenes:
        pilot = selection == "pilot"
        raw = dict(name=f"{prefix}-{selection if pilot or single else scene}", scene=scene, engine="rm",
                   select=dict(tasks="primary", models=["agent"]),
                   models=dict(agent=dict(harness="codex", model=args.model)),
                   dev=dict(profile="standard", images=renderer, debug=args.debug),
                   machine=dict(model_home="own" if args.isolated else "user", parallel=jobs,
                                threads=args.threads, gpu=cards, render_device=device))
        if renderer == "lumen":
            raw["dev"]["realtime"] = getattr(args, "realtime", False)
        if args.samples and args.action != "render":
            raw["dev"]["rgb_samples"] = args.samples
        if single:
            raw["select"]["primary_ids"] = [Path(single["file"]).parent.name]
        elif pilot:
            raw["select"].update(tasks=["d02-06"], robots=["tiago_dual"], episodes=1)
        if pilot:
            raw["dev"]["budget_h"] = .05
            raw["machine"].update(max_resumes=1, resume_wait_s=[5], wall_limit_h=.5)
        tasks = find_tasks(ROOT / "benchmark" / scene / "tasks")
        cfg = config.validate(raw, [Path(t).name for t in tasks], NAMES)
        eps = config.episodes(cfg)
        counts.update(ep["robot"] for ep in eps)
        result.append((raw, eps))
    if selection == "all" and sorted(counts.values()) != [80, 80, 80]:
        raise ValueError(f"Unexpected primary assignments {counts}")
    placement = f", {device}, {jobs} worker(s)" if args.action not in ("review", "status") else ""
    print(f"{sum(counts.values())} episodes {dict(counts)}{placement}")
    return result


def progress(folder):
    for journal in folder.glob("*/log.jsonl"):
        try:
            with journal.open("rb") as stream:
                stream.seek(max(0, os.fstat(stream.fileno()).st_size - 65536))
                lines = stream.read().splitlines()
            age = round(time.time() - journal.stat().st_mtime)
        except FileNotFoundError:
            continue
        last = "preparing scene and cameras"
        for line in reversed(lines):
            try:
                rec = json.loads(line)["rec"]
            except (ValueError, KeyError):
                continue
            if rec["k"] == "call":
                last = f"call {rec['call']} {rec['tool']}, simulated {rec['steps']/1000:.2f}s"
                break
            if rec["k"] == "note" and rec["what"] not in ("segment", "start"):
                last = rec["what"]
                break
        print(f"{journal.parent.name} {last}, journal updated {age}s ago", flush=True)


def inventory(plan, verify=False):
    for raw, episodes in plan:
        folder = ROOT / "runs" / raw["name"]
        progress(folder)
        index = folder / "index.jsonl"
        expected = {config.episode_name(ep) for ep in episodes}
        seen = set()
        if index.exists():
            frozen = json.loads((folder / "batch.json").read_text())
            if frozen["models"] != {"agent": dict(raw["models"]["agent"], effort=None)}:
                raise ValueError(f"Different model in {folder}")
            for line in index.read_bytes().splitlines(keepends=True):
                if not line.endswith(b"\n"):
                    print(f"Incomplete index line in {index}. Resume to repair.")
                    break
                row = json.loads(line)
                key = row["name"]
                if key in seen or key not in expected or row["file"] != key + ".tar":
                    raise ValueError(f"Unexpected or duplicate episode in {index}")
                seen.add(key)
                path = folder / row["file"]
                if path.is_symlink() or row["state"] != "finished" or path.stat().st_size != row["bytes"]:
                    raise ValueError(f"Check archive {path}")
                if verify:
                    with path.open("rb") as stream:
                        if hashlib.file_digest(stream, "sha256").hexdigest() != row["sha256"]:
                            raise ValueError(f"Checksum mismatch {path}")
                yield path, row
        print(f"{raw['name']}  {len(seen)}/{len(episodes)} recorded")


def lumen_args(args):
    if directory := getattr(args, "lumen_assets", None):
        return ["--lumen-assets", str(directory.resolve())]
    if getattr(args, "no_lumen_cache", False):
        return ["--no-lumen-cache"]
    return []


def launch(plan, args):
    configs = ROOT / "out" / "plans"
    configs.mkdir(exist_ok=True, parents=True)
    commands = []
    for raw, eps in plan:
        target = configs / (raw["name"] + ".yaml")
        # Immutable filenames avoid concurrent launchers overwriting each other's plan.
        text = yaml.safe_dump(raw, sort_keys=False)
        if target.exists() and target.read_text() != text:
            target = configs / f'{raw["name"]}-{hashlib.sha256(text.encode()).hexdigest()[:12]}.yaml'
        if not target.exists():
            with target.open("x") as stream:
                stream.write(text)
        if target.read_text() != text:
            raise ValueError(f"Plan changed at {target}")
        print(target.relative_to(ROOT), len(eps))
        commands.append([sys.executable, "-u", "-m", "roboaide.harness", "run", str(target), *lumen_args(args)])
    if args.action == "plan":
        return
    if args.action == "resume" and not any((ROOT / "runs" / raw["name"] / "batch.json").exists() for raw, _ in plan):
        sys.exit("No previous batch for this selection. Check --name, --model and --tasks.")
    if args.action == "check":
        subprocess.run(["bash", "tools/setup.sh", "--check"], check=True)
    for cmd in commands:
        subprocess.run([*cmd, "--dry-run"], check=True)
    # The CLI's own account catalog requires no model completion.
    from roboaide.harness.agent.model_tools import Codex
    home = str(ROOT / ".cache/model_tools/codex") if args.isolated else None
    result = subprocess.run(["codex", "debug", "models"], env=Codex({}, home).environment(),
                            capture_output=True, text=True, timeout=120, check=True)
    if args.model not in {entry["slug"] for entry in json.loads(result.stdout)["models"]}:
        sys.exit(f"{args.model} is absent from this Codex login's model catalog.")
    if args.action == "check":
        print("Preflight passed. No live model requests.")
        return
    for cmd, (raw, eps) in zip(commands, plan, strict=True):
        folder = ROOT / "runs" / raw["name"]
        index = folder / "index.jsonl"
        initial = index.read_bytes().count(b"\n") if index.is_file() else 0
        start = time.monotonic()
        with subprocess.Popen(cmd) as process:
            while True:
                try:
                    code = process.wait(timeout=30)
                    break
                except subprocess.TimeoutExpired:
                    progress(folder)
                    done = index.read_bytes().count(b"\n") if index.is_file() else 0
                    elapsed = time.monotonic() - start
                    estimate = ""
                    if initial < done < len(eps):
                        minutes = elapsed * (len(eps) - done) / (done - initial) / 60
                        estimate = f", roughly {minutes:.1f} min remaining at current throughput"
                    print(f"{raw['name']} {done}/{len(eps)} recorded in {elapsed:.0f}s this launch{estimate}")
        if code:
            sys.exit(f"Batch exited with code {code}. Inspect {folder} and resume with the same options.")


def tail_start(motion, seconds):
    """Count output frames including the terminal pose, even for older 10 Hz inputs."""
    steps = round((motion["last_s"] - motion["first_s"]) * 1000)
    frames = (steps + 49) // 50 + 1
    return max(0, frames / 20 - seconds)


def export(args, items, renderer="lumen"):
    """One process per device at a time, sharing prepared libraries within each worker."""
    device, cards, jobs = resources(args)
    settings = dict(device=device, samples=args.samples, camera=args.camera, view=args.view, tail=args.tail)
    if renderer in ("lumen", "path-tracing"):
        settings.update(renderer=renderer, device="auto", samples=None if renderer == "lumen" else args.samples or 32)
        settings["quality_revision"] = 2
    key = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:10]
    folder = ROOT / "out" / "videos" / key
    folder.mkdir(exist_ok=True, parents=True)

    def worker(slot):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="" if device == "cpu" else str(cards[slot]))
        libraries = tempfile.TemporaryDirectory(prefix="libraries-", dir=folder) if renderer == "cycles" else contextlib.nullcontext()
        with libraries as cache:
            for path, row in items[slot::jobs]:
                dest = folder / f"{path.parent.name}-{path.stem}-{row['sha256'][:12]}"
                if ((dest / "preview.json").is_file() and (dest / "review.mp4").is_file()
                        and (dest / "review.mp4").stat().st_size > 0):
                    print("Existing video", dest)
                    continue
                cmd = [sys.executable, "tools/motion_preview.py", str(path), str(dest),
                       "--mp4", "--renderer", renderer, "--device", settings["device"]]
                if cache:
                    cmd.extend(["--cache", cache])
                if renderer in ("lumen", "path-tracing"):
                    cmd.extend(lumen_args(args))
                if settings["samples"]:
                    cmd.extend(["--samples", str(settings["samples"])])
                if args.camera:
                    cmd.extend(["--camera", args.camera])
                if args.view:
                    cmd.extend(["--view", *map(str, args.view)])
                if args.tail:
                    motion = review.inspect(str(path))["motion"]
                    start = tail_start(motion, args.tail)
                    cmd.extend(["--start", str(start), "--limit", str(args.tail * 20)])
                print("Rendering", path, "to", dest)
                subprocess.run(cmd, env=env, check=True)

    with concurrent.futures.ThreadPoolExecutor(jobs) as pool:
        list(pool.map(worker, range(min(len(items), jobs))))


def report(args, plan):
    if getattr(args, "recording", None) is not None:
        src = args.recording
        if src.is_symlink() or not src.is_file():
            raise ValueError("Choose a sealed Motion archive file")
        src = src.resolve()
        info = review.inspect(str(src))
        with src.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        items = [(src, dict(sha256=digest, terminated=info["terminated"]))]
    else:
        items = list(inventory(plan, verify=args.action != "status"))
    counts = collections.Counter(row["terminated"] for _, row in items)
    print("Termination reasons", dict(counts))
    if args.action == "render":
        if not items:
            sys.exit("No sealed recordings to render.")
        for renderer in (("cycles", "lumen") if args.video_renderer == "both" else (args.video_renderer,)):
            export(args, items, renderer)
        return
    reviewed = 0
    for path, row in items:
        info = review.inspect(str(path)) if args.action == "review" or len(items) == 1 else None
        marker = path.parent / "reviewed" / row["sha256"]
        if args.mark and row["task"] == args.mark.lower():
            marker.parent.mkdir(exist_ok=True)
            marker.touch()
            print("Marked reviewed", path)
            args.mark = None
        reviewed += marker.is_file()
        if info is not None:
            print(row["task"], "reviewed" if marker.is_file() else "awaiting review",
                  row["terminated"], info["motion"]["frames"], "frames", path)
            for call in records.records(str(path), "call"):
                if call.get("ok") is False:
                    print("Rejected call", call["call"], call["tool"], call.get("error"))
    if args.mark:
        sys.exit("No matching sealed task in this selection.")
    print(f"{len(items)} recorded, {reviewed} reviewed. Recording status does not indicate task success.")


def prepare_openings(plan, args, destination):
    # Bound the lifetime of model and skin workspaces to one opening.
    for raw, episodes in plan:
        for ep in episodes:
            subprocess.run([sys.executable, "-u", str(ROOT / "tools/verify_lumen.py"), ep["task"],
                            "--prepare", "--episode", str(ep["episode"]), "--robot", ep["robot"],
                            "--threads", str(args.threads), "--cache-gib", str(args.cache_gib),
                            *(["--lumen-assets", str(destination)] if destination else [])], check=True,
                           env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(raw["machine"]["gpu"][0])))


def wait_for_library(folder):
    """An authoring process may still be committing the first opening."""
    lock = folder / ".build.lock"
    if lock.is_file():
        with lock.open("rb") as stream:
            fcntl.flock(stream, fcntl.LOCK_SH)
            if not any(folder.glob("?" * 64 + ".json")):
                raise ValueError("Incomplete native library. Re-run prepare-lumen --native for this selection.")


def check_sources(folder, *, publishing):
    # Verify bytes once per launch, outside the physics and camera loops.
    from roboaide.harness import fetch
    from roboaide.render import lumen_bundle

    lumen_bundle.check_revision(folder)
    problems = fetch.check_manifest(lumen_only=not publishing)
    if problems:
        name, issue = problems[0]
        raise ValueError(f"Asset source mismatch: {name} ({issue}). Restore matching assets or rebuild from the updated release.")
    if publishing:
        lumen_bundle.record_revision(folder)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["plan", "check", "run", "resume", "status", "render", "review", "prepare-lumen"])
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--name", help="Batch prefix, default derived from the model")
    parser.add_argument("--tasks", default="all", help="all, pilot, a scene or primary task ID")
    parser.add_argument("--threads", type=int, default=4, help="Physics setting per episode")
    parser.add_argument("--jobs", default="1", help="Parallel episodes or exports, 1 per GPU at most, or auto")
    online = parser.add_mutually_exclusive_group()
    online.add_argument("--renderer", choices=["cycles", "blender", "lumen"], help="Online observations, defaults to Lumen on demand")
    online.add_argument("--realtime", action="store_true", help="Use the Lumen stream for observations")
    parser.add_argument("--recording", type=Path, help="Render one sealed Motion archive without selecting a batch")
    parser.add_argument("--video-renderer", choices=["lumen", "path-tracing", "cycles", "both"],
                        help="Offline video under Unreal Lumen (default), experimental Unreal path tracing, legacy Cycles, or both Lumen and Cycles")
    parser.add_argument("--device", choices=["auto", "cuda", "optix", "cpu"], default="auto")
    parser.add_argument("--samples", type=int, help="Legacy Cycles samples (1-6) or offline path tracing samples (2-1024)")
    parser.add_argument("--isolated", action="store_true", help="Use a separate checkout-local Codex login")
    parser.add_argument("--debug", action="store_true", help="Keep requested RGB and depth")
    parser.add_argument("--tail", type=int, help="Render the final N seconds only")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--camera", help="Robot camera name or follow")
    group.add_argument("--view", type=float, nargs=6, help="Camera XYZ followed by target XYZ")
    parser.add_argument("--mark", help="Mark a task ID as manually reviewed")
    parser.add_argument("--live", action="store_true", help="Allow model usage in run/resume")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--native", nargs="?", type=Path, const=ROOT / "out/lumen-library",
                        help="prepare-lumen only: export and build an Unreal library in one command")
    inputs.add_argument("--lumen-assets", type=Path, help="Read native or portable inputs, or export portable inputs with prepare-lumen")
    inputs.add_argument("--no-lumen-cache", action="store_true",
                        help="Compile a temporary Lumen scene at startup without reading or saving a RoboAide scene pack")
    parser.add_argument("--cache-gib", type=int, help="Lumen preparation disk budget, 0 disables eviction")
    args = parser.parse_args(argv)
    if args.native and (args.action != "prepare-lumen" or args.recording):
        parser.error("--native requires prepare-lumen with a task selection")
    if args.video_renderer is not None and args.action != "render":
        parser.error("--video-renderer requires render")
    if args.action == "render" and args.video_renderer is None:
        args.video_renderer = "lumen"
    if args.video_renderer == "path-tracing":
        if args.device != "auto" or (args.samples is not None and not 2 <= args.samples <= 1024):
            parser.error("Path tracing requires --device auto and 2 to 1024 samples")
    elif args.samples is not None and not 1 <= args.samples <= 6:
        parser.error("Use 1 to 6 Cycles samples")
    if args.cache_gib is not None and (args.action != "prepare-lumen" or args.cache_gib < 0):
        parser.error("--cache-gib requires prepare-lumen and a nonnegative size")
    if args.action == "prepare-lumen":
        if args.renderer in ("blender", "cycles"):
            parser.error("prepare-lumen builds Unreal assets")
        args.renderer = "lumen"
        if args.cache_gib is None:
            args.cache_gib = 0 if args.tasks == "all" and not args.recording else 64
    if args.realtime and args.recording:
        parser.error("Select the offline renderer with --video-renderer")
    if args.realtime:
        args.renderer = "lumen"
    if args.renderer is None:
        args.renderer = "lumen"
    if args.renderer == "cycles":
        args.renderer = "blender"
    publishing = args.action == "prepare-lumen" and args.lumen_assets is not None
    if publishing and args.recording:
        parser.error("Export portable assets with --tasks")
    online_lumen = args.action in ("run", "resume", "check") and args.renderer == "lumen"
    offline_lumen = args.action == "render" and args.video_renderer in ("lumen", "path-tracing", "both")
    if (online_lumen or offline_lumen) and not args.lumen_assets and not args.no_lumen_cache:
        library = ROOT / "out" / "lumen-library"
        if (library / "library.json").is_file() or (library / ".build.lock").is_file():
            args.lumen_assets = library
    if args.no_lumen_cache or (args.lumen_assets and not publishing):
        if not (online_lumen or offline_lumen):
            parser.error("Choose a Lumen run, resume, check or video render for Lumen inputs")
        if args.lumen_assets and not args.lumen_assets.is_dir():
            parser.error("Missing published Lumen directory")
    if args.renderer == "lumen" and args.action != "render" and (args.samples or args.device != "auto"):
        parser.error("Lumen uses Vulkan. Omit --samples and --device.")
    if (args.action in {"run", "resume"}) != args.live:
        parser.error("run and resume require --live and can consume model credits")
    if args.threads < 1 or (args.jobs != "auto" and (not args.jobs.isdigit() or int(args.jobs) < 1)):
        parser.error("Use positive worker and thread counts")
    if args.recording is not None and (args.action not in ("render", "prepare-lumen") or args.tasks != "all" or args.name):
        parser.error("Use --recording with render or prepare-lumen and omit --tasks and --name")
    if args.video_renderer == "lumen" and (args.samples or args.device != "auto"):
        parser.error("Lumen video uses Vulkan. Omit --samples and --device.")
    if not publishing and ((args.renderer == "lumen" and args.action in ("run", "resume", "check", "prepare-lumen")) or offline_lumen):
        from roboaide.render.lumen import installation
        try:
            installation()
            if args.lumen_assets:
                wait_for_library(args.lumen_assets)
            if args.lumen_assets and (args.lumen_assets / "library.json").is_file():
                from roboaide.render.lumen_bundle import check_native
                check_native(args.lumen_assets)
        except (OSError, ValueError, RuntimeError) as exc:
            parser.error(str(exc))
    if args.mark and args.action != "review":
        parser.error("--mark is for review")
    if args.tail is not None and args.tail <= 0:
        parser.error("--tail must be positive")
    if args.action != "render" and (args.camera or args.view or args.tail):
        parser.error("Use camera options with render")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    try:
        if args.lumen_assets and args.action != "check":
            check_sources(args.lumen_assets, publishing=publishing)
        elif args.lumen_assets:
            from roboaide.render.lumen_bundle import check_revision
            check_revision(args.lumen_assets)
        plan = [] if args.recording is not None else plans(args)
        if args.action == "prepare-lumen":
            if args.recording is not None:
                _, devices, _ = resources(args)
                # The child selects the recording's physics engine before importing MuJoCo.
                subprocess.run([sys.executable, "-u", str(ROOT / "tools/verify_lumen.py"),
                                "--prepare", "--recording", str(args.recording), "--cache-gib", str(args.cache_gib)],
                               check=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(devices[0])))
                return
            if args.native:
                from tools.lumen_library import build
                with tempfile.TemporaryDirectory(prefix="ra-export-") as tmp:
                    folder = Path(tmp)
                    check_sources(folder, publishing=True)
                    prepare_openings(plan, args, folder)
                    build(folder, args.native.resolve())
            else:
                prepare_openings(plan, args, args.lumen_assets)
        elif args.action in ("status", "review", "render"):
            report(args, plan)
        else:
            launch(plan, args)
    except (ValueError, RuntimeError, OSError, subprocess.SubprocessError) as exc:
        sys.exit(str(exc))


if __name__ == "__main__":
    main()

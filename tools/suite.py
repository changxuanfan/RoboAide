"""Plan and run the public RoboAide catalog with Codex. Only run/resume use model credits."""
import argparse
import collections
import concurrent.futures
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from roboaide import catalog
from roboaide.harness import batch, config, devices, lifetime, records, review
from roboaide.harness.agent.util import sha_tree, write_json
from roboaide.harness.cli import check_lumen_sources as check_sources
from roboaide.harness.task import find_tasks
from roboaide.robots.interface import NAMES

MODEL = "gpt-6.3-astra"
SCENES = list(dict.fromkeys(scene for _, scene in catalog.services()))


def resources(args):
    """Conservative automatic placement. Respect scheduler-visible device IDs."""
    if getattr(args, "action", None) == "prepare-lumen" and getattr(args, "lumen_assets", None):
        return "auto", [0], 1  # Exporting portable inputs only needs the CPU compiler.
    table = batch.gpu_table()
    allowed = devices.visible_ids(os.getenv("CUDA_VISIBLE_DEVICES"))
    usable = [i for i in table if allowed is None or i in allowed]
    usable.sort(key=lambda i: -table[i][1])
    device = args.device
    if not usable and getattr(args, "action", None) == "plan":
        # Planning is also available on hosts without a local editor or GPU.
        jobs = 1 if args.jobs == "auto" else int(args.jobs)
        if jobs < 1:
            raise ValueError("Choose a positive number of workers.")
        cards = [allowed[i % len(allowed)] for i in range(jobs)] if allowed else list(range(jobs))
        return "auto", cards, jobs
    if device != "auto" or not usable:
        raise ValueError("Unreal requires Vulkan and a visible NVIDIA GPU on this platform.")
    available = [i for i in usable if table[i][1] >= batch.LUMEN_GPU_GB]
    cards = available or usable
    cap = max(1, batch.cores_.cores(quiet=True) // (1 + args.threads))
    jobs = min(cap, len(cards)) if args.jobs == "auto" else int(args.jobs)
    # Share only on explicit request. Give every usable card one job before
    # adding another, taking other users' allocations into account.
    if jobs > len(cards) and getattr(args, "action", None) in ("plan", "check", "run", "resume"):
        capacity = {g: int(table[g][1] // batch.LUMEN_GPU_GB) for g in cards}
        cards = [g for level in range(max(capacity.values())) for g in cards if capacity[g] > level]
    if not 1 <= jobs <= len(cards):
        raise ValueError(f"Only {len(cards)} workers fit the current GPU plan. Reduce --jobs or free GPU memory.")
    return device, cards[:jobs], jobs


def plans(args):
    selection = args.tasks.lower()
    pilot = selection == "pilot"
    single = None
    if selection not in ("all", *SCENES):
        key = "s02-02" if pilot else selection
        single = next((r for r in catalog.requests() if r["id"].lower() == key), None)
        if not single:
            raise ValueError("Use all, pilot, s01..s06, home or a public task ID.")

    device, cards, jobs = resources(args) if args.action not in ("review", "status") else ("auto", [0], 1)
    prefix = args.name or args.model.lower().replace(".", "-")
    if not config.NAME_RE.fullmatch(prefix):
        raise ValueError("Use --name with a short lowercase name.")
    renderer = getattr(args, "renderer", "lumen")
    if renderer == "lumen" and not args.name:
        prefix += "-lumen-stream" if getattr(args, "realtime", False) else "-lumen"
        if args.debug:
            prefix += "-debug"
    scenes = SCENES if selection == "all" else [single["scene"] if single else selection]
    counts = collections.Counter()
    result = []
    for scene in scenes:
        raw = dict(name=f"{prefix}-{selection if single else scene}", scene=scene, engine="rm",
                   select=dict(tasks="primary", models=["agent"]),
                   models=dict(agent=dict(harness="codex", model=args.model)),
                   dev=dict(profile="standard", images=renderer, debug=args.debug),
                   machine=dict(model_home="own" if args.isolated else "user", parallel=jobs,
                                threads=args.threads, gpu=cards, render_device=device))
        if renderer == "lumen":
            raw["dev"]["realtime"] = getattr(args, "realtime", False)
        if single:
            raw["select"]["primary_ids"] = [Path(single["file"]).parent.name]
        if pilot:
            raw["dev"]["budget_h"] = .05
            raw["machine"].update(max_resumes=1, resume_wait_s=[5], wall_limit_h=.5)
        tasks = find_tasks(ROOT / "benchmark" / scene / "tasks")
        cfg = config.validate(raw, [Path(t).name for t in tasks], NAMES)
        eps = config.episodes(cfg)
        counts.update(ep["robot"] for ep in eps)
        result.append((raw, eps))
    if selection == "all" and sorted(counts.values()) != [40, 40, 40]:
        raise ValueError(f"Unexpected primary assignments {counts}")
    placement = f", {device}, {jobs} worker(s)" if args.action not in ("review", "status") else ""
    archive = "Debug (requested RGB and depth)" if args.debug else "standard (Motion, no camera archive)"
    total = counts.total()
    print(f"{total} {'episode' if total == 1 else 'episodes'} {dict(counts)}{placement}. Archive: {archive}. Manual video review.")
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
        expected = {config.episode_name(ep): ep for ep in episodes}
        seen = set()
        if index.exists():
            frozen = json.loads((folder / "batch.json").read_text())
            if frozen["models"] != {"agent": dict(raw["models"]["agent"], effort=None)}:
                raise ValueError(f"Different model in {folder}")
            if frozen["dev"] != raw["dev"]:
                raise ValueError(f"Batch options differ in {folder}. Check --debug and --realtime.")
            for line in index.read_bytes().splitlines(keepends=True):
                if not line.endswith(b"\n"):
                    print(f"Incomplete index line in {index}. Resume to repair.")
                    break
                row = json.loads(line)
                key = row["name"]
                if key in seen or key not in expected or row["file"] != key + ".tar":
                    raise ValueError(f"Unexpected or duplicate episode in {index}")
                if any(row.get(field) != value for field, value in expected[key].items()):
                    raise ValueError(f"Index identity mismatch for {key} in {index}")
                seen.add(key)
                path = folder / row["file"]
                if path.is_symlink() or row["state"] != "finished" or path.stat().st_size != row["bytes"]:
                    raise ValueError(f"Check archive {path}")
                if verify:
                    with path.open("rb") as stream:
                        if hashlib.file_digest(stream, "sha256").hexdigest() != row["sha256"]:
                            raise ValueError(f"Checksum mismatch {path}")
                    manifest = records.read_json_member(str(path), records.MANIFEST)
                    ep = expected[key]
                    task_id = f'{raw["scene"]}-{ep["task"]}'
                    digest, _ = sha_tree(catalog.ROOT / raw["scene"] / "tasks" / ep["task"])
                    if not batch.matches_episode(manifest, ep, frozen["models"][ep["model"]], task_id, digest):
                        raise ValueError(f"Recording identity mismatch {path}")
                yield path, row
        print(f"{raw['name']}  {len(seen)}/{len(episodes)} recorded")


def lumen_args(args):
    if directory := getattr(args, "lumen_assets", None):
        return ["--lumen-assets", str(directory.resolve())]
    if getattr(args, "no_lumen_cache", False):
        return ["--no-lumen-cache"]
    return []


def check_model(args):
    """Inspect the account catalog without starting a model completion."""
    from roboaide.harness.agent.model_tools import Codex
    home = str(ROOT / ".cache/model_tools/codex") if args.isolated else None
    result = subprocess.run(["codex", "debug", "models"], env=Codex({}, home).environment(),
                            capture_output=True, text=True, timeout=120, check=True)
    if args.model not in {entry["slug"] for entry in json.loads(result.stdout)["models"]}:
        sys.exit(f"{args.model} is absent from this Codex login's model catalog.")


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
        commands.append([sys.executable, "-u", "-m", "roboaide.harness", "run", str(target)])
    if args.action == "plan":
        return
    scope = [raw["name"] for raw, _ in plan]
    marker = ROOT / "runs" / (".selection-" + scope[0] + ".json")
    if args.action == "resume":
        started = [name for name in scope if (ROOT / "runs" / name / "batch.json").exists()]
        if not started:
            sys.exit("No previous batch for this selection. Check --name, --model and --tasks.")
        if started != scope and (not marker.is_file() or json.loads(marker.read_text()) != scope):
            sys.exit("Resume would add unstarted batches. Specify the original --tasks or explicitly run the larger selection.")
    if args.action == "check":
        subprocess.run(["bash", "tools/setup.sh", "--check"], check=True)
    for cmd in commands:
        subprocess.run([*cmd, "--dry-run"], check=True)
    check_model(args)
    if args.action == "check":
        print("Preflight passed. No live model requests.")
        return
    if args.action == "run" and len(scope) > 1:
        marker.parent.mkdir(parents=True, exist_ok=True)
        write_json(str(marker), scope)
    for cmd, (raw, eps) in zip(commands, plan, strict=True):
        folder = ROOT / "runs" / raw["name"]
        index = folder / "index.jsonl"
        initial = index.read_bytes().count(b"\n") if index.is_file() else 0
        start = time.monotonic()
        with subprocess.Popen(lifetime.bound([*cmd, *lumen_args(args)]), start_new_session=True) as process:
            while True:
                try:
                    code = process.wait(timeout=30)
                    break
                except KeyboardInterrupt:
                    process.terminate()
                    sys.exit("Stopped. Use resume with the same selection, model and archive options.")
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
            start, limit = 0., None
            if args.tail:
                motion = review.inspect(str(path))["motion"]
                start, limit = tail_start(motion, args.tail), args.tail * 20
            if dest.exists():
                from tools.motion_preview import verify_existing
                if verify_existing(dest, recording_sha256=row["sha256"], renderer=renderer, samples=settings["samples"],
                                   camera=args.camera, view=args.view, start=start, limit=limit, compatible=compatible):
                    print("Verified video", dest)
                    continue
            cmd = [sys.executable, "tools/motion_preview.py", str(path), str(dest),
                   "--mp4", "--renderer", renderer, "--device", settings["device"]]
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
        export(args, items, args.video_renderer)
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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["plan", "check", "run", "resume", "status", "render", "review", "prepare-lumen"])
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--name", help="Batch prefix, default derived from the model")
    parser.add_argument("--tasks", default="all", help="all, pilot, a scene or primary task ID")
    parser.add_argument("--threads", type=int, default=3, help="Physics helpers per episode (default 3, use 1 to disable the pool)")
    parser.add_argument("--jobs", default="1", help="Parallel jobs. Auto uses up to one per GPU. Explicit episode counts may share GPUs.")
    online = parser.add_mutually_exclusive_group()
    online.add_argument("--renderer", choices=["lumen"], help="Online observations, defaults to Lumen on demand")
    online.add_argument("--realtime", action="store_true", help="Use the Lumen stream for observations")
    parser.add_argument("--compatible", action="store_true", help="Checked cross-build Motion review or recording preparation")
    parser.add_argument("--recording", type=Path, help="Render one sealed Motion archive without selecting a batch")
    parser.add_argument("--video-renderer", choices=["lumen", "path-tracing"],
                        help="Offline video under Unreal Lumen (default), experimental Unreal path tracing")
    parser.add_argument("--device", choices=["auto"], default="auto")
    parser.add_argument("--samples", type=int, help="Offline path tracing samples (2-1024)")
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
    parser.add_argument("--cache-gib", type=int, help="Local scene cache budget, 0 disables eviction. Excludes published libraries.")
    args = parser.parse_args(argv)
    if args.compatible and args.action != "render" and not (args.action == "prepare-lumen" and args.recording):
        parser.error("--compatible requires render or prepare-lumen --recording")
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
        parser.error("--cache-gib only applies to local cache preparation. Published libraries retain every selected opening.")
    if args.action == "prepare-lumen":
        args.renderer = "lumen"
        if args.cache_gib is None:
            args.cache_gib = 0 if args.tasks == "all" and not args.recording else 64
    if args.realtime and args.recording:
        parser.error("Select the offline renderer with --video-renderer")
    if args.realtime:
        args.renderer = "lumen"
    if args.renderer is None:
        args.renderer = "lumen"
    publishing = args.action == "prepare-lumen" and args.lumen_assets is not None
    if publishing and args.recording:
        parser.error("Export portable assets with --tasks")
    online_lumen = args.action in ("run", "resume", "check") and args.renderer == "lumen"
    offline_lumen = args.action == "render" and args.video_renderer in ("lumen", "path-tracing")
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
        if args.lumen_assets:
            check_sources(args.lumen_assets, publishing=publishing)
        plan = [] if args.recording is not None else plans(args)
        if args.lumen_assets and online_lumen:
            from roboaide.render.lumen_bundle import check
            check(plan, args.lumen_assets)
        if args.action == "prepare-lumen":
            if args.recording is not None:
                _, devices, _ = resources(args)
                # The child selects the recording's physics engine before importing MuJoCo.
                cmd = [sys.executable, "-u", str(ROOT / "tools/verify_lumen.py"),
                       "--prepare", "--recording", str(args.recording), "--cache-gib", str(args.cache_gib)]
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
                workers = min(8, batch.cores_.cores(quiet=True)) if args.jobs == "auto" else int(args.jobs)
                prepare(plan, destination, native=bool(args.native), workers=workers,
                        gpus=plan[0][0]["machine"]["gpu"] if args.native else None)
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

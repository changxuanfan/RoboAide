"""Run a fresh, timed Codex trial across rooms. One slot per task ID, with repeats allowed."""

import argparse
import json
import os
import signal
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from robocare import acceleration, paths


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", required=True, nargs="+", help="Primary task IDs, one per concurrent session")
    parser.add_argument("--name", required=True, help="Fresh experiment under runs/")
    parser.add_argument(
        "--seconds", required=True, type=int, help="Wall time per client from handoff, excluding prewarm"
    )
    acceleration.add_thread_option(parser)
    parser.add_argument("--model")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--isolated", action="store_true")
    paths.add_lumen_options(parser)
    parser.add_argument("--live", action="store_true", help="Allow real Codex calls. Omit to inspect placement only.")
    args = parser.parse_args(argv)
    if args.seconds < 1:
        parser.error("Use positive seconds")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    acceleration.configure("rm")
    from robocare.harness import batch, config, review
    from robocare.render import lumen, lumen_bundle
    from robocare.robots.interface import NAMES
    from tools import suite

    if not config.NAME_RE.fullmatch(args.name):
        parser.error("Use a short lowercase trial name")
    folder = ROOT / "runs" / args.name
    args.model = (args.model or suite.MODEL).strip()
    args.effort = config.SUITE_EFFORT
    count = len(args.tasks)
    args.device, args.jobs, args.action = "auto", str(count), "run" if args.live else "plan"
    _, cards, _ = suite.resources(args)
    trials = []
    for slot, (task, card) in enumerate(zip(args.tasks, cards, strict=True)):
        if task.lower() in ("pilot", "all", *suite.SCENES):
            parser.error("Choose individual task IDs")
        item = argparse.Namespace(**vars(args))
        item.action, item.name, item.tasks = "status", f"slot-{slot:02d}", task
        ((raw, [ep]),) = suite.plans(item)
        raw["machine"].update(gpu=[card], runs_dir=str(folder), max_resumes=0)
        raw["timeout_s"] = args.seconds
        tasks = ROOT / "benchmark" / raw["scene"] / "tasks"
        cfg = config.validate(raw, [Path(t).name for t in suite.find_tasks(tasks)], NAMES)
        print(f"Slot {slot}  GPU {card}  {ep['task']}  {ep['robot']}  {args.model}  {args.seconds}s", flush=True)
        trials.append((cfg, tasks))
    if not args.live:
        print("Placement only. Add --live to spend model credits.")
        return
    lumen.installation()
    library = args.lumen_assets
    default = ROOT / "out/lumen-library"
    if not (library or args.no_lumen_cache) and (default / "library.json").exists():
        library = default
    if library:
        suite.wait_for_library(library)
    suite.check_sources(library)
    if library:
        lumen_bundle.check([(cfg, config.episodes(cfg)) for cfg, _ in trials], library)
    paths.configure_lumen_inputs(library, args.no_lumen_cache)
    if errors := batch.preflight(trials[0][0]):
        raise SystemExit(str(errors))
    suite.check_model(args)
    for cfg, _ in trials:
        batch.check_inputs(cfg)
    folder.mkdir(parents=True, exist_ok=False)
    barrier = threading.Barrier(count, timeout=4200)
    spaced = batch._spaced_launches()

    def worker(trial):
        cfg, tasks = trial
        start = time.monotonic()
        timings = {}

        @contextmanager
        def launch():
            timings["prewarm_s"] = time.monotonic() - start
            barrier.wait()
            with spaced():
                timings["launch"] = time.time()
                yield
                print(f"{cfg['name']} launched at {timings['launch']:.3f}", flush=True)

        try:
            result = batch.run(cfg, str(tasks), launch=launch)
            if not result["sealed"]:
                raise RuntimeError(f"Interrupted trial in {result['folder']}")
            (tar,) = Path(result["folder"]).glob("*.tar")
            verified = review.inspect(str(tar))
            row = json.loads((tar.parent / batch.INDEX).read_text())
            return dict(
                **timings,
                elapsed_s=time.monotonic() - start,
                frames=verified["motion"]["frames"],
                gpu=cfg["machine"]["gpu"][0],
                model_id=args.model,
                slot=cfg["name"],
                **row,
            )
        finally:
            # Unblock camera-ready peers if another opening failed.
            if "launch" not in timings:
                barrier.abort()

    with ThreadPoolExecutor(count) as pool:
        futures = []
        for trial in trials:
            if futures:
                time.sleep(1)
            futures.append(pool.submit(worker, trial))
        rows = [f.result() for f in futures]
    (folder / "summary.json").write_text(json.dumps(rows, indent=2) + "\n")
    print(f"Verified {len(rows)} recordings in {folder}. Timed trials are for load testing only.")


if __name__ == "__main__":
    # Interrupt the launcher immediately. Linux then stops its supervised
    # children instead of waiting for a barrier or a long-running model.
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    main()

"""Prepare one portable or native opening per distinct visual layout.

The release author runs "python tools/bulk_prepare.py STAGING/visual --rigs"
after editing tasks. Only that index-generation step constructs physics worlds.
"""
import argparse
import fcntl
import json
import multiprocessing
import os
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from roboaide import catalog
from roboaide import paths as paths
from roboaide.render import lumen_bundle, standard
from roboaide.render.lumen_bundle import _identity, _selection, _verify
from roboaide.render.lumen_bundle import check as check
from tools import lumen_library


def _export(job):
    source, shared, layout, key, hint = job
    with tempfile.TemporaryDirectory(dir=shared) as tmp:
        pack = Path(tmp)
        fresh = 0

        def reuse(group, path, build):
            # Only one worker assembles each recipe, regardless of the order
            # in which openings complete. No worker holds two locks at once.
            nonlocal fresh
            ref = shared / standard.digest(group)
            with ref.open("a+") as stream:
                fcntl.flock(stream, fcntl.LOCK_EX)
                stream.seek(0)
                digest = stream.read()
                if not digest:
                    build(group, path)
                    digest = lumen_bundle._digest(path)
                    path.replace(source / "files" / digest)
                    stream.write(digest)
                    fresh += 1
                path.symlink_to(source / "files" / digest)

        standard.assemble_layout(pack, layout, reuse=reuse)
        index = lumen_bundle.publish(pack, source, key, consume=True)
        staging = pack / "hint"
        staging.write_text(json.dumps(hint))
        staging.replace(source / "hints" / index.name)
        return index, fresh


def prepare(plan, destination, *, native, workers=2, gpus=None):
    """Stage shared chunks beside the destination and never touch the per-world cache."""
    if workers < 1:
        raise ValueError("Use at least one Lumen preparation worker")
    destination = Path(destination).resolve()
    selected = _selection(plan)
    with lumen_library.writer(destination) as stage:
        if native:
            lumen_library.initialize(destination, stage)
            source = stage / "portable"
        else:
            source = destination
            if (source / "library.json").exists() or (source / "Online").exists():
                raise ValueError("Choose a separate portable export directory")
        checked, jobs = {}, []
        for layout, (key, task, hint) in selected.items():
            if (destination / (key + ".json")).is_file():
                _verify(destination, key, task, checked)
            else:
                jobs.append((source, stage, layout, key, hint))
        print(f"{len(selected)} distinct Lumen openings, {len(jobs)} to assemble", flush=True)
        if not jobs:
            return
        lumen_bundle.record_revision(source)
        (source / "hints").mkdir(exist_ok=True)
        (source / "files").mkdir(exist_ok=True)
        count = min(workers, len(jobs), os.process_cpu_count() or 1)
        if count == 1:
            built = list(map(_export, jobs))
        else:
            with ProcessPoolExecutor(max_workers=count, mp_context=multiprocessing.get_context("spawn")) as pool:
                built = list(pool.map(_export, jobs))
        print(f"Assembled {sum(n for _, n in built)} GLB chunks", flush=True)
        if native:
            lumen_library.update(source, [index for index, _ in built], destination, stage, gpus=gpus)
        else:
            for _, _, layout, key, _ in jobs:
                _verify(source, key, selected[layout][1], checked)


def _capture(job):
    """Release authors only. Bound MuJoCo, robot and skin memory to one process per opening."""
    from roboaide import acceleration

    acceleration.configure("rm")
    from roboaide.harness import records, runner, server
    from roboaide.render import lumen_assets
    from roboaide.render.visual_channels import recorded_state

    row, cache = job
    with tempfile.TemporaryDirectory() as tmp:
        run = runner.prepare_run(
            str(catalog.ROOT / Path(row["file"]).parent), tmp, run_id="index", episode=row["ordinal"],
            robot_agent=dict(kind="codex", model="local-camera-check"),
            scene_options=dict(threads=2, render_cache=cache, render_device="auto", robot=row["robot"]),
            batch_run=True,
        )
        manifest = records.online_manifest(run)
        episode = runner.build_episode(run, manifest, prewarm=False)
        try:
            episode = server.start_episode(episode, manifest, False)
            episode.continuous = False
            episode.pause_clock(True)
            backend = episode.b
            if backend.info["robot"] != row["robot"]:
                raise ValueError(f"Unexpected robot for {row['id']}")
            _, spec, state = lumen_assets.opening_inputs(Path(tmp), backend, backend.images, recorded_state(backend) or {})
            return row, spec, state
        finally:
            episode.cameras.close()
            episode.log.close()


def write_index(samples, destination, *, include_rigs=False):
    """Record only release-relative task identities and resolved layout keys."""
    destination.mkdir(exist_ok=True, parents=True)
    index = {}

    def openings():
        for row, spec, state in samples:
            task = row["id"].lower()
            key = standard.layout_key(spec, state, authoring=include_rigs)
            if key is None or task in index:
                raise ValueError(f"Missing or duplicate release opening for {task}")
            index[task] = dict(_identity(row), layout=key)
            yield key, spec, state
        if set(index) != {row["id"].lower() for row in catalog.requests()}:
            raise ValueError("Incomplete Lumen opening index")

    if include_rigs:
        from roboaide.render import rigs

        rigs.build(openings(), destination / "rigs.json.zst")
    else:
        for _ in openings():
            pass
    with tempfile.TemporaryDirectory(dir=destination) as tmp:
        path = Path(tmp) / "openings.json"
        path.write_text(json.dumps(index, sort_keys=True, indent=2) + "\n")
        path.replace(destination / path.name)
    print(f"Indexed {len(index)} tasks, {len({v['layout'] for v in index.values()})} distinct openings")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("destination", type=Path, help="Staging directory for visual/openings.json")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--rigs", action="store_true", help="Also generate visual/rigs.json.zst")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Use a positive worker count")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    with tempfile.TemporaryDirectory() as cache, multiprocessing.get_context("spawn").Pool(
        args.workers, maxtasksperchild=1
    ) as pool:
        samples = pool.imap(_capture, [(row, cache) for row in catalog.requests()])
        write_index(samples, args.destination, include_rigs=args.rigs)


if __name__ == "__main__":
    main()

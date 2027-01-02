"""Prepare portable or native Lumen inputs for the requested public tasks."""

import fcntl
import json
import multiprocessing
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from robocare.render import lumen_bundle, standard
from robocare.render.lumen_bundle import _selection, _verify
from robocare.render.lumen_bundle import check as check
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
            with ProcessPoolExecutor(
                max_workers=count, mp_context=multiprocessing.get_context("spawn"), max_tasks_per_child=1
            ) as pool:
                built = list(pool.map(_export, jobs))
        print(f"Assembled {sum(n for _, n in built)} GLB chunks", flush=True)
        if native:
            lumen_library.update(source, [index for index, _ in built], destination, stage, gpus=gpus)
        else:
            for _, _, layout, key, _ in jobs:
                _verify(source, key, selected[layout][1], checked)

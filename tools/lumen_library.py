"""Compile portable Lumen exports into an incremental, shared Unreal mesh library.

Run with the project's Python. Only the authoring host reads GLBs. Keep per-opening
transforms, live device bindings and stable Unreal object addresses separate.
"""

import argparse
import contextlib
import fcntl
import functools
import hashlib
import heapq
import json
import mmap
import re
import shutil
import sys
import tempfile
import time
from concurrent.futures import CancelledError, ThreadPoolExecutor
from pathlib import Path
from queue import SimpleQueue
from threading import Event

if __name__ == "__main__":
    _root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(_root / "src"), str(_root)]

from robocare.render import lumen_bundle as bundle
from robocare.render.gltf import Chunk


def plan(source, indexes, stage, catalog):
    """Build a delta against the authoring catalog, including other rooms in this invocation."""
    planned, jobs, resolved, checked = {}, [], {}, {}

    @functools.cache
    def load(digest):
        path = source / "files" / digest
        if digest not in checked:
            if not path.exists():
                return None
            if bundle._digest(path) != digest:
                raise ValueError("Damaged reference chunk")
            checked[digest] = True
        return Chunk(path)

    for index in indexes:
        # Within an opening the exporter already decides which actors share
        # geometry. Keep every other actor separate (especially displays).
        meshes, aliases, files, additions = {}, {}, {}, []
        listing, _ = bundle.validate_opening(source, index.stem, checked=checked)
        for name, digest in sorted(listing.items()):
            path = source / "files" / digest
            if not name.endswith(".glb"):
                files[name] = digest
                continue
            if digest in resolved:
                prior, remap = resolved[digest]
                if meshes.keys() & prior.keys():
                    raise ValueError("Duplicate actor label")
                meshes.update(prior)
                aliases.update(remap)
                continue
            chunk = load(digest)
            new, rows = [], []
            for mesh in chunk.doc["meshes"]:
                label = mesh["name"]
                if label in meshes:
                    raise ValueError("Duplicate actor label")
                key, vectors, names = chunk.signature(mesh)
                candidates = catalog.setdefault(key, [])
                positions = hashlib.sha256()
                for v in vectors:
                    positions.update(chunk.view(v))
                exact = positions.hexdigest()

                # Keep each unchanged label on its original asset if a scene
                # contains several interchangeable meshes (e.g. drawer pulls).
                def priority(candidate):
                    return (candidate.get("exact") != exact, candidate["label"] != label, candidate["names"] != names)

                for candidate in sorted(candidates, key=priority):
                    other = candidate["source"]
                    same = candidate.get("exact") == exact
                    reference = None if same else load(other)
                    if same or (reference is not None and chunk.matches(vectors, reference, candidate["vectors"])):
                        meshes[label] = candidate
                        if names != candidate["names"]:
                            aliases[label] = dict(zip(candidate["names"], names, strict=True))
                        break
                else:
                    row = dict(source=digest, exact=exact, vectors=vectors, names=names, label=label)
                    new.append(mesh)
                    rows.append(row)
                    additions.append((candidates, row))
                    meshes[label] = row
            if new:
                if len(new) == len(chunk.doc["meshes"]):
                    target = stage / ("B" + digest[:24] + ".glb")
                    target.symlink_to(path.resolve())
                else:
                    data = chunk.subset(new)
                    target = stage / ("B" + hashlib.sha256(data).hexdigest()[:24] + ".glb")
                    target.write_bytes(data)
                jobs.append(target)
                for row in rows:
                    row["group"] = target.stem
            # Drop input pages after scanning. The mapping still serves
            # sparse vector comparisons without reparsing textures.
            chunk.data.madvise(mmap.MADV_DONTNEED)
            labels = [m["name"] for m in chunk.doc["meshes"]]
            resolved[digest] = ({n: meshes[n] for n in labels}, {n: aliases[n] for n in labels if n in aliases})
        if not bundle._REQUIRED.issubset(files) or not meshes:
            raise ValueError("Incomplete scene export")
        for candidates, row in additions:
            candidates.append(row)
        planned[index.stem] = dict(meshes=meshes, aliases=aliases, files=files, input=bundle._digest(index))
    return planned, jobs


class NativeSaveError(RuntimeError):
    """A group save rejected by the editor can be retried in a fresh project."""


def _diagnostic(work):
    """Keep the package error even when later Nanite warnings fill the log."""
    errors, warnings, tail = [], [], ""
    for name in ("engine.log", "console.log"):
        try:
            with (work / name).open("rb") as log:
                log.seek(max(0, log.seek(0, 2) - 2**20))
                tail = log.read().decode(errors="replace")
        except OSError:
            continue
        for line in tail.splitlines():
            if "Error:" in line:
                errors.append(line)
            elif "Warning:" in line:
                warnings.append(line)
    saves = [line for line in errors if "LogSavePackage:" in line]
    return ("\n".join(saves or errors or warnings) or tail)[-2000:]


def compile_groups(work, jobs, *, gpu=None, cancel=None):
    from robocare.render.lumen import Editor

    started = report_at = time.monotonic()
    print(f"Starting Unreal on GPU {gpu}, {len(jobs)} group(s)", flush=True)
    editor = Editor(work, build=jobs, gpu=gpu, cancel=cancel)
    try:
        deadline = time.monotonic() + 600 + len(jobs) * 300
        while not (work / "built.json").is_file():
            if cancel is not None and cancel.is_set():
                raise CancelledError()
            error = work / "error.json"
            if error.exists():
                report = json.loads(error.read_text())
                failure = NativeSaveError if report.get("failed_save") in {job.name for job in jobs} else RuntimeError
                raise failure(report["error"] + "\n" + _diagnostic(work))
            now = time.monotonic()
            if editor.proc.poll() is not None or now > deadline:
                raise RuntimeError("Unreal build failed: " + _diagnostic(work))
            if now >= report_at:
                status = work / "building.json"
                phase = "editor startup and shader preparation"
                if status.is_file():
                    data = json.loads(status.read_bytes())
                    phase = f"{data['phase']} {data['group']}"
                done = sum((work / (job.name + ".json")).is_file() for job in jobs)
                print(f"GPU {gpu} · {phase} · {done}/{len(jobs)} saved · {now - started:.0f}s", flush=True)
                report_at = now + 20
            time.sleep(0.25)
    finally:
        editor.close()


def install_groups(work, jobs, destination):
    """Commit immutable groups independently. A failed build can resume at the next group."""
    for job in jobs:
        group = job.stem
        meshes = json.loads((work / (job.name + ".json")).read_text())
        folder = work / "RoboCareRenderer/Content/Online" / group
        files = {}
        for path in sorted(folder.rglob("*")):
            if path.is_file():
                files[path.relative_to(folder).as_posix()] = bundle._digest(path)
        if not files or not meshes:
            raise ValueError("Empty Unreal group")
        bundle.registered_meshes(group, meshes, files)
        (folder / "receipt.json").write_text(json.dumps(dict(meshes=meshes, files=files)))
        folder.rename(destination / "Online" / group)


def publish(source, dest, stage, planned, checked):
    # Validate against the installed blobs before the index becomes visible.
    for name in ("Online", "files", "library.json", "source.json"):
        (stage / name).symlink_to((dest / name).resolve(strict=True))
    groups = {}
    for key, layout in planned.items():
        for digest in layout["files"].values():
            blob = dest / "files" / digest
            if not blob.exists():
                temp = stage / digest
                shutil.copyfile(source / "files" / digest, temp)
                temp.replace(blob)
        paths, receipts = {}, {}
        for label, row in layout["meshes"].items():
            group = row["group"]
            if group not in groups:
                receipt = dest / "Online" / group / "receipt.json"
                groups[group] = (bundle._digest(receipt), json.loads(receipt.read_bytes())["meshes"])
            receipts[group], meshes = groups[group]
            # Interchange renames a single-mesh file to its source stem.
            paths[label] = meshes[group] if len(meshes) == 1 and group in meshes else meshes[row["label"]]
        index = stage / (key + ".json")
        index.write_text(
            json.dumps(
                dict(
                    files=layout["files"],
                    meshes=paths,
                    groups=receipts,
                    aliases=layout["aliases"],
                    input=layout["input"],
                )
            )
        )
        bundle.validate_opening(stage, key, checked=checked)
        index.replace(dest / index.name)


@contextlib.contextmanager
def writer(dest):
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / ".build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        # A killed authoring process may have left a portable transfer behind.
        for stale in dest.glob(".lumen-stage-*"):
            if not stale.is_symlink() and (stale / ".robocare-stage").is_file():
                shutil.rmtree(stale)
        with tempfile.TemporaryDirectory(dir=dest, prefix=".lumen-stage-") as tmp:
            (Path(tmp) / ".robocare-stage").touch()
            yield Path(tmp)


def build(source, dest, *, gpus=None):
    if source.resolve() == dest.resolve() or (source / "library.json").exists():
        raise ValueError("Choose a separate native library directory and a portable source")
    bundle.check_revision(source, required=True)
    indexes = [f for f in source.glob("*.json") if re.fullmatch("[a-f0-9]{64}", f.stem)]
    if not indexes:
        raise ValueError("Expected a portable Lumen release directory")
    with writer(dest) as stage:
        initialize(dest, stage)
        update(source, indexes, dest, stage, gpus=gpus)


def initialize(dest, stage):
    bundle.check_revision(dest)
    version = dest / "library.json"
    if version.exists():
        bundle.check_native(dest)
    elif any(f.name not in (".build.lock", "source.json", stage.name) for f in dest.iterdir()):
        raise ValueError("Expected a new destination or a matching native library")
    else:
        temp = stage / version.name
        temp.write_text(json.dumps(bundle.native_version()))
        bundle.record_revision(dest)
        temp.replace(version)
    for sub in ("Online", "files"):
        (dest / sub).mkdir(exist_ok=True)


def _batches(pending, workers):
    # UE retains imported assets for the lifetime of each editor. Distribute
    # large chunks across editor lifetimes, not just across GPUs.
    limit = 16
    count = max(workers, (len(pending) + limit - 1) // limit)
    batches = [[] for _ in range(count)]
    available = [(0, i) for i in range(count)]
    for size, job in sorted(((p.stat().st_size, p) for p in pending), reverse=True):
        used, i = heapq.heappop(available)
        batches[i].append(job)
        if len(batches[i]) < limit:
            heapq.heappush(available, (used + size, i))
    return batches


def _compile_batch(stage, batch, dest, gpu, cancel):
    for attempt in range(3):
        if cancel.is_set():
            raise CancelledError()
        with tempfile.TemporaryDirectory(dir=stage) as workspace:
            work = Path(workspace)
            try:
                compile_groups(work, batch, gpu=gpu, cancel=cancel)
            except (Exception, KeyboardInterrupt) as exc:
                # The editor sorts by filename. Only a completed save has a receipt.
                completed = [job for job in batch if (work / (job.name + ".json")).is_file()]
                install_groups(work, completed, dest)
                batch = [job for job in batch if job not in completed]
                if not batch or not isinstance(exc, NativeSaveError) or cancel.is_set():
                    raise
                detail = str(exc)
                reason = "PackageSaveHash" if "PackageSaveHash" in detail else "NativeSaveError"
                # A portable, bounded failure inventory survives temporary editor cleanup.
                with (dest / ".save-errors.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(
                        json.dumps(
                            dict(attempt=attempt + 1, gpu=gpu, reason=reason, pending=[job.name for job in batch])
                        )
                        + "\n"
                    )
                if attempt == 2:
                    raise NativeSaveError(f"{exc}\nRetry the same preparation command to resume saved groups.") from exc
                print(
                    f"{reason} on GPU {gpu}. Retrying {len(batch)} unsaved group(s) in a fresh editor "
                    f"({attempt + 2}/3).",
                    file=sys.stderr,
                    flush=True,
                )
                if cancel.wait(0.5 * (attempt + 1)):
                    raise CancelledError() from exc
            else:
                install_groups(work, batch, dest)
                return


def _compile_pending(stage, pending, dest, gpus):
    """One isolated editor per requested card, at most 16 GLBs per editor lifetime."""
    if not pending:
        return
    cards = [None] if gpus is None else list(gpus)
    if not cards or len(set(cards)) != len(cards) or (gpus is not None and not all(str(c).isdigit() for c in cards)):
        raise ValueError("Specify distinct numeric GPU IDs")
    cards = cards[: len(pending)]
    worklist = SimpleQueue()
    failed = Event()
    for batch in _batches(pending, len(cards)):
        worklist.put(batch)
    for _ in cards:
        worklist.put(None)

    def run(gpu):
        while not failed.is_set() and (batch := worklist.get()) is not None:
            try:
                _compile_batch(stage, batch, dest, gpu, failed)
            except CancelledError:
                if failed.is_set():
                    return
                raise
            except (Exception, KeyboardInterrupt):
                failed.set()
                raise
            print(f"Installed {len(batch)} groups on GPU {gpu if gpu is not None else 'default'}", flush=True)

    with ThreadPoolExecutor(max_workers=len(cards)) as pool:
        try:
            list(pool.map(run, cards))
        except BaseException:
            # Signal before the executor context waits for running editors,
            # including workers blocked on the shared shader lock.
            failed.set()
            raise


def update(source, indexes, dest, stage, *, gpus=None):
    # Larger openings generally contain most of the smaller rooms.
    def size(index):
        total = 0
        for name, digest in json.loads(index.read_bytes()).items():
            bundle.validate_entry(name, digest)
            if name.endswith(".glb"):
                total += (source / "files" / digest).stat().st_size
        return total

    inventory = dest / ".objects.json"
    catalog = json.loads(inventory.read_bytes()) if inventory.exists() else {}
    changed, checked = [], {}
    for index in indexes:
        old = dest / index.name
        if not old.is_file() or json.loads(old.read_bytes()).get("input") != bundle._digest(index):
            changed.append(index)
        else:
            bundle.validate_opening(dest, index.stem, checked=checked)
    planned, jobs = plan(source, sorted(changed, key=lambda f: (-size(f), f.name)), stage, catalog)
    pending = [job for job in dict.fromkeys(jobs) if not (dest / "Online" / job.stem / "receipt.json").exists()]
    if source == stage / "portable":
        # This invocation owns the transfer. Once the delta is fixed, UE
        # needs only pending whole GLBs and the opening metadata. Never
        # prune the caller's portable release for a two-step build.
        keep = {job.resolve(strict=True).name for job in pending if job.is_symlink()}
        keep.update(digest for layout in planned.values() for digest in layout["files"].values())
        for blob in (source / "files").iterdir():
            if blob.name not in keep:
                blob.unlink()
    print(f"{len(planned)} openings, {len(pending)} new batches", flush=True)
    _compile_pending(stage, pending, dest, gpus)
    publish(source, dest, stage, planned, checked)
    hints = dest / "preload.json"
    table = json.loads(hints.read_bytes()) if hints.exists() else {}
    for index in indexes:
        key = index.stem
        hint = source / "hints" / (key + ".json")
        if hint.exists():
            pair = json.loads(hint.read_bytes())
            table[pair["scene"] + "/" + pair["robot"]] = key
    (stage / hints.name).write_text(json.dumps(table))
    (stage / hints.name).replace(hints)
    written = stage / inventory.name
    written.write_text(json.dumps(catalog))
    written.replace(inventory)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("source", type=Path, help="Portable release created by prepare-lumen --lumen-assets")
    parser.add_argument(
        "destination",
        type=Path,
        nargs="?",
        default=Path("out/lumen-library"),
        help="Native library for the selected Unreal build (default out/lumen-library)",
    )
    parser.add_argument("--gpus", nargs="+", type=int, help="Explicit numeric GPU IDs, one concurrent editor per GPU")
    args = parser.parse_args()
    try:
        build(args.source.resolve(), args.destination.resolve(), gpus=args.gpus)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()

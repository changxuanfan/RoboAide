"""Build the default home library and exercise each robot's mounted cameras locally."""

import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

from robocare import acceleration, cores, paths
from robocare.render import lumen_bundle
from tools import setup_lumen, suite, unreal

ROOT = Path(paths.ROOT)
STORE = ROOT / ".cache/unreal"
LIBRARY = ROOT / "out/lumen-library"
PROBES = ("S02-02", "S01-01", "S01-03")


def bridge(editor):
    project = STORE / "RoboCareRenderer.uproject"
    reuse = None
    if (STORE / "UnrealEditor").resolve() == editor.resolve() and project.is_file():
        try:
            host = json.loads(editor.with_suffix(".modules").read_bytes())
            setup_lumen.validate_project(project.resolve(), host)
            reuse = project
        except (KeyError, ValueError, OSError):
            pass
    libs = sorted(STORE.glob("lib[0-9]*"))
    share = STORE / "share"
    setup_lumen.install(editor, reuse, libs, share if share.is_dir() else None)


def identity(cards):
    digest = hashlib.sha256()
    for path in (
        LIBRARY / "source.json",
        LIBRARY / "library.json",
        Path(__file__),
        ROOT / "tools/verify_lumen.py",
        *sorted((ROOT / "robocare/render").rglob("*.py")),
        *sorted((ROOT / "robocare/resident").glob("*garment*.py")),
        *sorted((ROOT / "robocare/physics").glob("_accelerated*.so")),
        ROOT / ".runtime/mujoco/build.sha256",
        *sorted(setup_lumen.SOURCE.rglob("*")),
    ):
        if path.is_file():
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    output = subprocess.check_output(
        ["nvidia-smi", "-i", ",".join(map(str, cards)), "--query-gpu=uuid,driver_version", "--format=csv,noheader"],
        text=True,
    )
    from robocare.render import lumen

    editor, project = lumen.installation()
    shaders = []
    with tempfile.TemporaryDirectory() as folder:
        config = Path(folder) / "DefaultEngine.ini"
        for hardware in sorted({lumen._request_lumen_rt(str(card)) for card in cards}):
            config.write_bytes((project.parent / "Config" / config.name).read_bytes())
            lumen.configure_shaders(config, hardware=hardware)
            shaders.append(lumen.shader_key(editor, config))
    return dict(inputs=digest.hexdigest(), devices=sorted(output.splitlines()), tasks=list(PROBES), shaders=shaders)


def verified(marker, expected):
    ddc = Path(paths.USER_CACHE) / "shaders"
    try:
        shaders = expected["shaders"]
        if not shaders or not all((ddc / key).is_file() for key in shaders):
            return False
        # A gate file can outlive the compiled artifacts after partial eviction.
        bucket = ddc / "Buckets/GlobalShaderMap"
        if not any(p.is_file() and p.stat().st_size for p in bucket.rglob("*.udd")):
            return False
        recorded = json.loads(marker.read_bytes())
        if not isinstance(recorded, dict):
            return False
        devices = recorded.pop("devices", [])
        current = dict(expected)
        compiled = recorded.pop("shaders", [])
        return (
            isinstance(devices, list)
            and isinstance(compiled, list)
            and set(current.pop("devices", [])).issubset(devices)
            and set(current.pop("shaders")).issubset(compiled)
            and recorded == current
        )
    except (OSError, KeyError, TypeError, ValueError):
        return False


def probe(slot, cards):
    for task in PROBES[slot :: len(cards)] or (PROBES[slot % len(PROBES)],):
        subprocess.run(
            [
                sys.executable,
                "-u",
                "tools/verify_lumen.py",
                task,
                "--all-cameras",
                "--lumen-assets",
                LIBRARY,
                "--threads",
                str(acceleration.auto_threads(len(cards))),
            ],
            check=True,
            env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(cards[slot])),
        )


def select_library(folder, version):
    """Switch a setup-managed library under the installer's exclusive checkout lock."""
    store = folder.parent / ".lumen-builds"

    def saved(engine):
        # Build IDs are editor metadata, not trusted path components.
        key = hashlib.sha256(engine.encode()).hexdigest()
        return store / f"{folder.name}-{key}"

    def inspect(path, locks):
        if path.is_symlink() or (path / "library.json").is_symlink():
            raise ValueError(f"Refusing to move a linked library at {path}")
        lock = path / ".build.lock"
        if not lock.is_file() or lock.is_symlink():
            raise ValueError(f"Unrecognized library at {path}. Use a fresh checkout.")
        handle = locks.enter_context(lock.open("rb"))
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        lumen_bundle.check_revision(path, required=True)
        info = json.loads((path / "library.json").read_bytes())
        if not isinstance(info, dict) or not isinstance(info.get("engine"), str) or not info["engine"]:
            raise ValueError(f"Invalid native library metadata at {path}")
        if info != dict(version, engine=info["engine"]):
            raise ValueError(f"Unknown native library format at {path}")
        return info["engine"]

    if folder.parent.is_symlink() or store.is_symlink() or folder.is_symlink():
        raise ValueError(f"Use a local directory for {folder}")
    target = saved(version["engine"])
    with ExitStack() as locks:
        previous = None
        if folder.exists() and any(folder.iterdir()):
            if not (folder / "library.json").exists():
                # Only the library writer can recover an interrupted first build.
                return
            engine = inspect(folder, locks)
            if engine == version["engine"]:
                return
            previous = saved(engine)
            if previous.exists() or previous.is_symlink():
                raise ValueError(f"Refusing to overwrite an existing library at {previous}")
        if target.is_symlink() or (target.exists() and inspect(target, locks) != version["engine"]):
            raise ValueError(f"Wrong editor cache at {target}")
        if previous:
            store.mkdir(exist_ok=True)
            folder.rename(previous)
            print(f"Saved {folder.name} for the previous Unreal build in {previous}")
        if target.exists():
            try:
                target.rename(folder)
            except OSError:
                if previous and not folder.exists():
                    previous.rename(folder)
                raise
            print(f"Restored {folder.name} for this Unreal build.")


def prepare(editor):
    if editor:
        bridge(editor.resolve(strict=True))
        version = lumen_bundle.native_version()
        for folder in (LIBRARY, LIBRARY.with_name("lumen-rooms")):
            select_library(folder, version)
        subprocess.run(
            ["./robocare.sh", "prepare-lumen", "--tasks", "all", "--native", LIBRARY, "--jobs", "auto"], check=True
        )
    lumen_bundle.check_native(LIBRARY)
    _, cards, _ = suite.resources(SimpleNamespace(action="check", jobs="auto", threads="auto", device="auto"))
    cards = sorted(cards)
    expected = identity(cards)
    marker = STORE / "cameras.json"
    if verified(marker, expected):
        print("Reusing verified camera warmup.")
        return
    if not editor:
        raise ValueError("Camera warmup is missing or outdated. Run ./robocare.sh setup.")
    with ThreadPoolExecutor(len(cards)) as pool:
        list(pool.map(lambda slot: probe(slot, cards), range(len(cards))))
    temp = marker.with_suffix(".tmp")
    temp.write_text(json.dumps(expected))
    temp.replace(marker)
    if not verified(marker, expected):
        raise ValueError("Unreal shader cache is unavailable. Check .cache/shaders and rerun setup.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("editor", nargs="?", type=Path)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--build-source", action="store_true")
    args = parser.parse_args()
    if sum([args.check, bool(args.editor), args.build_source]) != 1:
        parser.error("Choose an editor path, --build-source or --check")
    try:
        if args.build_source:
            available = cores.usable_cores()
            memory = cores.memory_gib()
            jobs = int(os.getenv("JOBS") or max(1, min(available - 1, int(memory // 3) if memory else 2)))
            if not 1 <= jobs <= available:
                raise ValueError(f"JOBS must be between 1 and {available}")
            args.editor = unreal.source_editor(jobs)
        prepare(args.editor)
    except (KeyError, OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()

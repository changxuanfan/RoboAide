"""Build the default home library and exercise each robot's mounted cameras locally."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

from robocare import acceleration, paths
from robocare.render import lumen_bundle
from tools import setup_lumen, suite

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
        *sorted((ROOT / "src/robocare/render").rglob("*.py")),
        *sorted((ROOT / "src/robocare/resident").glob("*garment*.py")),
        *sorted((ROOT / "src/robocare/physics").glob("_accelerated*.so")),
        ROOT / ".rm/build.sha256",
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
    ddc = Path(paths.USER_CACHE) / "unreal-ddc"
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


def prepare(editor):
    if editor:
        bridge(editor.resolve(strict=True))
        subprocess.run(
            ["./robocare", "prepare-lumen", "--tasks", "all", "--native", LIBRARY, "--jobs", "auto"], check=True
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
        raise ValueError("Camera warmup is missing or outdated. Run ./robocare setup.")
    with ThreadPoolExecutor(len(cards)) as pool:
        list(pool.map(lambda slot: probe(slot, cards), range(len(cards))))
    temp = marker.with_suffix(".tmp")
    temp.write_text(json.dumps(expected))
    temp.replace(marker)
    if not verified(marker, expected):
        raise ValueError("Unreal shader cache is unavailable. Check XDG_CACHE_HOME and rerun setup.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("editor", nargs="?", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check == bool(args.editor):
        parser.error("Provide either the editor path or --check")
    try:
        prepare(args.editor)
    except (KeyError, OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()

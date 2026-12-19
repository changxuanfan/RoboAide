"""Compile Lumen inputs for a single session or a reusable scene pack."""

import ast
import contextlib
import fcntl
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

from roboaide import paths

from .scene_inputs import prepare_scene, screen_images
from .visual_channels import physical_look


def cache_root():
    return (Path(paths.USER_CACHE) / "lumen").resolve()


def fingerprint(folder, spec, state, *, portable=False):
    # The worker bakes the initial materials, graph and fixed look. A new
    # layout, object library, display binding or export format needs a new bake.
    look = {k: v for k, v in spec["look"].items() if k != "machine"}
    digest = hashlib.sha256()
    for name in ("blender_worker.py", "lumen_stage.py", "liquid_geometry.py"):
        # Formatting and comments do not change baked geometry.
        digest.update(ast.dump(ast.parse(Path(__file__).with_name(name).read_bytes())).encode())
    with (folder / "static.npz").open("rb") as file:
        digest.update(hashlib.file_digest(file, "sha256").digest())

    if portable:
        # Published openings travel with the pinned, verified data release.
        # Local absolute paths and extraction timestamps vary between machines.
        digest.update(b"portable-v1")
        digest.update(paths.pack_release()["manifest_sha256"].encode())

    def stamp(x):
        if isinstance(x, dict):
            return {k: stamp(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [stamp(v) for v in x]
        # Derived skin files already carry the generator and model digest.
        # The optional wrinkle map can be absent. Its temporary directory
        # must never enter a reusable scene key.
        if isinstance(x, str) and os.path.isabs(x) and "skin_uv" in Path(x).parts:
            if portable:
                # Generated filenames can include a hash of the checkout path.
                if not os.path.isfile(x):
                    return ["skin", None]
                with open(x, "rb") as f:
                    return ["skin", hashlib.file_digest(f, "sha256").hexdigest()]
            return ["skin", Path(x).name, os.path.isfile(x)]
        if portable and isinstance(x, str) and x.startswith(paths.ASSETS + os.sep):
            return ["asset", os.path.relpath(x, paths.ASSETS)]
        if portable and isinstance(x, str) and os.path.isabs(x):
            if x.startswith(paths.BENCHMARK + os.sep):
                return ["benchmark", os.path.relpath(x, paths.BENCHMARK)]
            if os.path.isfile(x):
                with open(x, "rb") as f:
                    return ["input", hashlib.file_digest(f, "sha256").hexdigest()]
            if x.startswith(paths.ROOT + os.sep):
                return ["project", os.path.relpath(x, paths.ROOT)]
            raise ValueError("Cannot publish a machine-specific Lumen input")
        if isinstance(x, str) and os.path.isabs(x) and os.path.isfile(x):
            if x.startswith(paths.CACHE + os.sep):
                with open(x, "rb") as f:
                    return ["temporary", hashlib.file_digest(f, "sha256").hexdigest()]
            st = os.stat(x)
            return [x, st.st_size, st.st_mtime_ns]
        return x

    digest.update(json.dumps(stamp([dict(spec, look=look), state]), sort_keys=True).encode())
    return digest.hexdigest()


@contextlib.contextmanager
def pin(pack):
    """A scene may be shared between readers. Never evict an in-use pack."""
    with pack.with_suffix(".use").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_SH)
        yield


def trim(cache, keep, limit):
    """Best-effort LRU on complete packs produced here. Ignore other files."""
    if limit <= 0:
        return
    entries = []
    for marker in cache.glob("*/.roboaide-pack"):
        folder = marker.parent
        if folder.is_symlink() or len(folder.name) != 64 or any(c not in "0123456789abcdef" for c in folder.name):
            continue
        try:
            entries.append((marker.stat().st_mtime_ns, int(marker.read_text()), folder))
        except (OSError, ValueError):
            continue
    total = sum(row[1] for row in entries)
    for stamp, size, folder in sorted(entries):
        if total <= limit:
            break
        if folder == keep:
            continue
        try:
            with folder.with_suffix(".use").open("a") as handle:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                if (folder / ".roboaide-pack").stat().st_mtime_ns == stamp:
                    shutil.rmtree(folder)
                    total -= size
        except OSError:
            continue


def account(pack, gib):
    """Record disk usage once after import. A zero budget keeps explicitly prepared sets."""
    marker = pack / ".roboaide-pack"
    if marker.exists():
        marker.touch()
        return
    try:
        size = sum(p.stat().st_size for p in pack.rglob("*") if p.is_file())
        marker.write_text(str(size))
        trim(pack.parent, pack, gib * 2**30)
    except OSError:
        # A cache accounting failure must not discard an observation.
        pass


def _compile(folder, backend, source, exp, machine, state):
    from . import presets
    from .blender import BlenderRenderer

    compiler = BlenderRenderer(backend.model, workdir=str(folder), prepared=(exp, machine))
    try:
        path = folder / "initial.npz"
        exp.write_frame(backend.data, str(path))
        compiler._send(
            dict(
                op="lumen",
                frame=str(path),
                state=state,
                settings=source.settings or presets.AGENT,
                out=str(folder / "unused"),
            )
        )
    finally:
        compiler.close()


def prepare(folder, backend, source, state, leases=None, *, allow_build=False, transient=False):
    from . import presets

    look = source.look if source.look is not None else source.look_fn(backend)
    look = physical_look(backend, look)
    look["machine"] = dict(look.get("machine") or {}, device="cpu")
    if transient:
        look["machine"]["cache_dir"] = str(folder / "libraries")
    # An infinite environment is a Blender world shader, absent from GLB.
    # Give just that panorama a distant visual surface in the Lumen pack.
    look = presets.daylight(look)
    if look.get("env_view") and not look.get("backdrop"):
        look = dict(look, backdrop=dict(look["env_view"], center=(0, 0, 1.5), ground_z=-200., radius=160.))
    exp, machine = prepare_scene(backend.model, str(folder), look)
    spec = json.loads((folder / "static.json").read_bytes())
    state = screen_images(state)
    if published := getattr(source, "published", None):
        from .lumen_bundle import mount

        mount(folder, published, fingerprint(folder, spec, state, portable=True))
        return exp, spec, None
    if transient:
        _compile(folder, backend, source, exp, machine, state)
        # All required mesh and texture bytes are embedded in the GLBs.
        shutil.rmtree(folder / "libraries", ignore_errors=True)
        for name in ("static.npz", "static.json", "initial.npz", "deform.bin"):
            (folder / name).unlink(missing_ok=True)
        return exp, spec, None
    cache = cache_root()
    cache.mkdir(parents=True, exist_ok=True)
    key = fingerprint(folder, spec, state)
    pack = cache / key
    if leases is not None:
        leases.enter_context(pin(pack))
    with (cache / (key + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not pack.exists():
            if not allow_build:
                raise RuntimeError(
                    f"Missing prepared Lumen scene {key}. Run ./ra prepare-lumen --tasks TASK or ./ra prepare-lumen --recording ARCHIVE."
                )
            print("Building Lumen assets once", key, flush=True)
            _compile(folder, backend, source, exp, machine, state)
            with tempfile.TemporaryDirectory(dir=cache) as tmp:
                files = [
                    "bindings.json",
                    "heads.npz",
                    "lumen.json",
                    "lumen-meta.json",
                    *json.loads((folder / "lumen.json").read_bytes())["chunks"],
                ]
                files.extend(p.name for p in folder.glob("*.png"))
                for name in files:
                    shutil.move(folder / name, Path(tmp) / name)
                os.rename(tmp, pack)
        for path in pack.iterdir():
            if path.is_file() and not path.name.startswith("."):
                (folder / path.name).symlink_to(path)
    if destination := getattr(source, "export_dir", None):
        from .lumen_bundle import publish

        key = fingerprint(folder, spec, state, portable=True)
        print("Published", publish(pack, destination, key), flush=True)
        source.export_key = key
    for name in ("static.npz", "static.json", "initial.npz", "deform.bin"):
        (folder / name).unlink(missing_ok=True)
    return exp, spec, pack

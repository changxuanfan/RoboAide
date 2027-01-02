"""Compile Lumen inputs for a single session or a reusable scene pack."""

import contextlib
import fcntl
import functools
import hashlib
import json
import math
import os
import shutil
import tempfile
from pathlib import Path

from robocare import paths

from .lumen_bundle import _compiler, published_key
from .scene_inputs import prepare_scene, screen_images
from .visual_channels import physical_look


def cache_root():
    return (Path(paths.USER_CACHE) / "lumen").resolve()


def fingerprint(folder, spec, state, *, portable=False):
    # Use the resolved layout itself for approved release assets. Never use
    # a task ID or a preload prediction as the runtime geometry selector.
    if portable and "objects" in spec:
        from .standard import layout_key

        layout = layout_key(spec, state)
        if layout is not None:
            return published_key(layout)
    # Custom compositions and a mutable local cache also need local inputs.
    look = {k: v for k, v in spec["look"].items() if k != "machine"}
    digest = _compiler().copy()
    with (folder / "static.npz").open("rb") as file:
        digest.update(hashlib.file_digest(file, "sha256").digest())

    digest.update(paths.pack_release()["manifest_sha256"].encode())
    if portable:
        # Published openings travel with the pinned, verified data release.
        # Local absolute paths and extraction timestamps vary between machines.
        digest.update(b"portable-v1")

    @functools.cache
    def content(x):
        with open(x, "rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest()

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
            return ["input", content(x)]
        return x

    if not portable:
        for path in sorted({Path(a["file"]).with_name("visual.json") for a in look.get("assets", ()) if a.get("file")}):
            if path.exists():
                digest.update(content(path).encode())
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
    for marker in cache.glob("*/.robocare-pack"):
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
                if (folder / ".robocare-pack").stat().st_mtime_ns == stamp:
                    shutil.rmtree(folder)
                    total -= size
        except OSError:
            continue


def account(pack, gib):
    """Record disk usage once after import. A zero budget keeps explicitly prepared sets."""
    marker = pack / ".robocare-pack"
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


def _same_liquid_bindings(before, after):
    """Check static bindings while allowing changing procedural wet footprints."""
    before = [s for s in before if s.get("shape") != "patch"]
    after = [s for s in after if s.get("shape") != "patch"]
    if len(before) != len(after):
        return False
    for old, new in zip(before, after, strict=True):
        if old == new:
            continue
        if old.get("shape") == "body" and old.get("kind") == "water":
            if dict(old, kind="oil") == new:
                continue
            # Liquid axes are rounded to four places. Settling a bottle in
            # 4.2 can change a single last digit. This is only a static
            # lookup: keep the live axis, volume and pose in the frame.
            u, v = old.get("axis"), new.get("axis")
            if u and v and len(u) == len(v) == 3 and dict(old, axis=v) == new and math.dist(u, v) <= 0.000100001:
                continue
            # Earlier packs included the handle when centring the cup, shifting
            # the liquid by up to 15 mm. Reuse only the static mesh pack.
            if (
                old.get("name") == "lidded_cup"
                and old.get("target") == "lidded_cup_water"
                and {**old, "center": new.get("center"), "axis": new.get("axis")} == new
            ):
                a, b = old.get("center"), new.get("center")
                u, v = old.get("axis"), new.get("axis")
                if (
                    a
                    and b
                    and len(a) == len(b) == 3
                    and abs(a[2] - b[2]) <= 0.0003
                    and math.dist(a[:2], b[:2]) <= 0.016
                    and u
                    and v
                    and len(u) == len(v) == 3
                    and math.dist(u, v) <= 0.0003
                ):
                    continue
        if old.get("shape") == "jet" and "z" in old:
            # The outlet is rounded to four places as well, and the hand shower swings by microns while it runs.
            z, top = new.get("z"), new.get("top") or ()
            if (
                type(z) in (int, float)
                and 0 <= z < old["top"][2]
                and len(top) == 3
                and max(abs(p - q) for p, q in zip(old["top"], top, strict=True)) <= 0.000100001
                and dict(old, z=z, top=top) == new
            ):
                continue
        return False
    return True


def _assembly_state(spec, state):
    """Allow only known differences in live liquid columns and jet height."""
    shapes = state.get("liquid:shapes", ())
    liquid = any(s.get("kind") in ("oil", "water") or s.get("shape") in ("jet", "patch") for s in shapes)
    if not liquid:
        return state
    from . import rigs, standard

    root = Path(paths.ASSETS)
    index = root / "visual" / "index.json"
    if not index.is_file() or standard.layout_key(spec, state) is not None:
        return state
    match = None
    for key in json.loads(index.read_bytes()).get(rigs.rig_id(spec), ()):
        prior = standard._read(root, key)["opening"].get("liquid:shapes", ())
        if prior == shapes or not _same_liquid_bindings(prior, shapes):
            continue
        candidate = {**state, "liquid:shapes": prior}
        if standard.layout_key(spec, candidate) == key:
            if match is not None:
                raise ValueError("Ambiguous liquid opening. Prepare a matching Lumen layout.")
            match = candidate
    return state if match is None else match


def _compile(folder, spec, state):
    from .standard import assemble

    assemble(folder, spec, state)


def opening_inputs(folder, backend, source, state, *, transient=False):
    from . import presets

    look = source.look if source.look is not None else source.look_fn(backend)
    look = physical_look(backend, look)
    look["machine"] = dict(look.get("machine") or {}, device="cpu")
    if transient:
        look["machine"]["cache_dir"] = str(folder / "libraries")
    # Represent the distant environment with a textured sphere.
    look = presets.daylight(look)
    if look.get("env_view") and not look.get("backdrop"):
        look = dict(look, backdrop=dict(look["env_view"], center=(0, 0, 1.5), ground_z=-200.0, radius=160.0))
    exp, _ = prepare_scene(backend.model, str(folder), look)
    spec = json.loads((folder / "static.json").read_bytes())
    return exp, spec, screen_images(state)


def prepare(folder, backend, source, state, leases=None, *, allow_build=False, transient=False):
    exp, spec, state = opening_inputs(folder, backend, source, state, transient=transient)
    state = _assembly_state(spec, state)
    if published := getattr(source, "published", None):
        from .lumen_bundle import mount

        mount(folder, published, fingerprint(folder, spec, state, portable=True))
        return exp, spec, None
    if destination := getattr(source, "export_dir", None):
        from .lumen_bundle import publish

        key = fingerprint(folder, spec, state, portable=True)
        _compile(folder, spec, state)
        print("Published", publish(folder, destination, key), flush=True)
        source.export_key = key
        return exp, spec, None
    if transient:
        _compile(folder, spec, state)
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
                    f"Missing prepared Lumen scene {key}. Run ./robocare.sh prepare-lumen --tasks TASK or ./robocare.sh prepare-lumen --recording ARCHIVE."
                )
            print("Building Lumen assets once", key, flush=True)
            _compile(folder, spec, state)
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
    for name in ("static.npz", "static.json", "initial.npz", "deform.bin"):
        (folder / name).unlink(missing_ok=True)
    return exp, spec, pack

"""Where things are. Every path the engine uses starts from a name defined here."""
import hashlib
import json
import os
import tempfile
from functools import lru_cache
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))          # the repository
ASSETS = os.path.join(ROOT, "assets")                 # the asset pack: one folder per object, the catalogue, shared pictures, and under
OBJECTS = os.path.join(ASSETS, "objects")             # library/ the files taken as they are from their sources (environment maps, fonts,
LIBRARY = os.path.join(ASSETS, "library")             # the body mesh)
BENCHMARK = os.path.join(ROOT, "benchmark")        # the scenes: one folder per room (its data/ holds the room's files), home/ and shared/
PACKAGE = os.path.join(ROOT, "roboaide")            # the engine; its data files sit beside the code that reads them
THIRD_PARTY = os.path.join(ROOT, "third_party")      # robot models and controller weights, fetched unchanged from their sources
# An episode runs in its own process. Keep the files needed by the simulator and its render subprocesses together
# until that process exits. A new process always starts with an empty directory, even when the caller has a warm cache.
_SCRATCH = tempfile.TemporaryDirectory(prefix="roboaide-")
CACHE = _SCRATCH.name
# Offline fitting can keep its trial contact shapes across invocations.
USER_CACHE = os.path.join(os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache"), "roboaide")


PACK_FOLDERS = ("library/", "prints/", "wear/", "resident/", "objects/")


# Local input locations belong to a launcher or a single episode process, never to a recording.
LUMEN_ASSETS = None
NO_LUMEN_CACHE = False
_LUMEN_ONLY = os.path.isfile(os.path.join(ROOT, ".venv", ".lumen-only"))


def add_lumen_options(parser):
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--lumen-assets", type=Path)
    group.add_argument("--no-lumen-cache", action="store_true")


def configure_lumen_inputs(directory=None, transient=False):
    global LUMEN_ASSETS, NO_LUMEN_CACHE
    if directory and transient:
        raise ValueError("Select published assets or a transient build")
    LUMEN_ASSETS = Path(directory).resolve() if directory else None
    NO_LUMEN_CACHE = transient


def lumen_arguments():
    if LUMEN_ASSETS:
        return ["--lumen-assets", str(LUMEN_ASSETS)]
    return ["--no-lumen-cache"] if NO_LUMEN_CACHE else []


def published_looks():
    return _LUMEN_ONLY or LUMEN_ASSETS is not None


def local(value):
    """A description as this machine reads it: every string that names a file of the asset pack by its path inside the pack becomes
    the full path. Containers are handled; everything else is returned as it is."""
    if isinstance(value, dict):
        return {k: local(v) for k, v in value.items()}
    if isinstance(value, list):
        return [local(v) for v in value]
    if isinstance(value, str) and value.startswith(PACK_FOLDERS) and os.path.exists(os.path.join(ASSETS, value)):
        return os.path.join(ASSETS, value)
    return value


def room_data(room, *name):
    """A file of a room's data/ folder (the folder itself when no name is given)."""
    return os.path.join(BENCHMARK, room, "data", *name)


# The asset pack format this code reads: assets/manifest.json "format" (a pack without the key is format 1, the 0.2.0 release). A pack
# of another format fails at the first object lookup with both numbers, not later inside the model build on a joint role or a file it lacks.
PACK_FORMAT = 2
_pack_checked = set()


def pack_release():
    with open(os.path.join(PACKAGE, "data", "asset_release.json"), encoding="utf-8") as f:
        return json.load(f)


def read_pack_manifest(assets, expected, *, strict):
    """Check the manifest identity. Only fetch checks the hashes of all payload files."""
    man = os.path.join(assets, "manifest.json")
    try:
        with open(man, "rb") as f:
            data = f.read()
        m = json.loads(data)
    except (OSError, ValueError) as e:
        raise RuntimeError(f"cannot read {man}: {e}") from e
    if not isinstance(m, dict):
        raise RuntimeError(f"invalid asset manifest in {man}")
    fmt, version = m.get("format", 1), m.get("version", "?")
    if fmt != PACK_FORMAT:
        raise RuntimeError(f"the asset pack in {assets} is format {fmt} (manifest version {version}), but this code reads format {PACK_FORMAT}")
    if expected is not None and version != expected["version"]:
        raise RuntimeError(f"found asset pack {version} (format {fmt}), expected {expected['version']} (format {PACK_FORMAT})")
    if strict and hashlib.sha256(data).hexdigest() != expected["manifest_sha256"]:
        raise RuntimeError(f"manifest SHA-256 differs from the one for asset pack {version}")
    return m


def check_pack(assets=None, *, strict=False):
    """Check the checkout's pack version once on first use. Custom development folders need only a compatible format.
    Formal preflight always requires a fresh exact manifest match and returns its verified SHA-256."""
    assets = assets or ASSETS
    if not strict and assets in _pack_checked:
        return
    if strict or os.path.isfile(os.path.join(assets, "manifest.json")):
        try:
            expected = pack_release() if strict or assets == ASSETS else None
            read_pack_manifest(assets, expected, strict=strict)
        except (RuntimeError, OSError, ValueError) as e:
            raise RuntimeError(f"{e}. Fetch the matching pack (python -m roboaide.harness fetch, docs/assets.md)") from e
    _pack_checked.add(assets)
    if strict:
        return expected["manifest_sha256"]


def object_dir(name):
    """The folder of a published object."""
    check_pack()
    return os.path.join(OBJECTS, name)


@lru_cache(maxsize=1)
def published_blend_names():
    """Logical source names for published Lumen views, even without source files."""
    manifest = read_pack_manifest(ASSETS, pack_release(), strict=True)
    return frozenset(os.path.join(ASSETS, name) for name in manifest["files"] if name.endswith(".blend"))

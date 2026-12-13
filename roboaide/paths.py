"""Where things are. Every path the engine uses starts from a name defined here."""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))          # the repository
ASSETS = os.path.join(ROOT, "assets")                 # the asset pack: one folder per object, the catalogue, shared pictures, and under
OBJECTS = os.path.join(ASSETS, "objects")             # library/ the files taken as they are from their sources (environment maps, fonts,
LIBRARY = os.path.join(ASSETS, "library")             # the body mesh)
BENCHMARK = os.path.join(ROOT, "benchmark")        # the scenes: one folder per room (its data/ holds the room's files), home/ and shared/
PACKAGE = os.path.join(ROOT, "roboaide")            # the engine; its data files sit beside the code that reads them
THIRD_PARTY = os.path.join(ROOT, "third_party")      # robot models and controller weights, fetched unchanged from their sources
CACHE = os.path.join(ROOT, "out", "runtime")          # what this machine makes for itself and can make again: render caches, drawn device
                                                      # screens, records of failed builds. Nothing here is published; the run time writes
                                                      # only here, into the run folder and into the model's workspace.
# What the run time derives from the asset pack and can derive again (fitted garments, garment layering, skin texture coordinates):
# the user's cache folder ($XDG_CACHE_HOME/roboaide, by default ~/.cache/roboaide). The pack itself is never written.
USER_CACHE = os.path.join(os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache"), "roboaide")


PACK_FOLDERS = ("library/", "prints/", "wear/", "resident/", "objects/")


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


def check_pack(assets=None):
    """Raise when the asset pack in assets/ is not of PACK_FORMAT. Checked once per pack folder and process; a folder without a manifest
    (no pack fetched) is left to the caller, which reports the missing object."""
    assets = assets or ASSETS
    if assets in _pack_checked:
        return
    man = os.path.join(assets, "manifest.json")
    if os.path.isfile(man):
        with open(man, encoding="utf-8") as f:
            m = json.load(f)
        got = m.get("format", 1)
        if got != PACK_FORMAT:
            raise RuntimeError(f"the asset pack in assets/ is format {got} (manifest version {m.get('version', '?')}), but this code reads "
                               f"format {PACK_FORMAT}: fetch the pack that matches this code (python -m roboaide.harness fetch, docs/assets.md)")
    _pack_checked.add(assets)


def object_dir(name):
    """The folder of a published object."""
    check_pack()
    return os.path.join(OBJECTS, name)

"""Where things are. Every path the engine uses starts from a name defined here."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))          # the repository
ASSETS = os.path.join(ROOT, "assets")                 # the asset pack: one folder per object, the catalogue, shared pictures, and under
OBJECTS = os.path.join(ASSETS, "objects")             # library/ the files taken as they are from their sources (environment maps, fonts,
LIBRARY = os.path.join(ASSETS, "library")             # the body mesh)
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


def object_dir(name):
    """The folder of a published object."""
    return os.path.join(OBJECTS, name)

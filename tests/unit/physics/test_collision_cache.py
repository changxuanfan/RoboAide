"""The collision cache (roboaide/physics/asset.collision_folder): a cached folder is used only when complete, an incomplete one is
written anew from collision.npz and swapped in by rename.

Regression: a partial restore left a cached folder (fill_plunger) without 4 of its 16 hull files; the old loader trusted
any existing folder, so every S04 build failed with "Error opening file .../body_c3.obj".

Unit, temporary cache (the machine's cache is not touched): a missing folder is written; a complete folder is reused untouched
(same inodes and modification times); a folder with a file removed and a file truncated is repaired (every file at the pieces'
bytes, the same path, no temporary or set-aside folder left); an empty folder is repaired.

    PYTHONPATH=. .venv/bin/python tests/unit/physics/test_collision_cache.py
"""
import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
from tests.helpers import Check

OBJ = "fill_plunger"


def stats(d):
    return {f: (os.stat(os.path.join(d, f)).st_ino, os.stat(os.path.join(d, f)).st_mtime_ns) for f in sorted(os.listdir(d))} | \
        {".": (os.stat(d).st_ino, os.stat(d).st_mtime_ns)}


def unit(C):
    from roboaide.physics import asset
    saved = asset.COLLISION_CACHE
    cache = tempfile.mkdtemp(prefix="roboaide_collcache_")
    try:
        asset.COLLISION_CACHE = cache
        from roboaide.physics import collision_pack
        files = asset.collision_texts(OBJ)
        infos = sorted(collision_pack.listing(os.path.join(asset.folder(OBJ), "collision.npz")))

        def fresh():
            asset._unpacked.pop(OBJ, None)
            return asset.collision_folder(OBJ)

        def exact(d):
            return all(open(os.path.join(d, f), "rb").read() == b for f, b in files.items())

        def leftovers():
            return sorted(n for n in os.listdir(cache) if n != os.path.basename(out))

        out = fresh()
        C.ok("missing folder: written, every file at the pieces' bytes", exact(out), f"{len(files)} files")
        before = stats(out)
        again = fresh()
        C.ok("complete folder: reused untouched (same path, inodes and mtimes)", again == out and stats(out) == before)

        names = sorted(files)
        os.remove(os.path.join(out, names[3]))
        with open(os.path.join(out, names[0]), "r+b") as f:
            f.truncate(10)
        C.ok("damaged folder is incomplete for the check", not asset._complete(out, infos))
        rep = fresh()
        C.ok("damaged folder (1 file removed, 1 truncated): repaired at the same path", rep == out and exact(out), names[3] + ", " + names[0])
        C.ok("no temporary or set-aside folder left after the repair", not leftovers(), leftovers())
        C.ok("repaired folder is then reused untouched", (lambda s: fresh() == out and stats(out) == s)(stats(out)))

        for f in os.listdir(out):
            os.remove(os.path.join(out, f))
        C.ok("empty folder: repaired", fresh() == out and exact(out) and not leftovers())
    finally:
        asset.COLLISION_CACHE = saved
        asset._unpacked.clear()
        shutil.rmtree(cache, ignore_errors=True)


if __name__ == "__main__":
    C = Check("collision cache: complete-folder check and atomic repair")
    unit(C)
    C.done()

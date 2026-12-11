"""Rule 3 of the repository layout: the run time reads only the public part of the repository and the assets, and writes only to
the cache, the run folder and the model's workspace.

It builds one S01 task with the stand-in robot, steps it for half a simulated second, then builds a household scene (the infant and
the mother: fitted garments, layering, the printed suit), and records every file the process opens. The user cache starts empty (a
new XDG_CACHE_HOME), so whatever the pack does not publish is derived here and must be written to the cache, never into assets/
or into the package's data (roboaide/, benchmark/).

    PYTHONPATH=. .venv/bin/python tests/system/test_clean_checkout.py [task name]

FAIL: a write outside the allowed places, or a read from workshop/ or tests/ (a public checkout does not have the workshop).
Not covered here: the Blender renderer runs in its own process (its reads are checked when the asset pack is made).
"""
import collections
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(ROOT)
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ["XDG_CACHE_HOME"] = tempfile.mkdtemp(prefix="roboaide-cache-")        # before roboaide.paths is imported
task = sys.argv[1] if len(sys.argv) > 1 else "fetch-cup-right-hand"
writes, reads = collections.Counter(), collections.Counter()


def hook(event, args):
    if event != "open":
        return
    path, mode = args[0], args[1]
    if not isinstance(path, (str, bytes, os.PathLike)):
        return
    p = os.path.realpath(os.fspath(path))
    p = p.decode() if isinstance(p, bytes) else p
    if os.sep + "__pycache__" + os.sep in p:
        return                                # Python's own byte-code cache, written by the interpreter on first import
    if mode is None:                          # os.open (tempfile.mkstemp, ...): the flags say whether it writes
        write = bool(args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT))
    else:
        write = any(c in str(mode) for c in "wax+")
    (writes if write else reads)[p] += 1


sys.addaudithook(hook)
import mujoco

from benchmark.s01 import adapter
from roboaide import paths

backend, _, _ = adapter.build_opening(task)
for _ in range(250):
    mujoco.mj_step(backend.model, backend.data)
from roboaide.resident import household_poses

household_poses.small_scene("stand", ["baby", "mother"])

real = os.path.realpath(ROOT)
under = lambda p, d: p == d or p.startswith(d.rstrip(os.sep) + os.sep)
ALLOWED_WRITES = [os.path.realpath(paths.CACHE), os.path.realpath(os.path.join(ROOT, "runs")), os.path.realpath(tempfile.gettempdir()),
                  "/tmp", "/dev", os.path.expanduser("~/.cache"), os.path.realpath(paths.USER_CACHE)]
assets = os.path.realpath(paths.ASSETS)
in_assets = sorted(p for p in writes if under(p, assets))
in_package = sorted(p for p in writes if any(under(p, os.path.join(real, top)) for top in ("roboaide", "benchmark")))
bad_writes = sorted(p for p in writes if not any(under(p, d) for d in ALLOWED_WRITES))
bad_reads = sorted(p for p in reads if under(p, os.path.join(real, "workshop")) or (under(p, os.path.join(real, "tests")) and not p.endswith("test_clean_checkout.py")))
fails = 0
for what, bad in (("the run time writes nothing into the asset pack (assets/)", in_assets),
                  ("the run time writes nothing into the package and its data (roboaide/, benchmark/)", in_package),
                  ("the run time writes only to the cache, the run folder and temporary places", bad_writes),
                  ("the run time reads nothing from workshop/ or tests/", bad_reads)):
    fails += bool(bad)
    print(("FAIL  " if bad else "PASS  ") + what + (f"  [{len(bad)}: {[os.path.relpath(p, real) if under(p, real) else p for p in bad[:6]]}]" if bad else ""))
print(f"      ({len(reads)} files read, {len(writes)} written while building `{task}`, stepping 0.5 s and building a household scene)")
print("== all pass" if not fails else f"== {fails} failed")
sys.exit(1 if fails else 0)

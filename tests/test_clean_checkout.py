"""Rule 3 of the repository layout: the run time reads only the public part of the repository and the assets, and writes only to
the cache, the run folder and the model's workspace.

It builds one S01 task with the stand-in robot, steps it for half a simulated second, and records every file the process opens.

    PYTHONPATH=. .venv/bin/python tests/test_clean_checkout.py [task name]

FAIL: a write outside the allowed places, or a read from workshop/ or tests/ (a public checkout does not have the workshop).
Not covered here: the Blender renderer runs in its own process (its reads are checked when the asset pack is made).
"""
import collections
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
os.environ.setdefault("MUJOCO_GL", "egl")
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
    (writes if mode and any(c in str(mode) for c in "wax+") else reads)[p] += 1


sys.addaudithook(hook)
import mujoco                                                   # noqa: E402
from benchmark.s01 import adapter                               # noqa: E402
from roboaide import paths                                    # noqa: E402

backend, _, _ = adapter.build_opening(task)
for _ in range(250):
    mujoco.mj_step(backend.model, backend.data)

real = os.path.realpath(ROOT)
under = lambda p, d: p == d or p.startswith(d.rstrip(os.sep) + os.sep)
ALLOWED_WRITES = [os.path.realpath(paths.CACHE), os.path.realpath(os.path.join(ROOT, "runs")), "/tmp", "/dev", os.path.expanduser("~/.cache")]
bad_writes = sorted(p for p in writes if not any(under(p, d) for d in ALLOWED_WRITES))
bad_reads = sorted(p for p in reads if under(p, os.path.join(real, "workshop")) or (under(p, os.path.join(real, "tests")) and not p.endswith("test_clean_checkout.py")))
fails = 0
for what, bad in (("the run time writes only to the cache, the run folder and temporary places", bad_writes),
                  ("the run time reads nothing from workshop/ or tests/", bad_reads)):
    fails += bool(bad)
    print(("FAIL  " if bad else "PASS  ") + what + (f"  [{len(bad)}: {[os.path.relpath(p, real) if under(p, real) else p for p in bad[:6]]}]" if bad else ""))
print(f"      ({len(reads)} files read, {len(writes)} written while building `{task}` and stepping 0.5 s)")
print("== all pass" if not fails else f"== {fails} failed")
sys.exit(1 if fails else 0)

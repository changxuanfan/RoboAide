"""The render process's first-frame flag (roboaide/render/gpu_handoff.py, machine option first_frame_flag): created once, atomically,
only when the render request names it, never raising; and blender_worker.py calls it after each finished frame. No Blender needed.
Run: .venv/bin/python tests/unit/render/test_gpu_handoff.py"""
import importlib
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "tests")); sys.path.insert(0, os.path.join(ROOT, "roboaide", "render"))
from tests.helpers import Check


def fresh():
    import gpu_handoff
    return importlib.reload(gpu_handoff)


def main():
    c = Check("first-frame flag")
    tmp = tempfile.mkdtemp(prefix="gpu_flag_")
    path = os.path.join(tmp, "run", "first_frame.flag")
    g = fresh()
    c.ok("without a flag path nothing is written", g.first_frame_done(None) is None and not os.path.exists(path))
    g = fresh()
    r = g.first_frame_done(path)
    c.ok("the first finished frame creates the flag (parent folders included)", r is True and os.path.isfile(path), r)
    c.ok("no temporary file is left beside it", sorted(os.listdir(os.path.dirname(path))) == ["first_frame.flag"], os.listdir(os.path.dirname(path)))
    t0 = os.path.getmtime(path)
    os.utime(path, (t0 - 100, t0 - 100))
    g.first_frame_done(path)
    c.ok("later frames do not touch it again", os.path.getmtime(path) == t0 - 100)
    g = fresh()
    c.ok("an existing flag is kept as it is", g.touch_once(path) is True and os.path.getmtime(path) == t0 - 100)
    ro = os.path.join(tmp, "ro"); os.makedirs(ro); os.chmod(ro, 0o500)
    g = fresh()
    try:
        r = g.first_frame_done(os.path.join(ro, "x", "first_frame.flag"))
        c.ok("an unwritable place is ignored (returns False, no exception)", r is False, r)
    except Exception as e:
        c.ok("an unwritable place is ignored (returns False, no exception)", False, repr(e))
    finally:
        os.chmod(ro, 0o700)
    src = open(os.path.join(ROOT, "roboaide", "render", "blender_worker.py")).read()
    i, j = src.find("gpu_handoff.first_frame_done("), src.find('print("@@DONE", views[-1]["out"]')
    c.ok("blender_worker.py calls it after each finished frame, before reporting the frame done", 0 < i < j and j - i < 300, (i, j))
    c.done()


if __name__ == "__main__":
    main()

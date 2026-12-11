"""First-frame flag: a file the render process creates after its first finished frame.

The first frame of a whole-home render builds about 17,000 OptiX acceleration structures one after another; another process on the
same GPU makes that 5-15x slower. A scheduler that gives a render its card alone until then names a file in the render request
(machine option first_frame_flag); the render process calls first_frame_done() after each finished frame, and the first call
creates the file once (written beside it, then renamed) and never raises. No bpy here (imported beside blender_worker.py; tested
alone)."""
import os

_done = []


def touch_once(path):
    """Create path (content: pid and time) if it does not exist yet. Returns True when the file exists afterwards."""
    try:
        if os.path.exists(path):
            return True
        import time
        d = os.path.dirname(os.path.abspath(path))
        os.makedirs(d, exist_ok=True)
        tmp = f"{path}.tmp{os.getpid()}"
        with open(tmp, "w") as f:
            f.write(f"{os.getpid()} {time.time():.3f}\n")
        os.replace(tmp, path)
        return True
    except Exception:
        return False


def first_frame_done(path):
    """Call after every finished frame: the first call creates `path` (when one is given), later calls do nothing."""
    if _done:
        return None
    _done.append(True)
    return touch_once(path) if path else None

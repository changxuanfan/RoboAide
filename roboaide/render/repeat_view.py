"""One immediately repeated still image, private to a single render process."""
import hashlib
import json
import os
from pathlib import Path

_LIMIT = 4 << 20


def signature(request, settings):
    """Only an unchanged single JPEG with deterministic settings can reuse pixels."""
    views = request.get('views')
    if (not views or len(views) != 1 or not request.get('frame')
            or settings.get('file_format') != 'JPEG' or settings.get('grain') or settings.get('motion_blur')
            or request.get('op') or request.get('prev')):
        return None
    # The scene exporter includes deformable vertices and normals, materials'
    # visibility, rigid poses, support geometry and device joint state.
    # Simulation time alone cannot identify a frame.
    with open(request['frame'], 'rb') as stream:
        pose = hashlib.file_digest(stream, 'sha256').digest()
    view = {k: v for k, v in views[0].items() if k != 'out'}
    state = {k: v for k, v in request.items() if k not in ('views', 'frame')}
    return pose, json.dumps([view, state], separators=(',', ':'))


def remember(key, path, report):
    if key is None or report.get('unresolved') or report.get('headfx_fallback'):
        return None
    if os.path.getsize(path) > _LIMIT:
        return None
    return key, Path(path).read_bytes()


def repeat(last, key, path):
    if last is None or key is None or last[0] != key:
        return False
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(last[1])
    return True

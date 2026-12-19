"""Reuse recent stills of the current scene in a single render process."""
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
    # A look can request a head camera and two wrists. Auto exposure
    # submits them separately, sometimes with a second pass at a new EV.
    state = {k: v for k, v in request.items() if k not in ('views', 'frame', 'settings', 'res', 'samples')}
    lens = [view, request.get('res'), request.get('samples'), {k: v for k, v in settings.items() if k != 'exposure'}]
    return (pose, json.dumps(state, separators=(',', ':'))), (json.dumps(lens, separators=(',', ':')), settings.get('exposure'))


def remember(key, path, report, previous=None):
    if key is None or report.get('unresolved') or report.get('headfx_fallback'):
        return None
    if os.path.getsize(path) > _LIMIT:
        return None
    scene, view = key
    jpeg = Path(path).read_bytes()
    images = previous[1] if previous and previous[0] == scene else {}
    images[view] = jpeg
    while len(images) > 8 or sum(map(len, images.values())) > _LIMIT:
        del images[next(iter(images))]
    return scene, images


def repeat(last, key, path):
    if last is None or key is None or last[0] != key[0]:
        return False
    jpeg = last[1].get(key[1])
    if jpeg is None:
        return False
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(jpeg)
    return True

def linear_key(key, settings):
    """Only display exposure can differ when reusing the last linear Cycles result."""
    if key is None or settings.get("engine") != "CYCLES" or settings.get("vignette"):
        return None
    scene, (view, _) = key
    return scene, view

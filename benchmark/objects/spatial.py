"""Last-query reuse for kitchen geometry. Never cache the appliance state or the clock."""

import numpy as np

from robocare.behaviors.core import geometry_key


def contents(device, frame, items):
    """Ordered names inside a cavity. Only the item origins enter the test."""
    pos, rot = frame
    names = device._bind.get("items") or []
    if not names or not items:
        return []
    half = np.asarray(device.p["half"], float)
    key = (
        geometry_key(pos),
        geometry_key(rot),
        geometry_key(half),
        tuple(names),
        tuple(geometry_key(pose[0]) for pose in items),
    )
    last = getattr(device, "_contents", None)
    if last is None or last[0] != key:
        axes = np.asarray(rot).T
        origin = np.asarray(pos)
        inside = tuple(
            n for n, pose in zip(names, items) if np.all(np.abs(axes @ (np.asarray(pose[0]) - origin)) <= half)
        )
        device._contents = last = key, inside
    # State and programme batches can be edited independently of this derived result.
    return list(last[1])

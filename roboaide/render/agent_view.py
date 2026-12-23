"""Camera orientation in MuJoCo world coordinates."""

import numpy as np


def look_at_matrix(pos, look_at, up=None):
    """Camera orientation matrix (columns are the camera's x, y, z axes; the camera looks along -z with y up, the same convention
    as in MuJoCo)."""
    pos, at = np.asarray(pos, float), np.asarray(look_at, float)
    z = pos - at
    n = np.linalg.norm(z)
    if n < 1e-9:
        raise ValueError("camera position and look-at point coincide")
    z /= n
    if up is None:
        up = (0.0, 0.0, 1.0) if abs(z[2]) < 0.999 else (1.0, 0.0, 0.0)
    x = np.cross(np.asarray(up, float), z)
    if np.linalg.norm(x) < 1e-9:                      # the given up direction is parallel to the line of sight
        x = np.cross((1.0, 0.0, 0.0) if abs(z[0]) < 0.9 else (0.0, 1.0, 0.0), z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.stack([x, y, z], 1)

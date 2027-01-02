"""Input checks shared by the tool preflight and robot drivers."""

import math

import numpy as np


def number(name, value):
    """Require one finite real number. Boolean flags have separate inputs."""
    if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool):
        try:
            x = float(value)
            if math.isfinite(x):
                return x
        except OverflowError:
            pass
    raise ValueError(f"{name} must be a finite number")


def vector(name, values, size=None):
    """Check shape before conversion, so nested arrays and mixed booleans are rejected."""
    if not isinstance(values, (list, tuple, np.ndarray)) or (isinstance(values, np.ndarray) and values.ndim != 1):
        raise ValueError(f"{name} must be a flat list of numbers")
    if size is not None and len(values) != size:
        raise ValueError(f"{name} needs {size} numbers, got {len(values)}")
    return np.array([number(f"{name}[{i}]", v) for i, v in enumerate(values)], dtype=float)

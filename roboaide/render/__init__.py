"""Rendering backends and their repository-local cache location."""

from roboaide import paths
from pathlib import Path


RUNTIME_DIR = Path(paths.CACHE)
DEFAULT_RENDER_CACHE = RUNTIME_DIR / "render-cache"
RENDER_WORK_DIR = RUNTIME_DIR / "render-work"

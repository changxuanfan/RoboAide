"""One operator-only wall deadline per episode, including pauses and recovery."""

import hashlib
import json
import math
import os
import time
from pathlib import Path

STEP_WALL_US = 1000
DEFAULT_TIMEOUT_S = 4 * 3600
START_FILE = "handoff.json"
START_COPY = "handoff.backup.json"


def timeout_seconds(value):
    if type(value) not in (int, float) or not 0 < value < math.inf:
        raise ValueError("timeout_s must be a finite positive number of seconds")
    try:
        return float(value)
    except OverflowError as exc:
        raise ValueError("timeout_s is out of range") from exc


def _boot_id():
    path = Path("/proc/sys/kernel/random/boot_id")
    return path.read_text().strip() if path.exists() else None


def _episode_digest(folder):
    from .record_io import MANIFEST

    manifest = folder / MANIFEST
    return hashlib.sha256(manifest.read_bytes()).hexdigest() if manifest.is_file() else None


def saved_handoff(folder):
    """Validate both copies before rewinding any part of the command journal."""
    folder = Path(folder)
    copies = [path.read_bytes() for path in (folder / START_FILE, folder / START_COPY) if path.is_file()]
    if not copies:
        return None
    if copies[0] != copies[-1]:
        raise ValueError("Conflicting handoff.json records")
    saved = json.loads(copies[0])
    if saved.get("episode") != _episode_digest(folder):
        raise ValueError("The handoff.json record does not match this episode")
    return saved


class TaskClock:
    """Persist the first handoff outside the agent workspace and the rewindable snapshot.

    Linux monotonic time is shared by processes on the same boot. On another
    host or boot, recovery needs synchronized wall clocks.
    """

    def __init__(self, timeout_s, folder=None):
        self.limit = timeout_seconds(timeout_s)
        self.start = None
        self.stopped = None
        self.path = Path(folder) / START_FILE if folder else None
        saved = saved_handoff(folder) if folder else None
        if saved is not None:
            if saved["timeout_s"] != self.limit:
                raise ValueError("Cannot change timeout_s after handoff")
            if saved["boot"] and saved["boot"] == _boot_id():
                self.start = saved["monotonic"]
            else:
                self.start = time.monotonic() - (time.time() - saved["unix"])
            if not math.isfinite(self.start) or self.start > time.monotonic():
                raise ValueError("Invalid saved handoff time")

    def handoff(self):
        if self.start is not None:
            return
        now = time.monotonic()
        if self.path:
            episode = _episode_digest(self.path.parent)
            saved = dict(monotonic=now, unix=time.time(), boot=_boot_id(), timeout_s=self.limit, episode=episode)
            tmp = self.path.with_suffix(".tmp")
            # Only manifest-backed trials can recover. A partial write leaves a complete first copy.
            for name in (START_FILE, START_COPY) if episode else (START_FILE,):
                with tmp.open("w") as f:
                    json.dump(saved, f)
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(tmp, self.path.with_name(name))
            fd = os.open(self.path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        self.start = now

    def elapsed(self):
        if self.stopped is not None:
            return self.stopped
        return 0.0 if self.start is None else max(0.0, time.monotonic() - self.start)

    def remaining(self):
        if self.start is None:
            return None
        return max(0.0, self.limit - self.elapsed())

    def expired(self):
        return self.start is not None and time.monotonic() - self.start >= self.limit


def step_percentiles(samples):
    """Nearest-rank wall time of live backend.step calls, binned in microseconds."""
    n = sum(samples.values())
    result = {"n": n}
    seen = 0
    for us, count in sorted(samples.items()):
        seen += count
        if seen * 100 >= n * 90:
            result.setdefault("p90_ms", us / 1000)
        if seen * 100 >= n * 99:
            result["p99_ms"] = us / 1000
            break
    return result

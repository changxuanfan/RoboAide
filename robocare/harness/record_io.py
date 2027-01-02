"""Shared journal, motion and inventory formats for writing, recovery and review."""

import gzip
import json
import math
import os
import re
import struct
import tarfile
import zlib
from contextlib import contextmanager
from typing import Any

import numpy as np

from robocare.paths import ROOT

# log.jsonl
# A line is  {"crc":"<8 hex digits>","rec":<the record as compact JSON>}\n  and the CRC-32 is of the bytes of <the record ...> exactly as
# written. It stays plain JSON Lines (any tool can read it) and a damaged or half-written line is recognised without guessing.
_LINE = re.compile(rb'^\{"crc":"([0-9a-f]{8})","rec":(.*)\}$', re.S)


def _parse_line(line: bytes) -> dict[str, Any] | None:
    """The record of one line (without its newline), or None when the line is torn or damaged."""
    m = _LINE.match(line)
    if not m or f"{zlib.crc32(m.group(2)) & 0xFFFFFFFF:08x}".encode() != m.group(1):
        return None
    try:
        record = json.loads(m.group(2))
        return record if isinstance(record, dict) else None
    except ValueError:
        return None


def recent_records(path, limit=65536):
    """Read a bounded journal tail, newest first, without repairing it during a live run."""
    with open(path, "rb") as stream:
        stream.seek(max(0, os.fstat(stream.fileno()).st_size - limit))
        lines = stream.read().split(b"\n")
    # The final field is either empty or an in-progress write.
    for line in reversed(lines[:-1]):
        record = _parse_line(line)
        if record is not None:
            yield record


def _valid_prefix(path, call_offsets=None):
    """(number of valid records, byte length of the valid prefix) of a log file."""
    n = good = 0
    with open(path, "rb") as f:
        for line in f:
            row = _parse_line(line[:-1]) if line.endswith(b"\n") else None
            if row is None:
                break
            if call_offsets is not None and row.get("k") == "call" and row.get("key") is not None:
                call_offsets.setdefault(row["key"], good)
            n += 1
            good += len(line)
    return n, good


class Log:
    """Append-only event log. Opening it cuts off a torn tail left by a killed process (`repaired` says how many bytes went)."""

    def __init__(self, path, *, call_offsets=None):
        _guard_reopen(path)
        self.path = path
        self.count, self.repaired = 0, 0
        if os.path.exists(path):
            self.count, good = _valid_prefix(path, call_offsets)
            size = os.path.getsize(path)
            if good < size:
                self.repaired = size - good
                with open(path, "r+b") as f:
                    # Only an unterminated final line can be a torn append. A runner
                    # crash note may reopen this file before rewind validates it.
                    f.seek(good)
                    if f.readline().endswith(b"\n"):
                        raise RunModeError("Corrupt journal entry, preserving the full file")
                    f.truncate(good)
                    f.flush()
                    os.fsync(f.fileno())
        self._f = open(path, "ab")
        self.size = os.path.getsize(path)

    def append(self, record):
        """Add one record (a JSON-serialisable dict). It is on disk for certain only after commit()."""
        if not isinstance(record, dict):
            raise TypeError("A journal record must be a JSON object")
        body = json.dumps(record, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
        if b"\n" in body:
            raise ValueError("a record cannot contain a raw newline")
        self.size += self._f.write(
            b'{"crc":"' + f"{zlib.crc32(body) & 0xFFFFFFFF:08x}".encode() + b'","rec":' + body + b"}\n"
        )
        self.count += 1

    def commit(self):
        self._f.flush()
        os.fsync(self._f.fileno())

    def close(self):
        if not self._f.closed:
            self.commit()
            self._f.close()


@contextmanager
def _open_member(source, name):
    """Keep the underlying tar open for exactly the lifetime of its member stream."""
    if os.path.isdir(source):
        with open(os.path.join(source, name), "rb") as f:
            yield f
        return
    with tarfile.open(source, "r") as tar:
        names = tar.getnames()
        if name in names:
            with tar.extractfile(name) as f:
                yield f
        elif name + ".gz" in names:
            with tar.extractfile(name + ".gz") as src, gzip.GzipFile(fileobj=src) as f:
                yield f
        else:
            raise FileNotFoundError(f"{name} is not in {source}")


def read_log(source, name="log.jsonl"):
    """The records of a log, in order, from an episode folder or a sealed tar. Stops before a torn or damaged line."""
    with _open_member(source, name) as f:
        for line in f:
            rec = _parse_line(line[:-1]) if line.endswith(b"\n") else None
            if rec is None:
                return
            yield rec


# motion.bin
# File = header frame, then data frames. Every frame:  b"GRMF" | kind u8 | payload length u32 | payload | crc32 u32 (of kind+length+payload).
#   kind 0  header   JSON: {"n": vector length, "tier": ..., "fps": ..., "eps": ..., "dtype": ..., "layout": free text or a fingerprint}
#   kind 1  key      time f64 | the whole vector
#   kind 2  delta    time f64 | count u32 | indices u32[count] | values[count]        (count may be 0: "nothing moved")
# A value is written when it differs from the LAST WRITTEN value of that entry by more than eps, so the error of what a reader
# reconstructs never exceeds eps and does not accumulate. A key frame is written at the start and then every KEY_EVERY_S.
MOTION_MAGIC = b"GRMF"
# Fifty physics steps per sample. Always keep the exact terminal pose.
MOTION_FPS = 20.0
MOTION_STEPS = int(1000 / MOTION_FPS)
CLOCK_TOLERANCE_S = 0.00025  # one quarter tick for older, accumulated timestamps
MOTION_EPS = 1e-4
MOTION_DTYPE = "<f4"
KEY_EVERY_S = 600.0
_HEAD = struct.Struct("<4sBI")


def matches_tick(timestamp, opening, step):
    """Older streams record a clock accumulated in binary64 at 1 ms per step.

    One unit in the last place per addition bounds the accumulated roundoff.
    Never allow even a quarter of a step, so a missing tick stays detectable.
    """
    expected = opening + step / 1000
    tolerance = min(CLOCK_TOLERANCE_S, max(1e-6, step * math.ulp(expected)))
    return abs(timestamp - expected) < tolerance


def _frame(kind, payload):
    head = _HEAD.pack(MOTION_MAGIC, kind, len(payload))
    return head + payload + struct.pack("<I", zlib.crc32(head[4:] + payload) & 0xFFFFFFFF)


def _frames(f, *, resume_n=None):
    """Yield the valid prefix. A writer may truncate only an incomplete final append."""
    pos = 0
    while True:
        head = f.read(_HEAD.size)
        if len(head) < _HEAD.size:
            if resume_n is not None and head:
                if not head.startswith(MOTION_MAGIC[: len(head)]) or (len(head) > 4 and head[4] not in (1, 2)):
                    raise RunModeError("Unexpected bytes after motion frame")
            return
        magic, kind, n = _HEAD.unpack(head)
        if resume_n is not None:
            allowed = (1, 2) if pos else (0,)
            if magic != MOTION_MAGIC or kind not in allowed:
                raise RunModeError("Invalid motion frame header")
            if (kind == 1 and n != 8 + 4 * resume_n) or (
                kind == 2 and not (12 <= n <= 12 + 8 * resume_n and (n - 12) % 8 == 0)
            ):
                raise RunModeError("Invalid motion frame length")
        if magic != MOTION_MAGIC:
            return
        payload = f.read(n)
        tail = f.read(4)
        if len(payload) != n or len(tail) != 4:
            if resume_n is not None and kind == 2 and len(payload) >= 12:
                if n != 12 + 8 * struct.unpack_from("<I", payload, 8)[0]:
                    raise RunModeError("Corrupt delta length")
            return
        if struct.unpack("<I", tail)[0] != zlib.crc32(payload, zlib.crc32(head[4:])):
            if resume_n is not None:
                raise RunModeError("Motion checksum mismatch, preserving the full file")
            return
        pos += _HEAD.size + n + 4
        yield kind, payload, pos


def _motion_sample(kind, payload, n, dtype):
    """Validate a key or delta before replay, resume or offline review."""
    if kind not in (1, 2) or len(payload) < 8:
        raise RunModeError("Invalid motion frame")
    t = struct.unpack_from("<d", payload)[0]
    if not math.isfinite(t):
        raise RunModeError("Nonfinite motion timestamp")
    ids = None
    if kind == 1:
        if len(payload) != 8 + dtype.itemsize * n:
            raise RunModeError("Unexpected key size")
        values = np.frombuffer(payload, dtype, n, 8)
    else:
        if len(payload) < 12:
            raise RunModeError("Missing delta count")
        c = struct.unpack_from("<I", payload, 8)[0]
        if c > n or len(payload) != 12 + c * (4 + dtype.itemsize):
            raise RunModeError("Unexpected delta size")
        ids = np.frombuffer(payload, "<u4", c, 12)
        if c and (ids[-1] >= n or not np.all(ids[1:] > ids[:-1])):
            raise RunModeError("Invalid pose indices")
        values = np.frombuffer(payload, dtype, c, 12 + c * 4)
    if not np.isfinite(values).all():
        raise RunModeError("Nonfinite recorded pose")
    return t, ids, values


class MotionWriter:
    """Append-only motion record of one state vector (the caller decides what is in it: joint positions, mocap poses ...).
    Record at 20 Hz in simulated time, plus the opening and final poses."""

    def __init__(self, path, n, *, layout=""):
        _guard_reopen(path)
        self.path, self.n = path, int(n)
        self.dt, self.eps, self.dtype = 1.0 / MOTION_FPS, MOTION_EPS, np.dtype(MOTION_DTYPE)
        self.repaired = 0
        self._last = None  # the value last written for each entry
        self._synced_size = None
        self._t_frame = self._t_key = None
        if os.path.exists(path) and os.path.getsize(path):
            self._resume(path, layout)
            self._f = open(path, "ab")
        else:
            self._f = open(path, "ab")
            self._f.write(_frame(0, json.dumps(self._header(layout)).encode()))
        self._f.flush()
        self.size = os.path.getsize(path)

    def _header(self, layout):
        return dict(n=self.n, tier="compact", fps=MOTION_FPS, eps=MOTION_EPS, dtype=MOTION_DTYPE, layout=layout)

    def _resume(self, path, layout):
        """Continue an existing file: check it is the same kind of record, cut a torn tail, and pick up the last written values."""
        good = 0
        with open(path, "rb") as f:
            for kind, payload, end in _frames(f, resume_n=self.n):
                good = end
                if kind == 0:
                    h = json.loads(payload)
                    if h != self._header(layout):
                        raise ValueError(f"Cannot append to a different motion format: {h}")
                else:
                    self._apply(kind, payload)
        if self._last is None and good == 0:
            raise ValueError(f"{path} is not a motion file")
        size = os.path.getsize(path)
        if good < size:
            self.repaired = size - good
            with open(path, "r+b") as f:
                f.truncate(good)
                f.flush()
                os.fsync(f.fileno())

    def _apply(self, kind, payload):
        t, ids, values = _motion_sample(kind, payload, self.n, self.dtype)
        if self._t_frame is not None and t <= self._t_frame:
            raise RunModeError("Non-increasing motion timestamp")
        if ids is None:
            self._last = values.astype(np.float64)
            self._t_key = t
        elif self._last is None:
            raise RunModeError("Missing opening pose")
        else:
            self._last[ids] = values
        self._t_frame = t

    def due(self, time):
        """True when a frame offered at simulated `time` would be written (callers use it to skip building the vector)."""
        return self._t_frame is None or time >= self._t_frame + self.dt - 1e-9

    def add(self, time, vector, force=False):
        """Offer the state at simulated `time`. Returns True when a frame was written. `force` writes it whatever the frame rate."""
        if not math.isfinite(time) or (self._t_frame is not None and time < self._t_frame):
            raise RunModeError("Invalid motion timestamp")
        if not self.due(time) and (not force or time == self._t_frame):
            return False
        v = np.asarray(vector, np.float64)
        if v.shape != (self.n,):
            raise ValueError(f"vector has shape {v.shape}, expected ({self.n},)")
        stored = v.astype(self.dtype)
        # NaN would compare false against the delta threshold, silently
        # reusing the last valid value instead of reporting a bad sample.
        if not np.isfinite(stored).all():
            raise RunModeError("Nonfinite motion sample")
        if self._last is None or time >= self._t_key + KEY_EVERY_S:
            self.size += self._f.write(_frame(1, struct.pack("<d", time) + stored.tobytes()))
            self._last, self._t_key = stored.astype(np.float64), time
        else:
            idx = np.flatnonzero(np.abs(v - self._last) > self.eps)
            self.size += self._f.write(
                _frame(2, struct.pack("<dI", time, len(idx)) + idx.astype("<u4").tobytes() + stored[idx].tobytes())
            )
            self._last[idx] = stored[idx]
        self._t_frame = time
        return True

    def commit(self):
        # Query-only calls still commit their journal, but add no motion bytes.
        if self._synced_size != self.size:
            self._f.flush()
            os.fsync(self._f.fileno())
            self._synced_size = self.size

    def close(self):
        if not self._f.closed:
            self.commit()
            self._f.close()


def read_motion(source, name="motion.bin"):
    """(header, frames) of a motion record from an episode folder or a sealed tar; frames yields (time, the whole vector as float64)
    for every recorded frame, each within the tier's eps of what was offered. Stops before a torn or damaged frame."""

    def frames():
        with _open_member(source, name) as f:
            it = _frames(f)
            first = next(it, None)
            if first is None or first[0] != 0:
                raise ValueError(f"{name} in {source} is not a motion file")
            header = json.loads(first[1])
            dtype, n = np.dtype(header["dtype"]), header["n"]
            if type(n) is not int or n < 0 or dtype.kind != "f" or dtype.itemsize not in (4, 8):
                raise ValueError("Invalid motion vector layout")
            yield header
            cur = last = None
            for kind, payload, _ in it:
                try:
                    t, ids, values = _motion_sample(kind, payload, n, dtype)
                except RunModeError:
                    return
                if last is not None and t <= last:
                    return
                last = t
                if ids is None:
                    cur = values.astype(np.float64)
                elif cur is not None:
                    cur[ids] = values
                else:
                    return
                yield t, cur.copy()

    stream = frames()
    return next(stream), stream


# Only trusted, local live directories may supply Python recovery state. Never read it from an archive.
LOG, MOTION, RESULT, MANIFEST, PROCESS_LOG = "log.jsonl", "motion.bin", "result.json", "manifest.json", "process.log"
KINDS = ("call", "event", "image", "visual", "note")
RECORDING = "recording.json"


class RunModeError(ValueError):
    """A recording, or a folder that cannot safely be treated as an online run."""


def debug_mode(manifest):
    debug = manifest.get("debug", False)
    if type(debug) is not bool or (
        debug
        and (
            manifest.get("formal")
            or manifest.get("capture_only")
            or (minimal(manifest) and manifest.get("review") != "video")
        )
    ):
        raise RunModeError("Debug requires a nonformal online debug archive")
    return debug


def online_manifest(folder):
    """Check the directory itself before any online launch, repair, rewind or finalization.

    The receipt is written last. An interrupted capture already has capture_only in its
    manifest, and an absent or unreadable manifest is never permission to delete logs.
    """
    path = os.path.join(folder, MANIFEST)
    if os.path.lexists(os.path.join(folder, RECORDING)):
        raise RunModeError("Standalone captures cannot be resumed as Agent runs")
    if not os.path.isfile(path) or os.path.islink(path):
        raise RunModeError("Cannot identify an online run without a regular manifest.json")

    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("ambiguous manifest")
        return result

    try:
        with open(path, encoding="utf-8") as f:
            manifest = json.load(f, object_pairs_hook=unique)
    except (OSError, ValueError) as exc:
        raise RunModeError("Cannot identify an online run: unreadable manifest.json") from exc
    if not isinstance(manifest, dict):
        raise RunModeError("Cannot identify an online run: invalid manifest.json")
    if manifest.get("capture_only", False) is not False:
        raise RunModeError("Offline recording: capture_only episodes cannot be resumed or finalized online")
    if not isinstance(manifest.get("scene"), dict) or not manifest["scene"].get("id"):
        raise RunModeError("Cannot identify an online run: missing manifest scene")
    debug_mode(manifest)
    return manifest


def _guard_reopen(path):
    # The first write belongs to the recorder. Opening for append can repair (truncate) a torn tail.
    if os.path.basename(path) in (LOG, MOTION) and os.path.lexists(path):
        online_manifest(os.path.dirname(path))


def minimal(manifest):
    return manifest.get("retention") in ("minimal", "minimal-batch")


def outcome(result):
    """Only a recording receipt is a current episode result."""
    receipt = result.get("recording") if isinstance(result, dict) else None
    if not isinstance(receipt, dict) or receipt.get("review") != "video":
        raise RunModeError("Expected a video recording receipt")
    return receipt


def read_json_member(source, name):
    """A JSON file of an episode (folder or sealed tar)."""
    with _open_member(source, name) as f:
        return json.loads(f.read().decode("utf-8"))


def read_result(source):
    return read_json_member(source, RESULT)


_SHAPES = "liquid:shapes"


def _liquid_changes(previous, row):
    """An open tap need only change two fields of one basin in a whole home."""
    new = row["change"].get(_SHAPES)
    if not new:
        return
    old = previous.get(_SHAPES)
    if not old or len(old) != len(new):
        return
    changes = []
    for index, (a, b) in enumerate(zip(old, new)):
        if a == b:
            continue
        if a.keys() != b.keys() or a.get("shape") != b.get("shape") or a.get("name") != b.get("name"):
            return
        changes.append([index, {k: v for k, v in b.items() if v != a[k]}])
    if len(changes) * 2 <= len(new):
        del row["change"][_SHAPES]
        row["liquid"] = changes


def visual_update(previous, row):
    """Decode one visual sample. A missing field changes only on explicit removal."""
    if "state" in row:
        return row["state"]
    if previous is None:
        raise RunModeError("Missing initial visual state")
    state = previous.copy()
    for key in row.get("remove", ()):
        del state[key]
    state.update(row["change"])
    if "liquid" in row:
        if _SHAPES not in state or _SHAPES in row["change"]:
            raise RunModeError("Missing or conflicting liquid base")
        shapes = state[_SHAPES] = list(state[_SHAPES])
        last = -1
        for index, fields in row["liquid"]:
            if (
                type(index) is not int
                or not last < index < len(shapes)
                or not isinstance(fields, dict)
                or not fields.keys() <= shapes[index].keys()
                or "name" in fields
                or "shape" in fields
            ):
                raise RunModeError("Invalid liquid change")
            shapes[index] = {**shapes[index], **fields}
            last = index
    return state


def records(source, kind=None):
    """The records of an episode's log (folder or sealed tar), optionally of one kind, without their "k"."""
    visual = None
    for rec in read_log(source):
        if rec.get("k") == "visual" and kind in (None, "visual"):
            visual = visual_update(visual, rec)
            rec = dict(k="visual", t=rec["t"], state=visual)
        if kind is None:
            yield rec
        elif rec.get("k") == kind:
            yield {k: v for k, v in rec.items() if k != "k"}


def without_machine_names(text, names=()):
    """`text` for a record that may be published: the repository's folder becomes <repository>, the home folder ~, and each of
    `names` (what a model tool reports about the account it is logged in with) <account>."""
    for n in sorted({n for n in names if n and len(n) >= 4}, key=len, reverse=True):
        text = text.replace(n, "<account>")
    home = os.path.expanduser("~")
    for path, word in sorted(
        ((ROOT, "<repository>"), (os.path.realpath(ROOT), "<repository>"), (home, "~"), (os.path.realpath(home), "~")),
        key=lambda x: -len(x[0]),
    ):
        if len(path) > 1:
            text = text.replace(path, word)
    return re.sub(r"/var/tmp/ws-[a-z0-9_]+(?=/|$|[\s'\"])", "<workspace>", text)


GZIP_MEMBERS = ("log.jsonl", "motion.bin")  # compressed inside the tar; everything else as is
SECRET_TEXT = re.compile(
    rb"((?<![A-Za-z0-9])(?:sk-ant-[A-Za-z0-9_-]{20,}|sk-[A-Za-z0-9_-]{32,})|gh[pousr]_[A-Za-z0-9]{30,}|AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY-----"
    rb"|\"(?:access|refresh)_?[tT]oken\"\s*:\s*\"[A-Za-z0-9._-]{20,}\")"
)


class SealError(RuntimeError):
    pass


def _inventory_matches(archive, names):
    """Require one regular member per expected file, including the receipt."""
    expected = {name + ".gz" if name in GZIP_MEMBERS else name for name in names}
    members = archive.getmembers()
    return len(members) == len(expected) and all(m.isfile() for m in members) and {m.name for m in members} == expected


def usage_counts(row):
    """Project an optional client usage report without retaining any session data."""
    provider = row.get("tool")
    usage = row.get("usage")
    if provider not in ("codex", "claude_code", "chat", "anthropic") or not isinstance(usage, dict):
        return {}
    clean = {}
    for field in ("requests", "input", "output", "cached_input", "cache_write"):
        value = usage.get(field)
        if type(value) is int and 0 <= value < 2**63:
            clean[field] = value
    if not clean:
        return {}
    result = dict(tool=provider, usage=clean)
    if isinstance(row.get("complete"), bool):
        result["complete"] = row["complete"]
    return result


def usage_summary(note):
    """Normalize provider-specific cache accounting. Missing reports remain unknown."""
    if not note:
        return None
    counts = note["usage"]
    total = counts.get("input")
    cached = counts.get("cached_input")
    if total is not None and note["tool"] in ("anthropic", "claude_code"):
        total += (cached or 0) + counts.get("cache_write", 0)
    fraction = cached / total if total and cached is not None and cached <= total else None
    summary = dict(provider=note["tool"], **counts, total_input=total, cache_hit_rate=fraction)
    if "complete" in note:
        summary["status"] = "complete" if note["complete"] else "partial"
    return summary

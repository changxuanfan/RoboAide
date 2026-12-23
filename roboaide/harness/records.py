"""While running, keep the immutable manifest, append-only action journal,
20 Hz motion and the latest recovery snapshot. Working files and full responses
are temporary. At completion both modes keep a receipt with file fingerprints.
Debug additionally packs the original requested camera inputs into cameras.zip.

`EpisodeRecords` is the one writer of log, motion and checkpoints while an episode runs.

When the episode is over `seal` turns the folder into ONE file, <folder>.tar (an uncompressed tar whose log and motion members are
gzip-compressed inside; checkpoints are left out). `read_log` and `read_motion` read from the folder or straight from the tar.

Every record carries its own length or line end and a CRC-32. A process killed in the middle of a write leaves a torn last record;
opening a file for appending cuts it off, and readers stop before it. Writers call fsync in `commit()`, which the episode loop calls
when a tool call ends: what a finished call wrote survives a power cut.
"""
import gzip
import hashlib
import json
import math
import os
import pickle
import re
import shutil
import struct
import tarfile
import tempfile
import zlib
from contextlib import contextmanager
from typing import Any

import numpy as np

from roboaide.paths import ROOT

# ---------------------------------------------------------------------------------------------------------------- log.jsonl
# A line is  {"crc":"<8 hex digits>","rec":<the record as compact JSON>}\n  and the CRC-32 is of the bytes of <the record ...> exactly as
# written. It stays plain JSON Lines (any tool can read it) and a damaged or half-written line is recognised without guessing.
_LINE = re.compile(rb'^\{"crc":"([0-9a-f]{8})","rec":(.*)\}$', re.S)


def _parse_line(line: bytes) -> dict[str, Any] | None:
    """The record of one line (without its newline), or None when the line is torn or damaged."""
    m = _LINE.match(line)
    if not m or f"{zlib.crc32(m.group(2)) & 0xffffffff:08x}".encode() != m.group(1):
        return None
    try:
        record = json.loads(m.group(2))
        return record if isinstance(record, dict) else None
    except ValueError:
        return None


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
        self.size += self._f.write(b'{"crc":"' + f"{zlib.crc32(body) & 0xffffffff:08x}".encode() + b'","rec":' + body + b"}\n")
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


# ---------------------------------------------------------------------------------------------------------------- motion.bin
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
CLOCK_TOLERANCE_S = .00025  # one quarter tick for older, accumulated timestamps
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
    return head + payload + struct.pack("<I", zlib.crc32(head[4:] + payload) & 0xffffffff)


def _frames(f):
    """(kind, payload, end offset) of each whole, undamaged frame of an open binary stream; stops at the first that is not."""
    pos = 0
    while True:
        head = f.read(_HEAD.size)
        if len(head) < _HEAD.size:
            return
        magic, kind, n = _HEAD.unpack(head)
        if magic != MOTION_MAGIC:
            return
        rest = f.read(n + 4)
        if len(rest) < n + 4 or struct.unpack("<I", rest[n:])[0] != (zlib.crc32(head[4:] + rest[:n]) & 0xffffffff):
            return
        pos += _HEAD.size + n + 4
        yield kind, rest[:n], pos


class MotionWriter:
    """Append-only motion record of one state vector (the caller decides what is in it: joint positions, mocap poses ...).
    Record at 20 Hz in simulated time, plus the opening and final poses."""

    def __init__(self, path, n, *, layout=""):
        _guard_reopen(path)
        self.path, self.n = path, int(n)
        self.dt, self.eps, self.dtype = 1.0 / MOTION_FPS, MOTION_EPS, np.dtype(MOTION_DTYPE)
        self.repaired = 0
        self._last = None                     # the value last written for each entry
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
            for kind, payload, end in _frames(f):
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
        t = struct.unpack_from("<d", payload)[0]
        if kind == 1:
            self._last = np.frombuffer(payload, self.dtype, self.n, 8).astype(np.float64)
            self._t_key = t
        else:
            c = struct.unpack_from("<I", payload, 8)[0]
            idx = np.frombuffer(payload, "<u4", c, 12)
            self._last[idx] = np.frombuffer(payload, self.dtype, c, 12 + 4 * c)
        self._t_frame = t

    def due(self, time):
        """True when a frame offered at simulated `time` would be written (callers use it to skip building the vector)."""
        return self._t_frame is None or time >= self._t_frame + self.dt - 1e-9

    def add(self, time, vector, force=False):
        """Offer the state at simulated `time`. Returns True when a frame was written. `force` writes it whatever the frame rate."""
        if not self.due(time) and (not force or time == self._t_frame):
            return False
        v = np.asarray(vector, np.float64)
        if v.shape != (self.n,):
            raise ValueError(f"vector has shape {v.shape}, expected ({self.n},)")
        stored = v.astype(self.dtype)
        # NaN would compare false against the delta threshold, silently
        # reusing the last valid value instead of reporting a bad sample.
        if not math.isfinite(time) or not np.isfinite(stored).all():
            raise RunModeError("Nonfinite motion sample")
        if self._last is None or time >= self._t_key + KEY_EVERY_S:
            self.size += self._f.write(_frame(1, struct.pack("<d", time) + stored.tobytes()))
            self._last, self._t_key = stored.astype(np.float64), time
        else:
            idx = np.flatnonzero(np.abs(v - self._last) > self.eps)
            self.size += self._f.write(_frame(2, struct.pack("<dI", time, len(idx)) + idx.astype("<u4").tobytes() + stored[idx].tobytes()))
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
            yield header
            cur = None
            for kind, payload, _ in it:
                t = struct.unpack_from("<d", payload)[0]
                if kind == 1:
                    cur = np.frombuffer(payload, dtype, n, 8).astype(np.float64)
                elif cur is not None:
                    c = struct.unpack_from("<I", payload, 8)[0]
                    cur[np.frombuffer(payload, "<u4", c, 12)] = np.frombuffer(payload, dtype, c, 12 + 4 * c)
                else:
                    return
                yield t, cur.copy()

    stream = frames()
    return next(stream), stream


# ---------------------------------------------------------------------------------------------------------------- checkpoints
# Only trusted, local live directories may supply Python recovery state. Never read it from an archive.
_CP = struct.Struct("<4sQI")
CHECKPOINT, CHECKPOINT_PREV = "checkpoint.bin", "checkpoint.prev.bin"  # legacy, excluded from archives
RESUME = "resume.bin"
RECOVERY_FILES = (RESUME, RESUME + ".tmp", CHECKPOINT, CHECKPOINT_PREV, CHECKPOINT + ".tmp")


def write_checkpoint(folder, payload):
    """Publish one uncompressed snapshot only after syncing and checking its temporary file."""
    online_manifest(folder)
    cur = os.path.join(folder, RESUME)
    tmp = cur + ".tmp"
    if os.path.lexists(tmp):
        os.unlink(tmp)
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(_CP.pack(b"RRS1", len(payload), zlib.crc32(payload)))
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        if _read_checkpoint_file(tmp) is None:
            raise OSError("Recovery file failed validation")
        os.replace(tmp, cur)
        _sync_directory(folder)
    finally:
        if os.path.lexists(tmp):
            os.unlink(tmp)


def _read_checkpoint_file(path):
    if not os.path.isfile(path) or os.path.islink(path):
        return None
    try:
        with open(path, "rb") as f:
            info = os.fstat(f.fileno())
            if info.st_uid != os.getuid() or info.st_mode & 0o077 or info.st_nlink != 1:
                return None
            head = f.read(_CP.size)
            if len(head) < _CP.size:
                return None
            magic, n, crc = _CP.unpack(head)
            if magic != b"RRS1" or n != info.st_size - _CP.size:
                return None
            payload = f.read()
    except OSError:
        return None
    return payload if len(payload) == n and zlib.crc32(payload) == crc else None


def read_checkpoint(folder):
    return _read_checkpoint_file(os.path.join(folder, RESUME))


# ---------------------------------------------------------------------------------------------------------------- one episode
LOG, MOTION, RESULT, MANIFEST, PROCESS_LOG = "log.jsonl", "motion.bin", "result.json", "manifest.json", "process.log"
KINDS = ("call", "event", "image", "visual", "note")
RECORDING = "recording.json"


class RunModeError(ValueError):
    """A recording, or a folder that cannot safely be treated as an online run."""


def debug_mode(manifest):
    debug = manifest.get("debug", False)
    if type(debug) is not bool or (debug and (manifest.get("formal") or manifest.get("capture_only") or (minimal(manifest) and manifest.get("review") != "video"))):
        raise RunModeError("Debug requires a nonformal online debug archive")
    return debug


def _manifest_id(manifest):
    return hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()).digest()


def recovery_point(folder, manifest):
    """Ignore torn, stale and foreign snapshots. Only the call journal establishes progress."""
    opening = dict(which="opening", log_bytes=0, motion_bytes=0)
    if not os.path.isfile(os.path.join(folder, RESUME)):
        return opening
    payload = read_checkpoint(folder)
    if payload is None:
        return opening
    try:
        cp = pickle.loads(payload)
        if cp["manifest"] != _manifest_id(manifest):
            return opening
        if not 0 < cp["motion_bytes"] <= os.path.getsize(os.path.join(folder, MOTION)):
            return opening
        with open(os.path.join(folder, LOG), "rb") as f:
            if not 0 <= cp["call_start"] < cp["log_bytes"] <= os.fstat(f.fileno()).st_size:
                return opening
            f.seek(cp["call_start"])
            line = f.readline()
            row = _parse_line(line[:-1]) if line.endswith(b"\n") else None
            if (not row or f.tell() != cp["log_bytes"] or not (
                    row["k"] == "call" or (row["k"] == "note" and row.get("what") == "idle_boundary"))
                    or row["motion_bytes"] != cp["motion_bytes"] or row["state_hash"] != cp["state_hash"]
                    or row["call"] != cp["state"]["cur_call"] or row["steps"] != cp["state"]["episode"]["steps"]):
                return opening
        return dict(cp, which="latest")
    except (OSError, ValueError, TypeError, EOFError, KeyError, ImportError, AttributeError, pickle.UnpicklingError):
        return opening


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


def _plain(v):
    """numpy scalars and arrays as plain Python values (what json can write)."""
    if isinstance(v, dict):
        return {str(k): _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, set)):
        return [_plain(x) for x in v]
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, np.generic):
        return v.item()
    return v


class EpisodeRecords:
    """Everything the simulation side writes while an episode runs. With folder=None the records stay in memory (unit tests:
    `mem[kind]` is the list of records of that kind) and nothing touches the disk. While `mute` is set nothing is recorded.

    Kinds of log record (every record carries "k"):
        call    one tool call of the robot: its key and arguments, the response the model got, simulated and wall time, the state hash
                after it, and how long the motion record was then
        event   something that happened: contacts, stages, rule violations, device events, the end of the episode
        image   an image taken for the model: camera, path in the workspace, size, render time
        visual  what the room shows (screens, lamps, displays) whenever that changes; with motion.bin it rebuilds any frame
        note    the framework's own notes: start (what was randomised, the model fingerprint), probe, resume, process output
    """

    def __init__(self, folder=None):
        if folder and any(os.path.lexists(os.path.join(folder, n)) for n in (MOTION, RECORDING)):
            online_manifest(folder)
        self.dir, self.mute = folder, False
        self.mem = {k: [] for k in KINDS}
        # Rebuild the reply index during the existing CRC scan after rewind.
        # Store offsets only. Long tool replies stay in the unsealed journal.
        self._call_offsets = {}
        self.log = Log(os.path.join(folder, LOG), call_offsets=self._call_offsets) if folder else None
        self.motion = None
        self._visual = None

    # ---- log
    def put(self, kind, row):
        if self.mute:
            return
        row = _plain(row)
        if self.log is not None:
            self.log.append(dict(k=kind, **row))
        else:
            self.mem[kind].append(row)

    def call(self, row):
        if self.mute:
            return
        self._call_start = self.log.size if self.log is not None else len(self.mem["call"])
        self.put("call", dict(row, motion_bytes=self.motion.size if self.motion else 0))
        if row.get("key") is not None:
            self._call_offsets.setdefault(row["key"], self._call_start)

    def previous_reply(self, key):
        """Look up an earlier committed RPC without re-running its side effects."""
        offset = self._call_offsets.get(key)
        if offset is None:
            return None
        if self.log is None:
            row = self.mem["call"][offset]
        else:
            with open(self.log.path, "rb") as stream:
                stream.seek(offset)
                line = stream.readline()
            row = _parse_line(line[:-1]) if line.endswith(b"\n") else None
        if not row or row.get("key") != key or not isinstance(row.get("response"), dict):
            raise RunModeError("Cannot retrieve a committed tool reply from the journal")
        return row["response"]

    def event(self, row):
        self.put("event", row)

    def image(self, row):
        self.put("image", row)

    def note(self, what, **kw):
        self.put("note", dict(what=what, **kw))

    # ---- motion
    def frame(self, t, vector_fn, visual_fn=None, layout="", force=False):
        """Offer the state at simulated time t; cheap when no frame is due. vector_fn() returns the state vector and visual_fn() what
        the room shows (a dict); both are called only when a frame is written. The visual state goes to the log when it changed."""
        if self.mute or self.dir is None:
            return
        if not (force or self.motion is None or self.motion.due(t)):
            return
        if visual_fn is not None:
            visual = _plain(visual_fn() or {})
            if visual != self._visual:
                row = dict(t=round(float(t), 4))
                if self._visual is None:
                    row["state"] = visual
                else:
                    row["change"] = {k: v for k, v in visual.items() if k not in self._visual or self._visual[k] != v}
                    _liquid_changes(self._visual, row)
                    removed = sorted(self._visual.keys() - visual.keys())
                    if removed:
                        row["remove"] = removed
                self.put("visual", row)
                self._visual = visual
        if self.motion is None:
            v = np.asarray(vector_fn(), np.float64)
            self.motion = MotionWriter(os.path.join(self.dir, MOTION), len(v), layout=layout)
            self.motion.add(t, v, force=force)                  # a new file takes its first frame anyway; a continued one keeps its rhythm
        else:
            self.motion.add(t, vector_fn(), force=force)

    # ---- checkpoints
    def commit(self):
        """What has been recorded so far is on disk when this returns."""
        if self.mute:
            return
        if self.motion is not None:
            self.motion.commit()
        if self.log is not None:
            self.log.commit()

    def idle(self, call, steps, state_hash, *, model_s=None):
        """An idle checkpoint commits a journal prefix without inventing an agent call."""
        self._call_start = self.log.size
        self.note("idle_boundary", call=call, steps=steps, state_hash=state_hash, motion_bytes=self.motion.size,
                  **({"model_s": model_s} if model_s is not None else {}))
        self.commit()

    def checkpoint(self, state, state_hash):
        """The completed call and motion prefix have already been committed."""
        if self.dir is None or self.mute:
            return
        cp = dict(manifest=_manifest_id(online_manifest(self.dir)), log_bytes=self.log.size,
                  call_start=self._call_start, motion_bytes=self.motion.size, visual=self._visual,
                  state=state, state_hash=state_hash)
        write_checkpoint(self.dir, pickle.dumps(cp, protocol=5))

    @staticmethod
    def rewind(folder):
        """Keep the committed call prefix. Discard only the interrupted call and its frames."""
        manifest = online_manifest(folder)
        if os.path.exists(os.path.join(folder, RESULT)):
            raise RunModeError("Cannot rewind a finished episode")
        if manifest.get("records", {}).get("motion", "compact") != "compact":
            raise RunModeError("Resume legacy motion formats with the original checkout")
        cp = recovery_point(folder, manifest)
        tail = finished_tail(folder, cp)
        if cp["which"] == "latest" and _valid_prefix(os.path.join(folder, LOG))[1] < tail["log_bytes"]:
            raise RunModeError("Corrupt committed log before recovery snapshot")
        if tail["log_bytes"]:
            calls = 0
            with open(os.path.join(folder, LOG), "rb") as stream:
                while stream.tell() < tail["log_bytes"]:
                    row = _parse_line(stream.readline()[:-1])
                    if row is None:
                        raise RunModeError("Corrupt committed log during recovery")
                    if row.get("k") == "call":
                        calls += 1
                        if row.get("call") != calls:
                            raise RunModeError("Out-of-order call during recovery")
        if tail["motion_bytes"]:
            # Validate the entire committed prefix before changing either file.
            with open(os.path.join(folder, MOTION), "rb") as f:
                if not any(end == tail["motion_bytes"] for _, _, end in _frames(f)):
                    raise RunModeError("Incomplete committed motion during recovery")
        cp.update(log_bytes=tail["log_bytes"], motion_bytes=tail["motion_bytes"], finished_after=len(tail["rows"]))
        kept = _kept_tail(os.path.join(folder, LOG), cp["log_bytes"])
        for name, size in ((LOG, cp["log_bytes"]), (MOTION, cp["motion_bytes"])):
            path = os.path.join(folder, name)
            if os.path.exists(path):
                if not size:
                    os.unlink(path)
                elif os.path.getsize(path) > size:
                    os.truncate(path, size)
        if kept:
            log = Log(os.path.join(folder, LOG))
            try:
                for rec in kept:
                    log.append(rec)
            finally:
                log.close()
            cp["log_bytes"] = log.size
        return None if cp["which"] == "opening" and not tail["rows"] and not tail["idle"] else cp

    def resumed(self, visual):
        """After rewind() and a fresh EpisodeRecords on the folder: `visual` is what the room showed at the last record kept."""
        self._visual = visual
        # A zero-step call immediately after resume still needs the correct motion offset.
        path = os.path.join(self.dir, MOTION)
        if self.motion is None and os.path.isfile(path):
            with open(path, "rb") as f:
                header = json.loads(next(_frames(f))[1])
            self.motion = MotionWriter(path, header["n"], layout=header.get("layout", ""))

    # ---- the end
    def result(self, obj):
        """Write result.json (once, at the end of the episode)."""
        if self.dir is None or self.mute:
            return
        self.commit()
        write_result(self.dir, _plain(obj))

    def close(self):
        if self.log is not None:
            self.log.close()
        if self.motion is not None:
            self.motion.close()


def finished_tail(folder, cp):
    """Read completed calls and any trailing idle commit, with the exact file offsets and visual state at that boundary."""
    out = dict(rows=[], idle=None, log_bytes=cp["log_bytes"], motion_bytes=cp["motion_bytes"], visual=cp.get("visual"))
    path, motion = os.path.join(folder, LOG), os.path.join(folder, MOTION)
    if not os.path.exists(path):
        return out
    have = os.path.getsize(motion) if os.path.exists(motion) else 0
    visual, pos = out["visual"], cp["log_bytes"]
    image_times = []
    out["image_times"] = []
    with open(path, "rb") as f:
        f.seek(pos)
        for line in f:
            rec = _parse_line(line[:-1]) if line.endswith(b"\n") else None
            if rec is None:
                if line.endswith(b"\n"):
                    raise RunModeError("Corrupt call log during recovery")
                break
            pos += len(line)
            if rec.get("k") == "image" and "render_wall_s" in rec:
                image_times.append(rec["render_wall_s"])
            elif rec.get("k") == "visual":
                visual = visual_update(visual, rec)
            elif rec.get("k") == "call" or (rec.get("k") == "note" and rec.get("what") == "idle_boundary"):
                size = rec.get("motion_bytes", out["motion_bytes"])
                if type(size) is not int or not out["motion_bytes"] <= size <= have:
                    raise RunModeError("Incomplete committed motion during recovery")
                # A later call already records its control step, so only the last
                # trailing idle boundary needs a separate replay after the calls.
                if rec["k"] == "call":
                    out["image_times"].extend(image_times)
                    image_times.clear()
                    out["rows"].append(rec)
                    out["idle"] = None
                else:
                    out["idle"] = rec
                out.update(log_bytes=pos, motion_bytes=size, visual=visual)
    return out


def _kept_tail(path, offset):
    """The records after byte `offset` of a log that a rewind must not lose: the notes written from outside the episode loop (probes,
    what a crashed process printed, earlier resumes). The rest of that tail belongs to the call that will be done again."""
    out = []
    if not os.path.exists(path):
        return out
    with open(path, "rb") as f:
        f.seek(offset)
        for line in f:
            rec = _parse_line(line[:-1]) if line.endswith(b"\n") else None
            if rec is None:
                break
            if rec.get("k") == "note" and rec.get("keep"):
                out.append(rec)
    return out


def write_result(folder, obj):
    """result.json, written to a temporary file and renamed: it is either whole or absent."""
    online_manifest(folder)
    p = os.path.join(folder, RESULT)
    with open(p + ".tmp", "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(p + ".tmp", p)


def minimal(manifest):
    return manifest.get("retention") in ("minimal", "minimal-batch")


def outcome(result):
    """Only a recording receipt is a current episode result."""
    receipt = result.get("recording") if isinstance(result, dict) else None
    if not isinstance(receipt, dict) or receipt.get("review") != "video":
        raise RunModeError("Expected a video recording receipt")
    return receipt


def _sync_directory(folder):
    fd = os.open(folder, os.O_DIRECTORY | os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def finish(folder):
    """Finalize only after writers stop. A partial run must retain its recovery workspace."""
    manifest = online_manifest(folder)
    res = read_json_member(folder, RESULT)
    lean = minimal(manifest)
    if lean:
        if os.path.islink(folder):
            raise SealError("Cannot finalize a linked episode")
        payload = res.get("recording")
        if manifest.get("review") == "video":
            if res.get("state") != "finished" or not isinstance(payload, dict) or payload.get("review") != "video":
                raise SealError("Cannot compact an unfinished episode")
        elif res.get("state") != "finished" or not isinstance(payload, dict):
            raise SealError("Cannot compact an unfinished episode")
        for name in (LOG, MOTION, RESULT):
            path = os.path.join(folder, name)
            if not os.path.isfile(path) or os.path.islink(path):
                raise SealError(f"Missing or linked {name}")
        if "files" not in res:
            from .retention import compact
            if manifest.get("review") == "video":
                from . import media
                pending = res.pop("pending_cameras", None)
                digest = media.archive(folder, manifest, committed=pending)
                if digest and pending is None:
                    # Sync this commitment before projection removes image receipts.
                    # On retry either the complete live log or this digest is available.
                    write_result(folder, dict(res, pending_cameras=digest))
                    _sync_directory(folder)
            compact(folder, result=res if manifest.get("review") == "video" else None)
            # An explicit development library may be needed during recovery.
            # Retire its path before hashing the final manifest.
            options = (manifest.get("scene") or {}).get("options") or {}
            if options.get("render_cache"):
                from .agent.util import write_json
                options["render_cache"] = None
                write_json(os.path.join(folder, MANIFEST), manifest)
    else:
        fold_process_log(folder)
    files = {}
    for name in _recording_files(folder, manifest):
        p = os.path.join(folder, name)
        if os.path.exists(p):
            h = hashlib.sha256()
            with open(p, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
            files[name] = dict(bytes=os.path.getsize(p), sha256=h.hexdigest())
    if lean and "files" in res and res["files"] != files:
        raise SealError("Finished episode changed after verification")
    if res.get("files") != files:
        write_result(folder, dict(res, files=files))
    if lean:
        if read_result(folder).get("files") != files:
            raise SealError("Finished episode receipt mismatch")
        _sync_directory(folder)
        if manifest.get("review") == "video":
            from . import media
            media.cleanup(folder)
        if manifest["retention"] == "minimal":
            for name in ("workspace", "egress"):
                work = os.path.join(folder, name)
                if os.path.islink(work):
                    raise SealError(f"Unexpected linked {name} after completion")
                if os.path.isdir(work):
                    shutil.rmtree(work)
        process = os.path.join(folder, PROCESS_LOG)
        if os.path.lexists(process):
            os.unlink(process)
    for name in RECOVERY_FILES:
        p = os.path.join(folder, name)
        if os.path.lexists(p):
            os.unlink(p)
    return files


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
        if (a.keys() != b.keys() or a.get("shape") != b.get("shape") or a.get("name") != b.get("name")):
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
            if (type(index) is not int or not last < index < len(shapes)
                    or not isinstance(fields, dict) or not fields.keys() <= shapes[index].keys()
                    or "name" in fields or "shape" in fields):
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


def append_note(folder, what, **kw):
    """Add one note to the log of an episode whose writer is not running (the runner uses it before the simulation process starts
    and after it has exited)."""
    online_manifest(folder)
    log = Log(os.path.join(folder, LOG))
    log.append(dict(k="note", what=what, keep=True, **_plain(kw)))
    log.close()


def without_machine_names(text, names=()):
    """`text` for a record that may be published: the repository's folder becomes <repository>, the home folder ~, and each of
    `names` (what a model tool reports about the account it is logged in with) <account>."""
    for n in sorted({n for n in names if n and len(n) >= 4}, key=len, reverse=True):
        text = text.replace(n, "<account>")
    home = os.path.expanduser("~")
    for path, word in sorted(((ROOT, "<repository>"), (os.path.realpath(ROOT), "<repository>"), (home, "~"), (os.path.realpath(home), "~")), key=lambda x: -len(x[0])):
        if len(path) > 1:
            text = text.replace(path, word)
    return re.sub(r"/var/tmp/ws-[a-z0-9_]+(?=/|$|[\s'\"])", "<workspace>", text)


def fold_process_log(folder, limit=65536):
    """Move what the processes wrote to stderr into the log (its last `limit` bytes) and remove the file."""
    online_manifest(folder)
    p = os.path.join(folder, PROCESS_LOG)
    if not os.path.exists(p):
        return
    size = os.path.getsize(p)
    if size:
        with open(p, "rb") as f:
            f.seek(max(0, size - limit))
            tail = f.read().decode("utf-8", "replace")
        append_note(folder, "process_output", bytes=size, tail=without_machine_names(tail))
    os.unlink(p)


# ---------------------------------------------------------------------------------------------------------------- sealing
SPOOL_BYTES = 8 << 20
GZIP_MEMBERS = ("log.jsonl", "motion.bin")                                     # compressed inside the tar; everything else as is
LEFT_OUT = (*RECOVERY_FILES, PROCESS_LOG)     # only needed while the episode runs
# Login material of the model tools must never be sealed: it stays in the user's own configuration folder. These are refused by name ...
CREDENTIAL_NAMES = re.compile(r"(^|/)(\.credentials\.json|credentials\.json|auth\.json|\.netrc|\.npmrc|\.env|id_(rsa|dsa|ecdsa|ed25519)[^/]*|[^/]*\.pem|[^/]*\.key)$")
# ... and every file is scanned for strings that look like keys.
SECRET_TEXT = re.compile(rb"(sk-ant-[A-Za-z0-9_-]{20,}|sk-[A-Za-z0-9_-]{32,}|gh[pousr]_[A-Za-z0-9]{30,}|AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY-----"
                         rb"|\"(?:access|refresh)_?[tT]oken\"\s*:\s*\"[A-Za-z0-9._-]{20,}\")")


class SealError(RuntimeError):
    pass


CORE_FILES = (MANIFEST, LOG, MOTION, RESULT)


def _recording_files(folder, manifest):
    from .media import ARCHIVE
    names = [MANIFEST, LOG, MOTION]
    if manifest.get("review") == "video" and debug_mode(manifest) and os.path.lexists(os.path.join(folder, ARCHIVE)):
        if os.path.islink(os.path.join(folder, ARCHIVE)):
            raise SealError("Linked camera archive")
        names.append(ARCHIVE)
    return names


def _files(folder):
    manifest = online_manifest(folder)
    if minimal(manifest):
        return [(name, os.path.join(folder, name)) for name in [*_recording_files(folder, manifest), RESULT]]
    out = []
    for dp, dirs, names in os.walk(folder, followlinks=False):
        dirs.sort()
        for n in sorted(names):
            p = os.path.join(dp, n)
            out.append((os.path.relpath(p, folder), p))
    return out


def find_secrets(folder, *, expected=None):
    """[(relative path, why)] for every file that must not be sealed: credential file names, key-like strings, links out of the folder."""
    bad = []
    real = os.path.realpath(folder)
    files = _files(folder)
    if expected is not None:
        if not isinstance(expected, dict) or set(expected) != {name for name, _ in files if name != RESULT}:
            raise SealError("Recording inventory differs from the receipt")
    for rel, p in files:
        if expected is not None and (os.path.islink(p) or not os.path.isfile(p)):
            raise SealError(f"Missing or linked recording member {rel}")
        if os.path.islink(p):
            if not os.path.realpath(p).startswith(real + os.sep):
                bad.append((rel, "a link that points outside the episode folder"))
            continue
        if CREDENTIAL_NAMES.search(rel):
            bad.append((rel, "a credential file by its name"))
            continue
        with open(p, "rb") as f:
            tail = b""
            # Check the receipt during the existing pre-seal scan. A later
            # byte-for-byte copy of an already damaged file would still match.
            digest = hashlib.sha256() if expected is not None and rel in expected else None
            while True:
                chunk = f.read(1 << 20)
                if not chunk:
                    if digest and expected[rel] != dict(bytes=f.tell(), sha256=digest.hexdigest()):
                        raise SealError(f"Changed recording member {rel}")
                    break
                if digest:
                    digest.update(chunk)
                if SECRET_TEXT.search(tail + chunk):
                    bad.append((rel, "contains a string that looks like a key or token"))
                    break
                tail = chunk[-256:]
    return bad


def _depth_mode(manifest, mode):
    if mode not in ("raw", "quantized") or manifest.get("depth_archive", "raw") != mode:
        raise SealError("depth archive mode does not match the run manifest")
    if mode == "quantized" and (manifest.get("formal") is not False or manifest.get("capture_only", False) is not False):
        raise SealError("quantized depth is for development runs only")


def seal(folder, out=None, *, depth_archive="raw"):
    """Turn a finished episode folder into one file, <folder>.tar, and return its path. Refuses (SealError) when result.json is missing
    or when find_secrets finds anything. The folder itself is left in place; the caller removes it after `check_sealed` passes."""
    folder = os.path.abspath(folder)
    if not os.path.exists(os.path.join(folder, "result.json")):
        raise SealError("the episode has no result.json: it is not finished")
    manifest = online_manifest(folder)
    _depth_mode(manifest, depth_archive)
    expected = None
    if minimal(manifest):
        expected = read_result(folder).get("files")
        if (manifest.get("review") != "video" and depth_archive != "raw") or not expected:
            raise SealError("Expected a finalized minimal run")
    if depth_archive == "quantized" and manifest.get("review") != "video":
        from . import depth_members
        depth_members.check_tree(folder)
    bad = find_secrets(folder, expected=expected)
    if bad:
        raise SealError("not sealed, the folder holds what must not leave this machine: " + "; ".join(f"{r} ({w})" for r, w in bad))
    out = os.fspath(out or folder + ".tar")
    if depth_archive == "quantized" and manifest.get("review") != "video":
        return depth_members.seal(folder, out, manifest)
    parent = os.path.realpath(os.path.dirname(out) or ".")
    if os.path.commonpath((os.path.realpath(folder), parent)) == os.path.realpath(folder):
        raise SealError("Archive must be outside the episode directory")
    with tempfile.NamedTemporaryFile(dir=parent, prefix=".seal-", delete=False) as staging:
        tmp = staging.name
    try:
        _write_tar(folder, tmp)
        with open(tmp, "rb") as f:
            os.fsync(f.fileno())
        os.replace(tmp, out)
        _sync_directory(parent)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return out


def _write_tar(folder, tmp, depth=None):
    def portable(info):
        # Replay uses recorded simulation time. Keep host ownership, file
        # timestamps and local link targets out of the transport metadata.
        info.uid = info.gid = info.mtime = 0
        info.uname = info.gname = ""
        if info.issym():
            source = os.path.join(folder, info.name)
            target = os.path.realpath(source)
            if not target.startswith(os.path.realpath(folder) + os.sep):
                raise SealError("Cannot archive a link outside the episode")
            info.linkname = os.path.relpath(target, os.path.realpath(os.path.dirname(source)))
        return info

    with tarfile.open(tmp, "w", format=tarfile.PAX_FORMAT) as tar:
        for rel, p in _files(folder):
            if depth is not None and rel in depth:
                continue
            if rel in LEFT_OUT or os.path.islink(p) and not os.path.exists(p):
                continue
            if rel in GZIP_MEMBERS:
                # tar needs the final compressed size before writing a member.
                # Spill only large members to disk, one at a time.
                with tempfile.SpooledTemporaryFile(max_size=SPOOL_BYTES, dir=os.path.dirname(tmp)) as buf:
                    with open(p, "rb") as src, gzip.GzipFile(filename="", fileobj=buf, mode="wb", mtime=0) as gz:
                        shutil.copyfileobj(src, gz, length=1 << 20)
                    info = tarfile.TarInfo(rel + ".gz")
                    info.size, info.mode = buf.tell(), 0o644
                    buf.seek(0)
                    tar.addfile(info, buf)
            else:
                tar.add(p, arcname=rel, recursive=False, filter=portable)
        if depth is not None:
            from . import depth_members
            depth_members.append(tar, folder, depth)
    with open(tmp, "rb") as f:
        os.fsync(f.fileno())


def _inventory_matches(archive, names):
    """Require one regular member per expected file, including the receipt."""
    expected = {name + ".gz" if name in GZIP_MEMBERS else name for name in names}
    members = archive.getmembers()
    return (len(members) == len(expected) and all(m.isfile() for m in members)
            and {m.name for m in members} == expected)


def check_depth_archive(tar_path, depth_archive):
    """Validate a sealed depth inventory without the original run. Not a source-equivalence check."""
    manifest = read_json_member(tar_path, MANIFEST)
    if manifest.get("review") == "video":
        _depth_mode(manifest, depth_archive)
        from .media import ARCHIVE
        receipt = read_result(tar_path)["files"].get(ARCHIVE)
        with tarfile.open(tar_path) as archive:
            expected = (*CORE_FILES, ARCHIVE) if receipt is not None else CORE_FILES
            if not _inventory_matches(archive, expected):
                raise SealError("Recording inventory mismatch")
            if receipt is not None:
                if not debug_mode(manifest):
                    raise SealError("Unexpected camera archive")
                with archive.extractfile(ARCHIVE) as f:
                    if hashlib.file_digest(f, "sha256").hexdigest() != receipt["sha256"] or f.tell() != receipt["bytes"]:
                        raise SealError("Damaged camera archive")
        return True
    from . import depth_members
    depth_members.check(tar_path, depth_archive)
    return True


def check_sealed(folder, tar_path, *, depth_archive="raw"):
    """True when every file of the folder that seal() keeps is in the tar with the same content (gzipped members compared after
    decompression). For quantized runs, compare depth to the exact nearest codes or lossless fallback.
    Call it before removing the folder."""
    replaced = ()
    if depth_archive != "raw" and online_manifest(folder).get("review") != "video":
        from . import depth_members
        try:
            replaced = depth_members.check(tar_path, depth_archive, folder)
        except SealError:
            return False
    with tarfile.open(tar_path, "r") as tar:
        names = set(tar.getnames())
        files = _files(folder)
        expected = None
        if minimal(online_manifest(folder)):
            if not _inventory_matches(tar, [name for name, _ in files]):
                return False
            expected = read_result(folder).get("files")
            if not isinstance(expected, dict) or set(expected) != {name for name, _ in files if name != RESULT}:
                return False
        if depth_archive == "raw" and "depth_archive/index.json" in names:
            return False
        for rel, p in files:
            if rel in LEFT_OUT or rel in replaced:
                continue
            if os.path.islink(p):
                if expected is not None or rel not in names:
                    return False
                continue
            member = rel + ".gz" if rel in GZIP_MEMBERS else rel
            if member not in names:
                return False
            src = tar.extractfile(member)
            src = gzip.GzipFile(fileobj=src) if rel in GZIP_MEMBERS else src
            digest = hashlib.sha256() if expected is not None and rel in expected else None
            with open(p, "rb") as f:
                while True:
                    a, b = f.read(1 << 20), src.read(1 << 20)
                    if a != b:
                        return False
                    if not a:
                        break
                    if digest:
                        digest.update(a)
                if digest and expected[rel] != dict(bytes=f.tell(), sha256=digest.hexdigest()):
                    return False
    return True

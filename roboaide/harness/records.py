"""The records of one episode: few files, append-only, safe against a kill at any moment.

While an episode runs its folder holds a fixed number of files, however long it runs:

    manifest.json        written once at the start (by the runner)
    log.jsonl            Log: one line per record -- tool calls with their results, events, images taken, what the room shows
                         (screens, lamps), probes, resumes. Append-only. Record kinds: see EpisodeRecords.
    motion.bin           MotionWriter: the motion of everything, a few frames per simulated second, only what changed. Append-only.
    checkpoint.bin       write_checkpoint: the newest complete state, for resuming. Overwritten each time ...
    checkpoint.prev.bin  ... and the one before it, in case the newest is damaged.
    result.json          written once at the end: the grade, the grading history it was computed from, the fingerprints of the files
    process.log          what the processes wrote to stderr; folded into the log and removed when the episode ends
    model_session/       optional Claude Code session copy, filtered by without_machine_names. Codex session files are not copied.
    workspace/           the model's own files

`EpisodeRecords` is the one writer of log, motion and checkpoints while an episode runs.

When the episode is over `seal` turns the folder into ONE file, <folder>.tar (an uncompressed tar whose log and motion members are
gzip-compressed inside; checkpoints are left out). `read_log` and `read_motion` read from the folder or straight from the tar.

Every record carries its own length or line end and a CRC-32. A process killed in the middle of a write leaves a torn last record;
opening a file for appending cuts it off, and readers stop before it. Writers call fsync in `commit()`, which the episode loop calls
when a tool call ends: what a finished call wrote survives a power cut.
"""
import gzip
import hashlib
import io
import json
import os
import pickle
import re
import struct
import tarfile
import zlib
from contextlib import contextmanager

import numpy as np

from roboaide.paths import ROOT

# ---------------------------------------------------------------------------------------------------------------- log.jsonl
# A line is  {"crc":"<8 hex digits>","rec":<the record as compact JSON>}\n  and the CRC-32 is of the bytes of <the record ...> exactly as
# written. It stays plain JSON Lines (any tool can read it) and a damaged or half-written line is recognised without guessing.
_LINE = re.compile(rb'^\{"crc":"([0-9a-f]{8})","rec":(.*)\}$', re.S)


def _parse_line(line):
    """The record of one line (without its newline), or None when the line is torn or damaged."""
    m = _LINE.match(line)
    if not m or f"{zlib.crc32(m.group(2)) & 0xffffffff:08x}".encode() != m.group(1):
        return None
    try:
        return json.loads(m.group(2))
    except ValueError:
        return None


def _valid_prefix(path):
    """(number of valid records, byte length of the valid prefix) of a log file."""
    n = good = 0
    with open(path, "rb") as f:
        for line in f:
            if not line.endswith(b"\n") or _parse_line(line[:-1]) is None:
                break
            n += 1
            good += len(line)
    return n, good


class Log:
    """Append-only event log. Opening it cuts off a torn tail left by a killed process (`repaired` says how many bytes went)."""

    def __init__(self, path):
        _guard_reopen(path)
        self.path = path
        self.count, self.repaired = 0, 0
        if os.path.exists(path):
            self.count, good = _valid_prefix(path)
            size = os.path.getsize(path)
            if good < size:
                self.repaired = size - good
                with open(path, "r+b") as f:
                    f.truncate(good)
                    f.flush()
                    os.fsync(f.fileno())
        self._f = open(path, "ab")
        self.size = os.path.getsize(path)

    def append(self, record):
        """Add one record (a JSON-serialisable dict). It is on disk for certain only after commit()."""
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
TIERS = dict(compact=dict(fps=10.0, eps=1e-4, dtype="<f4"),        # 0.1 mm, 0.006 degree; quaternion components likewise
             fine=dict(fps=30.0, eps=0.0, dtype="<f8"))            # everything, lossless
KEY_EVERY_S = 600.0
_HEAD = struct.Struct("<4sBI")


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
    add(time, vector) may be called every physics step; it keeps the frames the tier asks for and drops the rest."""

    def __init__(self, path, n, tier="compact", layout=""):
        if tier not in TIERS:
            raise ValueError(f"motion tier must be one of {sorted(TIERS)}")
        _guard_reopen(path)
        self.path, self.n, self.tier = path, int(n), tier
        t = TIERS[tier]
        self.dt, self.eps, self.dtype = 1.0 / t["fps"], t["eps"], np.dtype(t["dtype"])
        self.repaired = 0
        self._last = None                     # the value last written for each entry
        self._t_frame = self._t_key = None
        if os.path.exists(path) and os.path.getsize(path):
            self._resume(path, layout)
            self._f = open(path, "ab")
        else:
            self._f = open(path, "ab")
            self._f.write(_frame(0, json.dumps(dict(n=self.n, tier=tier, fps=t["fps"], eps=t["eps"], dtype=t["dtype"], layout=layout)).encode()))
        self._f.flush()
        self.size = os.path.getsize(path)

    def _resume(self, path, layout):
        """Continue an existing file: check it is the same kind of record, cut a torn tail, and pick up the last written values."""
        good = 0
        with open(path, "rb") as f:
            for kind, payload, end in _frames(f):
                good = end
                if kind == 0:
                    h = json.loads(payload)
                    if (h["n"], h["tier"], h.get("layout", "")) != (self.n, self.tier, layout):
                        raise ValueError(f"{path} was written for another vector or tier: {h}")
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
        if self._last is None or time >= self._t_key + KEY_EVERY_S:
            self.size += self._f.write(_frame(1, struct.pack("<d", time) + stored.tobytes()))
            self._last, self._t_key = stored.astype(np.float64), time
        else:
            idx = np.flatnonzero(np.abs(v - self._last) > self.eps) if self.eps > 0 else np.flatnonzero(stored.astype(np.float64) != self._last)
            self.size += self._f.write(_frame(2, struct.pack("<dI", time, len(idx)) + idx.astype("<u4").tobytes() + stored[idx].tobytes()))
            self._last[idx] = stored[idx]
        self._t_frame = time
        return True

    def commit(self):
        self._f.flush()
        os.fsync(self._f.fileno())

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
# checkpoint.bin = b"GRCP" | payload length u64 | crc32 u32 | payload. The payload is whatever the backend's capture returns, as bytes.
_CP = struct.Struct("<4sQI")
CHECKPOINT, CHECKPOINT_PREV = "checkpoint.bin", "checkpoint.prev.bin"


def write_checkpoint(folder, payload):
    """Make `payload` the newest checkpoint; the previous newest becomes checkpoint.prev.bin. Never leaves the folder without a whole
    checkpoint: the new one is written to a temporary file and synced before any rename."""
    online_manifest(folder)
    cur, prev, tmp = (os.path.join(folder, n) for n in (CHECKPOINT, CHECKPOINT_PREV, CHECKPOINT + ".tmp"))
    with open(tmp, "wb") as f:
        f.write(_CP.pack(b"GRCP", len(payload), zlib.crc32(payload) & 0xffffffff))
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    if os.path.exists(cur):
        os.replace(cur, prev)
    os.replace(tmp, cur)
    d = os.open(folder, os.O_RDONLY)
    try:
        os.fsync(d)
    finally:
        os.close(d)


def _read_checkpoint_file(path):
    try:
        with open(path, "rb") as f:
            head = f.read(_CP.size)
            if len(head) < _CP.size:
                return None
            magic, n, crc = _CP.unpack(head)
            payload = f.read(n + 1)
    except OSError:
        return None
    if magic != b"GRCP" or len(payload) != n or (zlib.crc32(payload) & 0xffffffff) != crc:
        return None
    return payload


def read_checkpoint(folder):
    """(payload, which) of the newest whole checkpoint: which is "newest" or "previous" (the newest was damaged or missing), or
    (None, None) when there is none."""
    for name, which in ((CHECKPOINT, "newest"), (CHECKPOINT_PREV, "previous")):
        p = _read_checkpoint_file(os.path.join(folder, name))
        if p is not None:
            return p, which
    return None, None


# ---------------------------------------------------------------------------------------------------------------- one episode
LOG, MOTION, RESULT, MANIFEST, PROCESS_LOG = "log.jsonl", "motion.bin", "result.json", "manifest.json", "process.log"
KINDS = ("call", "event", "image", "visual", "note")
RECORDING = "recording.json"


class RunModeError(ValueError):
    """A recording, or a folder that cannot safely be treated as an online run."""


def online_manifest(folder):
    """Check the directory itself before any online launch, repair, rewind or finalization.

    The receipt is written last. An interrupted capture already has capture_only in its
    manifest, and an absent or unreadable manifest is never permission to delete logs.
    """
    path = os.path.join(folder, MANIFEST)
    if os.path.lexists(os.path.join(folder, RECORDING)):
        raise RunModeError("Offline recording: use 'python -m roboaide.harness.offline grade', not online resume or replay")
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
    return manifest


def _guard_reopen(path):
    # The first write belongs to the recorder. Opening for append can repair (truncate) a torn tail.
    if os.path.basename(path) in (LOG, MOTION) and os.path.lexists(path):
        online_manifest(os.path.dirname(path))


def pack_state(state):
    """A checkpoint payload: any picklable state, compressed."""
    return zlib.compress(pickle.dumps(state, protocol=5), 1)


def unpack_state(payload):
    return pickle.loads(zlib.decompress(payload))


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

    def __init__(self, folder=None, motion_tier="compact"):
        if folder and any(os.path.lexists(os.path.join(folder, n)) for n in (MOTION, RECORDING)):
            online_manifest(folder)
        self.dir, self.mute, self.tier = folder, False, motion_tier
        self.mem = {k: [] for k in KINDS}
        self.log = Log(os.path.join(folder, LOG)) if folder else None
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
        self.put("call", dict(row, motion_bytes=self.motion.size if self.motion else 0))     # where the motion record stood when the call finished (finished_tail)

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
            visual = json.loads(json.dumps(_plain(visual_fn())))
            if visual != self._visual:
                self._visual = visual
                self.put("visual", dict(t=round(float(t), 4), state=visual))
        if self.motion is None:
            v = np.asarray(vector_fn(), np.float64)
            self.motion = MotionWriter(os.path.join(self.dir, MOTION), len(v), self.tier, layout)
            self.motion.add(t, v, force=force)                  # a new file takes its first frame anyway; a continued one keeps its rhythm
        else:
            self.motion.add(t, vector_fn(), force=force)

    # ---- checkpoints
    def commit(self):
        """What has been recorded so far is on disk when this returns."""
        if self.log is not None:
            self.log.commit()
        if self.motion is not None:
            self.motion.commit()

    def checkpoint(self, state):
        """Make `state` the newest checkpoint. Log and motion are synced first and their lengths go into the checkpoint, so a resume
        can cut both back to exactly this moment."""
        if self.dir is None or self.mute:
            return
        self.commit()
        write_checkpoint(self.dir, pack_state(dict(version=1, log_bytes=self.log.size, motion_bytes=self.motion.size if self.motion else 0,
                                                    visual=self._visual, state=state)))

    @staticmethod
    def rewind(folder):
        """Before resuming: read the newest whole checkpoint and cut log and motion back to the end of the last call that finished
        after it was taken (what a killed process wrote after that belongs to the call that is going to be done again; the calls
        between the checkpoint and that end stay recorded, and the simulation does them again without recording). Returns the
        checkpoint's dict, or None when the episode has no usable checkpoint -- then log and motion are removed and the episode
        starts over."""
        online_manifest(folder)
        payload, which = read_checkpoint(folder)
        cp = None
        if payload is not None:
            cp = unpack_state(payload)
            cp["which"] = which
            for name, size in ((LOG, cp["log_bytes"]), (MOTION, cp["motion_bytes"])):
                p = os.path.join(folder, name)
                have = os.path.getsize(p) if os.path.exists(p) else 0
                if have < size:
                    cp = None                                  # the files are shorter than the checkpoint says: it cannot be trusted
                    break
            if cp is not None:
                tail = finished_tail(folder, cp)
                cp["log_bytes"], cp["motion_bytes"], cp["finished_after"] = tail["log_bytes"], tail["motion_bytes"], len(tail["rows"])
                kept = _kept_tail(os.path.join(folder, LOG), cp["log_bytes"])
                for name, size in ((LOG, cp["log_bytes"]), (MOTION, cp["motion_bytes"])):
                    p = os.path.join(folder, name)
                    if os.path.exists(p) and os.path.getsize(p) > size:
                        os.truncate(p, size)
                if kept:
                    log = Log(os.path.join(folder, LOG))
                    for rec in kept:
                        log.append(rec)
                    log.close()
                    cp["log_bytes"] = log.size
        if cp is None:
            for name in (LOG, MOTION, CHECKPOINT, CHECKPOINT_PREV):
                p = os.path.join(folder, name)
                if os.path.exists(p):
                    os.unlink(p)
        return cp

    def resumed(self, visual):
        """After rewind() and a fresh EpisodeRecords on the folder: `visual` is what the room showed at the last record kept."""
        self._visual = visual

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
    """The calls that finished after checkpoint `cp` (its dict) was taken: dict(rows = their records in order, log_bytes and
    motion_bytes = how long log and motion were when the last of them finished, visual = what the room showed then). A call is
    finished when its record is whole and the motion file is as long as the record says; the first that is not ends the list."""
    out = dict(rows=[], log_bytes=cp["log_bytes"], motion_bytes=cp["motion_bytes"], visual=cp.get("visual"))
    path, motion = os.path.join(folder, LOG), os.path.join(folder, MOTION)
    if not os.path.exists(path):
        return out
    have = os.path.getsize(motion) if os.path.exists(motion) else 0
    visual, pos = out["visual"], cp["log_bytes"]
    with open(path, "rb") as f:
        f.seek(pos)
        for line in f:
            rec = _parse_line(line[:-1]) if line.endswith(b"\n") else None
            if rec is None:
                break
            pos += len(line)
            if rec.get("k") == "visual":
                visual = rec["state"]
            elif rec.get("k") == "call":
                if rec.get("motion_bytes", 0) > have:
                    break
                out["rows"].append(rec)
                out.update(log_bytes=pos, motion_bytes=rec.get("motion_bytes", out["motion_bytes"]), visual=visual)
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


def finish(folder):
    """The last step of a finished episode, done by whoever ran it once no process writes any more: fold the process output into the
    log, put the size and SHA-256 of manifest, log and motion into result.json, remove the checkpoints. Can be repeated."""
    online_manifest(folder)
    fold_process_log(folder)
    res = read_json_member(folder, RESULT)
    files = {}
    for name in (MANIFEST, LOG, MOTION):
        p = os.path.join(folder, name)
        if os.path.exists(p):
            h = hashlib.sha256()
            with open(p, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
            files[name] = dict(bytes=os.path.getsize(p), sha256=h.hexdigest())
    if res.get("files") != files:
        write_result(folder, dict(res, files=files))
    for name in (CHECKPOINT, CHECKPOINT_PREV, CHECKPOINT + ".tmp"):
        p = os.path.join(folder, name)
        if os.path.exists(p):
            os.unlink(p)
    return files


def read_json_member(source, name):
    """A JSON file of an episode (folder or sealed tar)."""
    with _open_member(source, name) as f:
        return json.loads(f.read().decode("utf-8"))


def read_result(source):
    return read_json_member(source, RESULT)


def records(source, kind=None):
    """The records of an episode's log (folder or sealed tar), optionally of one kind, without their "k"."""
    for rec in read_log(source):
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
    return text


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
GZIP_MEMBERS = ("log.jsonl", "motion.bin")                                     # compressed inside the tar; everything else as is
LEFT_OUT = (CHECKPOINT, CHECKPOINT_PREV, CHECKPOINT + ".tmp", PROCESS_LOG)     # only needed while the episode runs
# Login material of the model tools must never be sealed: it stays in the user's own configuration folder. These are refused by name ...
CREDENTIAL_NAMES = re.compile(r"(^|/)(\.credentials\.json|credentials\.json|auth\.json|\.netrc|\.npmrc|\.env|id_(rsa|dsa|ecdsa|ed25519)[^/]*|[^/]*\.pem|[^/]*\.key)$")
# ... and every file is scanned for strings that look like keys.
SECRET_TEXT = re.compile(rb"(sk-ant-[A-Za-z0-9_-]{20,}|sk-[A-Za-z0-9]{32,}|gh[pousr]_[A-Za-z0-9]{30,}|AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY-----"
                         rb"|\"(?:access|refresh)_?[tT]oken\"\s*:\s*\"[A-Za-z0-9._-]{20,}\")")


class SealError(RuntimeError):
    pass


def _files(folder):
    out = []
    for dp, dirs, names in os.walk(folder, followlinks=False):
        dirs.sort()
        for n in sorted(names):
            p = os.path.join(dp, n)
            out.append((os.path.relpath(p, folder), p))
    return out


def find_secrets(folder):
    """[(relative path, why)] for every file that must not be sealed: credential file names, key-like strings, links out of the folder."""
    bad = []
    real = os.path.realpath(folder)
    for rel, p in _files(folder):
        if os.path.islink(p):
            if not os.path.realpath(p).startswith(real + os.sep):
                bad.append((rel, "a link that points outside the episode folder"))
            continue
        if CREDENTIAL_NAMES.search(rel):
            bad.append((rel, "a credential file by its name"))
            continue
        with open(p, "rb") as f:
            tail = b""
            while True:
                chunk = f.read(1 << 20)
                if not chunk:
                    break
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
    if depth_archive == "quantized":
        from . import depth_members
        depth_members.check_tree(folder)
    bad = find_secrets(folder)
    if bad:
        raise SealError("not sealed, the folder holds what must not leave this machine: " + "; ".join(f"{r} ({w})" for r, w in bad))
    out = os.fspath(out or folder + ".tar")
    if depth_archive == "quantized":
        return depth_members.seal(folder, out, manifest)
    tmp = out + f".{os.getpid()}.tmp"
    _write_tar(folder, tmp)
    os.replace(tmp, out)
    return out


def _write_tar(folder, tmp, depth=None):
    with tarfile.open(tmp, "w", format=tarfile.PAX_FORMAT) as tar:
        for rel, p in _files(folder):
            if depth is not None and rel in depth:
                continue
            if rel in LEFT_OUT or os.path.islink(p) and not os.path.exists(p):
                continue
            if rel in GZIP_MEMBERS:
                buf = io.BytesIO()
                with open(p, "rb") as src, gzip.GzipFile(fileobj=buf, mode="wb", mtime=0) as gz:
                    while True:
                        chunk = src.read(1 << 20)
                        if not chunk:
                            break
                        gz.write(chunk)
                info = tarfile.TarInfo(rel + ".gz")
                info.size, info.mtime, info.mode = buf.tell(), int(os.path.getmtime(p)), 0o644
                buf.seek(0)
                tar.addfile(info, buf)
            else:
                tar.add(p, arcname=rel, recursive=False)
        if depth is not None:
            from . import depth_members
            depth_members.append(tar, folder, depth)
    with open(tmp, "rb") as f:
        os.fsync(f.fileno())


def check_depth_archive(tar_path, depth_archive):
    """Validate a sealed depth inventory without the original run. Not a source-equivalence check."""
    from . import depth_members
    depth_members.check(tar_path, depth_archive)
    return True


def check_sealed(folder, tar_path, *, depth_archive="raw"):
    """True when every file of the folder that seal() keeps is in the tar with the same content (gzipped members compared after
    decompression). For quantized runs, compare depth to the exact nearest codes or lossless fallback.
    Call it before removing the folder."""
    replaced = ()
    if depth_archive != "raw":
        from . import depth_members
        try:
            replaced = depth_members.check(tar_path, depth_archive, folder)
        except SealError:
            return False
    with tarfile.open(tar_path, "r") as tar:
        names = set(tar.getnames())
        if depth_archive == "raw" and "depth_archive/index.json" in names:
            return False
        for rel, p in _files(folder):
            if rel in LEFT_OUT or rel in replaced:
                continue
            if os.path.islink(p):
                if rel not in names:
                    return False
                continue
            member = rel + ".gz" if rel in GZIP_MEMBERS else rel
            if member not in names:
                return False
            src = tar.extractfile(member)
            src = gzip.GzipFile(fileobj=src) if rel in GZIP_MEMBERS else src
            with open(p, "rb") as f:
                while True:
                    a, b = f.read(1 << 20), src.read(1 << 20)
                    if a != b:
                        return False
                    if not a:
                        break
    return True

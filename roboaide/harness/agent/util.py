"""Small helpers of the agent side: JSON encoding (numpy arrays included), hashes, jsonl, atomic writes, and the texts given to the model
(benchmark/public.md, see the section at the end). Standard library only; numpy is imported where it is used.
"""
import base64
import hashlib
import json
import os
import re
import tempfile


def to_plain(v):
    """Turns numpy scalars and arrays into plain Python values (arrays become lists). For logs and RPC."""
    t = type(v).__module__
    if isinstance(v, dict):
        return {str(k): to_plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, set)):
        return [to_plain(x) for x in v]
    if t == "numpy":
        import numpy as np
        if isinstance(v, np.ndarray):
            return v.tolist()
        if isinstance(v, np.bool_):
            return bool(v)
        if isinstance(v, np.integer):
            return int(v)
        if isinstance(v, np.floating):
            return float(v)
    return v


def pack(v):
    """Lossless encoding for checkpoints: numpy arrays become {"__nd__": dtype, "shape": ..., "b64": ...}, the rest as in to_plain."""
    if isinstance(v, dict):
        return {str(k): pack(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [pack(x) for x in v]
    if type(v).__module__ == "numpy":
        import numpy as np
        if isinstance(v, np.ndarray):
            return {"__nd__": str(v.dtype), "shape": list(v.shape), "b64": base64.b64encode(np.ascontiguousarray(v).tobytes()).decode()}
        return to_plain(v)
    return v


def unpack(v):
    if isinstance(v, dict):
        if "__nd__" in v:
            import numpy as np
            return np.frombuffer(base64.b64decode(v["b64"]), dtype=v["__nd__"]).reshape(v["shape"]).copy()
        return {k: unpack(x) for k, x in v.items()}
    if isinstance(v, list):
        return [unpack(x) for x in v]
    return v


def canon(v):
    """Canonical JSON text (sorted keys, no spaces), for hashing and comparing."""
    return json.dumps(to_plain(v), ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha(data):
    if isinstance(data, str):
        data = data.encode()
    return hashlib.sha256(data).hexdigest()


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha_tree(root, skip=("__pycache__",)):
    """Hash of a directory: files sorted by relative path, the (path, content hash) of each hashed once more. Returns (total hash, {relative path: hash})."""
    files = {}
    for d, dirs, names in os.walk(root):
        dirs[:] = sorted(x for x in dirs if x not in skip)
        for n in sorted(names):
            p = os.path.join(d, n)
            files[os.path.relpath(p, root)] = sha_file(p)
    return sha(canon(files)), files


def write_json(path, obj, indent=1):
    """Atomic write: writes a temporary file, then renames it, so a process killed midway never leaves half a file."""
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=d, prefix=".tmp_")
    with os.fdopen(fd, "w") as f:
        json.dump(to_plain(obj), f, ensure_ascii=False, indent=indent)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def read_json(path):
    with open(path) as f:
        return json.load(f)


class Jsonl:
    """Append-only jsonl; flushed after every record, so a killed process loses at most the record being written."""

    def __init__(self, path, mute=False):
        self.path, self.mute = path, mute
        self._f = None

    def write(self, obj):
        if self.mute:
            return
        if self._f is None:
            os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
            self._f = open(self.path, "a")
        self._f.write(json.dumps(to_plain(obj), ensure_ascii=False) + "\n")
        self._f.flush()

    def close(self):
        if self._f is not None:
            self._f.close()
            self._f = None


def read_jsonl(path):
    """Reads jsonl; a truncated last line (a killed process) is dropped."""
    out = []
    if not os.path.exists(path):
        return out
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                break
    return out


def rewrite_jsonl(path, rows):
    d = os.path.dirname(os.path.abspath(path))
    fd, tmp = tempfile.mkstemp(dir=d, prefix=".tmp_")
    with os.fdopen(fd, "w") as f:
        for r in rows:
            f.write(json.dumps(to_plain(r), ensure_ascii=False) + "\n")
    os.replace(tmp, path)


# ====================================================================================================
# The texts given to the model: every text the benchmark gives to a model is a section of benchmark/public.md.
#
#     text(key, **values)     the text named key, every {placeholder} filled from values (names: lower case, digits, underscore; other
#                             braces, e.g. JSON examples, are left alone). A missing key, a placeholder without a value or a value for a
#                             placeholder the text does not have is an error.
#     source(key)             the text as written (the run manifest records its hash);  placeholders(key)  the placeholders it uses
#     names()                 every key, in file order
# How the file splits (stated again at the top of public.md): a line starting with "#" is a heading; "### <key>" starts a text, "#" and
# "##" headings only end one; a text is the lines after its heading up to the next heading or the end of the file, trailing newlines
# removed. The file is read once. Numbers come from rules.CONSTANTS through the callers, so each number is defined once. The agent
# process reads public.md too (jail.read_roots allows that one file).

PUBLIC_MD = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), "benchmark", "public.md")
_SLOT = re.compile(r"\{([a-z_][a-z0-9_]*)\}")
_KEY = re.compile(r"[a-z0-9_]+(/[a-z0-9_]+)*")
_TEXTS = {}


def _texts():
    if not _TEXTS:
        with open(PUBLIC_MD, encoding="utf-8", newline="") as f:
            lines = f.read().split("\n")
        out, key, body = {}, None, []
        for i, line in enumerate(lines + ["#"], 1):
            if not line.startswith("#"):
                if key is not None:
                    body.append(line)
                continue
            if key is not None:
                out[key] = "\n".join(body).rstrip("\n")
            key, body = None, []
            if line.startswith("### "):
                key = line[4:]
                if not _KEY.fullmatch(key) or key in out:
                    raise ValueError(f"{PUBLIC_MD}:{i}: bad or repeated text key {key!r}")
            elif not (line == "#" or line.startswith("# ") or line.startswith("## ")):
                raise ValueError(f"{PUBLIC_MD}:{i}: a line starting with '#' that is not a '#', '##' or '### <key>' heading")
        _TEXTS.update(out)
    return _TEXTS


def source(key):
    t = _texts()
    if key not in t:
        raise FileNotFoundError(f"no text {key!r} in {PUBLIC_MD}")
    return t[key]


def placeholders(key):
    return sorted(set(_SLOT.findall(source(key))))


def text(key, /, **values):
    raw = source(key)
    slots = set(_SLOT.findall(raw))
    missing, extra = slots - set(values), set(values) - slots
    if missing or extra:
        raise KeyError(f"text {key}: " + "; ".join(x for x in (f"no value for {sorted(missing)}" if missing else "",
                                                                f"no placeholder for {sorted(extra)}" if extra else "") if x))
    return _SLOT.sub(lambda m: str(values[m.group(1)]), raw)


def names():
    return list(_texts())

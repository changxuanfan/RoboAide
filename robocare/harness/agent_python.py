"""Reviewable Agent Python for completed minimal runs. Never import or execute it."""

import hashlib
import os
import re
import stat

from . import record_io as records

_SKIP = {
    ".pkgs",
    ".home",
    ".cache",
    ".git",
    ".venv",
    "venv",
    "tmp",
    "__pycache__",
    "site-packages",
    "dist-packages",
    "node_modules",
    "vendor",
    "third_party",
}
# Bound helper reads even when a workspace contains a large sparse Python file.
_HELPER_BYTES = 4 << 20
_EXCEPTION = re.compile(r"^([a-zA-Z_]\w*(?:\.\w+)*)(?:: |:$|$)")


def _outcome(response):
    result = response.get("result", response)
    if not isinstance(result, dict):
        return dict(ok=None)
    info = dict(ok=result.get("ok"))
    if "exit_code" in result:
        info["exit_code"] = result["exit_code"]
    if info["ok"] is False:
        if str(result.get("error", "")).startswith("stopped after "):
            info["exception_type"] = "TimeoutError"
        stderr = result.get("stderr") or ""
        lines = stderr.rstrip().splitlines()
        if lines:
            # Python prints the class on the last unindented traceback line.
            for line in reversed(lines):
                match = _EXCEPTION.match(line)
                if match and (
                    match[1].endswith(("Error", "Exception", "Interrupt", "Exit"))
                    or "Traceback (most recent call last)" in stderr
                    and ":" in line
                ):
                    if len(match[1]) <= 128 and not records.SECRET_TEXT.search(match[1].encode()):
                        info["exception_type"] = match[1]
                    break
            if not records.SECRET_TEXT.search(stderr.encode()):
                info["stderr_tail"] = records.without_machine_names(lines[-1]).encode()[-512:].decode("utf-8", "ignore")
    return info


class Sources:
    def __init__(self):
        self.bodies = {}
        self.files = {}
        self.omitted = {}
        self.refs = set()

    def _add(self, data):
        key = hashlib.sha256(data).hexdigest()
        if key not in self.bodies:
            if records.SECRET_TEXT.search(data):
                self.bodies[key] = {"omitted": "credential"}
            elif b"\0" in data:
                self.bodies[key] = {"omitted": "binary"}
            else:
                try:
                    self.bodies[key] = data.decode("utf-8")
                except UnicodeDecodeError:
                    self.bodies[key] = {"omitted": "non-utf8"}
        return key

    def call(self, row):
        if "response" in row:
            info = row["python"] = _outcome(row["response"])
            args = row["args"]
            if isinstance(args, dict) and isinstance(args.get("code"), str):
                info["source_sha256"] = self._add(args["code"].encode())
                # Keep the replay argument shape. Physics replay has no workspace.
                if args["code"]:
                    args["code"] = "pass"
        key = row.get("python", {}).get("source_sha256")
        if key:
            self.refs.add(key)

    def _helpers(self, workspace):
        if workspace.is_symlink():
            raise records.SealError("Linked workspace during source collection")
        if not workspace.exists():
            return
        remaining = _HELPER_BYTES
        for root, dirs, names, fd in os.fwalk(workspace, follow_symlinks=False):
            dirs[:] = sorted(d for d in dirs if d not in _SKIP and not d.endswith((".egg-info", ".dist-info")))
            for name in sorted(names):
                if not name.endswith(".py"):
                    continue
                path = os.path.relpath(os.path.join(root, name), workspace)
                try:
                    if records.SECRET_TEXT.search(path.encode()):
                        continue
                except UnicodeEncodeError:
                    continue
                st = os.stat(name, dir_fd=fd, follow_symlinks=False)
                if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1:
                    continue
                if st.st_size > _HELPER_BYTES:
                    self.omitted[path] = "size"
                    continue
                with os.fdopen(os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd), "rb") as f:
                    data = f.read(st.st_size + 1)
                if len(data) != st.st_size:
                    raise records.SealError("Helper changed during source collection")
                if hashlib.sha256(data).hexdigest() not in self.bodies:
                    if len(data) > remaining:
                        self.omitted[path] = "size"
                        continue
                    remaining -= len(data)
                self.files[path] = self._add(data)

    def finish(self, workspace, previous):
        # A crash between replacing the log and writing result.json may retry projection.
        if previous is not None:
            self.bodies = previous["sources"]
            self.files = previous["files"]
            self.omitted = previous["skipped"]
        else:
            self._helpers(workspace)
        if self.refs | set(self.files.values()) != self.bodies.keys():
            raise records.SealError("Broken Python source references")
        for key, body in self.bodies.items():
            if isinstance(body, str) and hashlib.sha256(body.encode()).hexdigest() != key:
                raise records.SealError("Python source digest mismatch")
        if self.bodies or self.omitted:
            return dict(k="note", what="agent_python", sources=self.bodies, files=self.files, skipped=self.omitted)

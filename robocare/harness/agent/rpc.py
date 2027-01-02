"""The narrow interface between processes: line-delimited JSON over a local socket pair (socketpair); every message is checked against a schema.

Robot channel (the agent is the requester):
    -> {"v": 1, "id": int, "op": "hello"}                              <- {"v": 1, "id": same, "ok": true, "result": {public task content, tools}}
    -> {"v": 1, "id": int, "op": "call", "tool": name, "args": {...}}  <- {"v": 1, "id": same, "ok": true, "result": {"result", "sim_time"}}
    -> {"v": 1, "id": int, "op": "turn_end"}                         <- pending action results, a wait status or an empty result
    -> {"v": 1, "id": int, "op": "turn_ack", "data": {"delivery": n}}  <- confirmation for this delivery number
    -> {"v": 1, "id": int, "op": "bye", "reason": "..."}               <- {"v": 1, "id": same, "ok": true, "result": {}}
    on error                                                           <- {"v": 1, "id": same or null, "ok": false, "error": {"code", "message"}}
One message per line, at most MAX_LINE bytes. The scheduler process creates the sockets and hands them to both sides as file descriptors;
there is no address in the file system to connect to.
"""

import json
import select
import socket
import threading
import time

from robocare.harness import RPC_VERSION

from .schema import check

MAX_LINE = 4 << 20
TOOL_TIMEOUT_S = 172800  # includes the time to reconstruct physics after a server interruption

ROBOT_REQ = {
    "type": "dict",
    "required": ["v", "id", "op"],
    "keys": {
        "v": {"type": "int", "enum": [RPC_VERSION]},
        "id": {"type": "int", "min": 0},
        "op": {"type": "str", "enum": ["hello", "call", "bye", "note", "turn_end", "turn_ack"]},
        "tool": {"type": "str", "max": 64},
        "args": {"type": "dict"},
        "reason": {"type": "str", "max": 200},
        "key": {"type": "str", "max": 128},
        "paused_s": {"type": "num", "min": 0},
        "what": {"type": "str", "max": 64},
        "data": {"type": "dict"},
    },
}
RESP = {
    "type": "dict",
    "required": ["v", "id", "ok"],
    "keys": {
        "v": {"type": "int", "enum": [RPC_VERSION]},
        "id": {"type": ["int", "null"]},
        "ok": {"type": "bool"},
        "result": {"type": "dict"},
        "error": {
            "type": "dict",
            "required": ["code", "message"],
            "keys": {"code": {"type": "str"}, "message": {"type": "str"}},
        },
    },
}


class Closed(Exception):
    """The other end closed the connection (its process exited or crashed)."""


class Timeout(Exception):
    pass


class BadMessage(Exception):
    """A received line is not a valid message. code: too_long / not_json / bad_schema."""

    def __init__(self, code, message, msg_id=None):
        super().__init__(message)
        self.code, self.message, self.msg_id = code, message, msg_id


class Channel:
    def __init__(self, sock):
        self.sock = sock
        self.buf = b""

    @classmethod
    def from_fd(cls, fd):
        return cls(socket.socket(fileno=fd))

    def send(self, obj):
        data = json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode() + b"\n"
        try:
            self.sock.sendall(data)
        except (BrokenPipeError, ConnectionResetError, OSError):
            raise Closed() from None

    def recv(self, timeout=None, schema=None):
        """Receives one message. Raises Timeout on a timeout, Closed when the other end closed, BadMessage when the content is wrong (that line
        has been discarded and the channel can still be used)."""
        deadline = time.monotonic() + timeout if timeout is not None else None
        while b"\n" not in self.buf:
            if deadline is not None:
                timeout = max(0.0, deadline - time.monotonic())
            if len(self.buf) > MAX_LINE:
                self._skip_line(timeout)
                raise BadMessage("too_long", f"message longer than {MAX_LINE} bytes")
            r, _, _ = select.select([self.sock], [], [], timeout)
            if not r:
                raise Timeout()
            try:
                chunk = self.sock.recv(65536)
            except (ConnectionResetError, OSError):
                raise Closed() from None
            if not chunk:
                raise Closed()
            self.buf += chunk
        line, self.buf = self.buf.split(b"\n", 1)
        if len(line) > MAX_LINE:
            raise BadMessage("too_long", f"message longer than {MAX_LINE} bytes")
        try:
            msg = json.loads(line)
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            raise BadMessage("not_json", f"not valid JSON: {e}") from None
        if schema is not None:
            errs = check(msg, schema)
            if errs:
                mid = msg.get("id") if isinstance(msg, dict) and isinstance(msg.get("id"), int) else None
                raise BadMessage("bad_schema", "; ".join(f"{p or '<root>'}: {m}" for p, m in errs), mid)
        return msg

    def _skip_line(self, timeout):
        """Discards an over-long message: reads up to the newline."""
        self.buf = b""
        while True:
            r, _, _ = select.select([self.sock], [], [], timeout)
            if not r:
                return
            chunk = self.sock.recv(65536)
            if not chunk:
                raise Closed()
            if b"\n" in chunk:
                self.buf = chunk.split(b"\n", 1)[1]
                return

    def close(self):
        try:
            self.sock.close()
        except OSError:
            pass


def ok(mid, result):
    return dict(v=RPC_VERSION, id=mid, ok=True, result=result)


def error(mid, code, message):
    return dict(v=RPC_VERSION, id=mid, ok=False, error=dict(code=code, message=message))


class RobotClient:
    """The client used in the agent process."""

    def __init__(self, chan, timeout=3600.0, *, stop=None):
        self.chan, self.timeout, self.n = chan, timeout, 0
        self._lock = threading.Lock()
        self._stop = stop

    def _reply(self):
        if self._stop is None:
            return self.chan.recv(self.timeout, RESP)
        # Only the supervisor connection gets a cancellation event. Allow an
        # interrupted batch to leave a blocked handshake or journal note.
        deadline = time.monotonic() + self.timeout if self.timeout is not None else float("inf")
        while not self._stop.is_set():
            try:
                return self.chan.recv(max(0.0, min(0.25, deadline - time.monotonic())), RESP)
            except Timeout:
                if time.monotonic() >= deadline:
                    raise
        self.chan.close()
        raise Closed("Batch interrupted")

    def _rpc(self, **kw):
        # The CLI event reader and the process supervisor can send notes on
        # the same socket. Keep each request and its reply together.
        with self._lock:
            if self._stop is not None and self._stop.is_set():
                self.chan.close()
                raise Closed("Batch interrupted")
            self.n += 1
            self.chan.send(dict(v=RPC_VERSION, id=self.n, **kw))
            try:
                r = self._reply()
            except (Timeout, BadMessage):
                # Discard late replies along with this connection. A following
                # call cannot safely share a stream with an unanswered request.
                self.chan.close()
                raise
            if r["id"] != self.n:
                self.chan.close()
                raise Closed("Unexpected robot reply ID")
        if not r["ok"]:
            return dict(result=dict(ok=False, error=r["error"]["message"]), rpc_error=r["error"]["code"])
        return r["result"]

    def hello(self):
        return self._rpc(op="hello")

    def call(self, tool, args, key=None, paused_s=0.0):
        """key: a string of the caller's choice for this call. Sending a call again with the same key (after a resume) returns the
        result of the finished call instead of doing it twice.
        paused_s: seconds since the last result during which the model service was unavailable or rate-limited (not charged)."""
        if key is not None and len(str(key)) > ROBOT_REQ["keys"]["key"]["max"]:
            raise ValueError("A robot call key must be at most 128 characters")
        extra = ({} if key is None else dict(key=str(key))) | (dict(paused_s=float(paused_s)) if paused_s else {})
        return self._rpc(op="call", tool=tool, args=args, **extra)

    def turn_end(self):
        while True:
            reply = self._rpc(op="turn_end")
            if not reply.get("waiting"):
                return reply

    def acknowledge(self, delivery):
        if not self._rpc(op="turn_ack", data={"delivery": delivery}).get("accepted"):
            raise Closed("Unexpected action delivery receipt")

    def note(self, what, **data):
        """Have the simulation process add a note to the episode's log (only it writes the log)."""
        return self._rpc(op="note", what=what, data=data)

    def bye(self, reason=""):
        try:
            return self._rpc(op="bye", reason=reason[:200])
        except (Closed, Timeout):
            return {}

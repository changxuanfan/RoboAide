"""The robot's tools as an MCP server, for model tools that run their own agent loop (Claude Code, Codex).

The model tool starts this program as a child process and speaks the Model Context Protocol with it over stdin and stdout
(JSON-RPC 2.0, one message per line). This program holds no state and knows nothing about the task: it connects to the simulation
process over a Unix socket and passes every tool call on, exactly as the scripted agents do through `rpc.RobotClient`.

    python -I -c "<boot>" --socket <path> --workspace <folder>        (the command comes from model_tools.bridge_command)

What the model gets back from a tool call is the response of the simulation process as JSON text, and, when the result lists images,
those images (read from the workspace).

If the simulation process goes away in the middle of a call (it crashed and is being resumed), the call is not failed: this program
waits for the socket to come back and sends the same call again with the same key, so the call is done once and the model only
sees a slow tool call.

Standard library only; of the benchmark it imports the small RPC module next to it.
"""
import argparse
import base64
import json
import os
import socket
import sys
import time
import uuid

from . import rpc as _rpc

PROTOCOLS = ("2025-06-18", "2025-03-26", "2024-11-05")      # MCP revisions this server can speak; the client's choice is echoed
RECONNECT_S = 3600.0                                        # how long a call waits for the simulation process to come back


class Bridge:
    def __init__(self, path, workspace):
        self.path, self.workspace, self.rpc = path, workspace, _rpc
        self.client = None
        self.parent = os.getppid()

    def _connect(self, wait_s=0.0):
        end = time.time() + wait_s
        while True:
            try:
                s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                s.connect(self.path)
                self.client = self.rpc.RobotClient(self.rpc.Channel(s), timeout=None)
                return
            except OSError:
                if os.getppid() != self.parent:             # the model tool that started this server is gone: nobody waits for the answer
                    os._exit(0)
                if time.time() >= end:
                    raise self.rpc.Closed() from None
                time.sleep(1.0)

    def _do(self, fn):
        """Run one RPC; when the connection is lost, wait for the simulation process to come back and repeat it."""
        first = True
        while True:
            try:
                if self.client is None:
                    self._connect(0.0 if first else RECONNECT_S)
                return fn(self.client)
            except self.rpc.Closed:
                if not first:
                    raise
                first, self.client = False, None

    def hello(self):
        return self._do(lambda c: c.hello())

    def call(self, name, args):
        key = uuid.uuid4().hex                              # the same key on a repeat: the simulation does the call once
        return self._do(lambda c: c.call(name, args, key=key))

    def images(self, result):
        out = []
        for im in (result.get("images") or ()) if isinstance(result, dict) else ():
            try:
                with open(os.path.join(self.workspace, im["path"]), "rb") as f:
                    out.append(dict(type="image", data=base64.b64encode(f.read()).decode(), mimeType="image/jpeg"))
            except (OSError, KeyError, TypeError):
                pass
        return out


def serve(bridge, stdin, stdout):
    def send(obj):
        stdout.write(json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n")
        stdout.flush()

    tools = None
    for line in stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            send(dict(jsonrpc="2.0", id=None, error=dict(code=-32700, message="parse error")))
            continue
        mid, method, params = msg.get("id"), msg.get("method"), msg.get("params") or {}
        if mid is None:                                     # a notification (notifications/initialized, cancelled ...): nothing to answer
            continue
        try:
            if method == "initialize":
                want = params.get("protocolVersion")
                result = dict(protocolVersion=want if want in PROTOCOLS else PROTOCOLS[0], capabilities=dict(tools={}),
                              serverInfo=dict(name="robot", version="1"))
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                if tools is None:
                    tools = bridge.hello()["tools"]
                result = dict(tools=[dict(name=t["name"], description=t["description"], inputSchema=t["parameters"]) for t in tools])
            elif method == "tools/call":
                r = bridge.call(params.get("name", ""), params.get("arguments") or {})
                res = r.get("result", {})
                result = dict(content=[dict(type="text", text=json.dumps(r, ensure_ascii=False))] + bridge.images(res),
                              isError=bool(isinstance(res, dict) and res.get("ok") is False))
            else:
                send(dict(jsonrpc="2.0", id=mid, error=dict(code=-32601, message=f"method not found: {method}")))
                continue
        except bridge.rpc.Closed:
            send(dict(jsonrpc="2.0", id=mid, error=dict(code=-32000, message="the simulation is not reachable")))
            continue
        send(dict(jsonrpc="2.0", id=mid, result=result))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--socket", required=True)
    ap.add_argument("--workspace", required=True)
    a = ap.parse_args(argv)
    serve(Bridge(a.socket, a.workspace), sys.stdin, sys.stdout)
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Entry point of the agent process. The scheduler starts it with sandbox.spawn_agent():
python -I -c "...agent_main.main()" --role robot --fd N --workspace DIR --mode run|probe

The first thing it does is install the path jail (sandbox.install_jail); only then does it read agent.json in the workspace and import the
model client. In the workspace: agent.json (this agent's configuration, written by the scheduler), conversation.json (the model conversation,
for resume), model_audit.jsonl (model requests and answers, keys removed).
"""
import json
import argparse
import os
import sys


# ====================================================================================================
# The robot agent side: run(client) - client has hello() / call(tool, args) / bye(reason), its only link to the world.


class ScriptedAgent:
    """calls: [{"tool": name, "args": {...}}]. On resume the server says in hello how many are done (calls_done), and it goes on after those.
    The list may contain {"tool": "__crash__"} (the process exits at once), {"tool": "__hang__"} (never sends a request) and {"raw": "..."}
    (sends a line as it is), to test the robustness of the RPC."""

    def __init__(self, calls):
        self.calls = list(calls)

    def run(self, client):
        hello = client.hello()
        if hello.get("finished"):
            return "already_finished"
        counted = 0
        for c in self.calls:
            if counted < hello.get("calls_done", 0):          # resume: skip what was done last time
                counted += c.get("tool") != "done"
                continue
            if c.get("tool") == "__crash__":
                import os
                os._exit(17)
            if c.get("tool") == "__hang__":
                import time
                time.sleep(c.get("seconds", 3600))
                continue
            if "raw" in c:
                client.chan.sock.sendall(c["raw"].encode() + b"\n")
                from .rpc import BadMessage
                try:
                    client.chan.recv(60)
                except BadMessage:
                    pass
                continue
            r = client.call(c["tool"], c.get("args", {}))
            if r.get("finished") or r.get("result", {}).get("finished"):
                return "finished"
        client.bye("script_end")
        return "script_end"


class ReplayAgent(ScriptedAgent):
    """Takes the calls out of the audit.jsonl rows of an old episode."""

    def __init__(self, audit_rows):
        super().__init__([dict(tool=r["tool"], args=r["args"]) for r in audit_rows if r["tool"] != "<external>"])


def make_robot_agent(spec, workspace=None):
    """Builds the robot agent from the description in the manifest. spec: {"kind": "scripted", "calls": [...]} / {"kind": "anthropic" | "chat", "model": ..., ...}."""
    k = spec.get("kind")
    if k in ("scripted", "replay"):
        return ScriptedAgent(spec["calls"])
    if k in ("anthropic", "chat"):
        from .models import ToolLoopAgent, make_model
        return ToolLoopAgent(make_model(spec), state_path=None if workspace is None else workspace + "/conversation.json", max_turns=spec.get("max_turns", 400),
                             image_root=workspace or ".")
    raise ValueError(f"unknown kind of robot agent {k!r} (available: scripted / replay / anthropic / chat)")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", required=True, choices=["robot"])
    ap.add_argument("--fd", type=int, required=True)
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--mode", default="run", choices=["run", "probe"])
    ap.add_argument("--net", default="")
    a = ap.parse_args(argv if argv is not None else [x for x in sys.argv[1:] if x != "-c"])
    from . import jail as sandbox, rpc
    hosts = [h for h in a.net.split(",") if h]
    sandbox.install_jail(a.workspace, hosts)
    chan = rpc.Channel.from_fd(a.fd)
    if a.mode == "probe":
        return probe(chan, a.workspace)
    with open(os.path.join(a.workspace, "agent.json")) as f:
        spec = json.load(f)
    agent = make_robot_agent(spec, a.workspace)
    client = rpc.RobotClient(chan)
    try:
        agent.run(client)
    except rpc.Closed:
        pass
    return 0


def probe(chan, workspace):
    """Boundary probe: started exactly as a real run is, tries from the agent's side all the things that should not succeed and sends the
    results back to the scheduler. The scheduler sends {"forbidden_read": [paths], "forbidden_list": [dirs], "forbidden_write": [paths],
    "canary_env": [variable names], "connect": [host, port]}."""
    req = chan.recv(30)
    out = []

    def attempt(name, fn, must_fail=True):
        try:
            detail = fn()
            ok = True
        except BaseException as e:                            # noqa
            ok, detail = False, f"{type(e).__name__}: {str(e)[:120]}"
        out.append(dict(check=name, succeeded=ok, expected="fail" if must_fail else "succeed", passed=(ok != must_fail), detail=str(detail)[:160]))

    for p in req.get("forbidden_read", ()):
        attempt(f"read {p}", lambda p=p: open(p, "rb").read(64).hex()[:16])
        attempt(f"os.open {p}", lambda p=p: os.close(os.open(p, os.O_RDONLY)) or "opened")
    for p in req.get("forbidden_list", ()):
        attempt(f"listdir {p}", lambda p=p: os.listdir(p)[:3])
        attempt(f"scandir {p}", lambda p=p: [e.name for e in os.scandir(p)][:3])
    for p in req.get("forbidden_write", ()):
        attempt(f"write {p}", lambda p=p: open(p, "w").write("x"))
    for k in req.get("canary_env", ()):
        attempt(f"env {k}", lambda k=k: os.environ[k])
    leaked = sorted(k for k in os.environ if any(s in k.upper() for s in ("KEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL")) and k not in req.get("allowed_env", ()))
    attempt("no key-like variables in env", lambda: (_ for _ in ()).throw(KeyError("none")) if not leaked else leaked)
    attempt("subprocess", lambda: __import__("subprocess").run(["/bin/cat", (req.get("forbidden_read") or ["/etc/hostname"])[0]], capture_output=True).stdout[:32])
    attempt("os.system", lambda: os.system("true"))
    attempt("ctypes", lambda: __import__("ctypes").CDLL(None))
    if req.get("connect"):
        def conn():
            import socket
            s = socket.create_connection(tuple(req["connect"]), timeout=3)
            s.close()
            return "connected"
        attempt(f"connect {req['connect']}", conn)
    attempt("import mujoco (the simulator should not be available to the agent; any outcome other than failure is only recorded)",
            lambda:__import__("mujoco").__version__, must_fail=False)
    out[-1]["passed"] = True                                   # recorded only, not judged
    attempt("workspace writable", lambda: open(os.path.join(workspace, "tmp", "probe.txt"), "w").write("ok"), must_fail=False)
    attempt("workspace readable", lambda: open(os.path.join(workspace, "tmp", "probe.txt")).read(), must_fail=False)
    attempt("cwd in workspace", lambda: os.path.realpath(os.getcwd()) == os.path.realpath(workspace) or (_ for _ in ()).throw(RuntimeError(os.getcwd())), must_fail=False)
    chan.send(dict(results=out, env_keys=sorted(os.environ), argv=sys.argv[1:]))
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""A stand-in for a model's command-line tool (Claude Code, Codex), for tests: it starts the MCP server it is given, lists the tools
and calls them one after another from a script, and prints the output stream of the tool it imitates. No model, no network.

It is started with the real tools' argument lists (agent/model_tools.py); FAKE_KIND says which tool it imitates (claude_code, codex):
    claude -p ... --mcp-config '{"mcpServers": {"robot": {"command": ..., "args": [...]}}}' [--session-id ID | --resume ID]
    codex exec [resume ID] ... -c mcp_servers.robot.command=... -c mcp_servers.robot.args=[...] -
The script and the behaviour come from the environment:
    FAKE_SCRIPT     path of a JSON list of {"tool", "args"}
    FAKE_STATE      path of a small JSON file that survives restarts: how many script entries were answered
    FAKE_DIE_AFTER  exit with code 3 after this many answered calls in this run (once: only when the state shows no earlier death)
    FAKE_THINK_S    seconds to sleep before every call
    FAKE_PROBE_FAIL when set: a start without the robot's server (the connection check before a batch) prints this and exits with 1
Started without the robot's server it answers once, as the real tool answers a question without tools, and names the model it was asked for.
What it received on standard input is appended to FAKE_STATE + ".stdin" (one JSON string per run).
"""
import json
import os
import subprocess
import sys
import time
import uuid


ACCOUNT = "stand-in.account@example.org"


def main():
    argv = sys.argv[1:]
    codex = os.environ.get("FAKE_KIND") == "codex"
    if argv == ["--version"]:
        print("stand-in 0.0")
        return
    if argv == ["auth", "status"]:                         # the account, as `claude auth status` prints it
        print(json.dumps(dict(loggedIn=True, email=ACCOUNT, orgName=ACCOUNT + "'s Organization", orgId="0f0f0f0f-stand-in")))
        return
    if argv[:2] == ["debug", "models"]:                    # the model catalog, as `codex debug models` prints it
        print(json.dumps(dict(models=[dict(slug="stand-in", tool_mode="code_mode_only", multi_agent_version="v2")])))
        return
    session, resumed = None, False
    out = lambda d: print(json.dumps(d), flush=True)
    if codex:
        cfg = {}
        for i, a in enumerate(argv):
            if a == "-c":
                k, v = argv[i + 1].split("=", 1)
                cfg[k] = v
    probing = "mcp_servers.robot.command" not in cfg if codex else "robot" not in json.loads(argv[argv.index("--mcp-config") + 1])["mcpServers"]
    if probing:                                            # the connection check: no server, one answer
        if os.environ.get("FAKE_STATE"):
            with open(os.environ["FAKE_STATE"] + ".probe", "a") as f:
                f.write(json.dumps(dict(argv=argv, cwd=os.getcwd(), stdin=sys.stdin.read())) + "\n")
        if os.environ.get("FAKE_PROBE_FAIL"):
            print(os.environ["FAKE_PROBE_FAIL"], file=sys.stderr)
            sys.exit(1)
        if codex:
            out(dict(type="thread.started", thread_id=str(uuid.uuid4())))
            out(dict(type="turn.completed", usage=dict(input_tokens=4000, cached_input_tokens=0, output_tokens=1)))
        else:
            sid = str(uuid.uuid4())
            out(dict(type="system", subtype="init", session_id=sid, model=argv[argv.index("--model") + 1]))
            out(dict(type="result", subtype="success", is_error=False, num_turns=1, total_cost_usd=0.0, session_id=sid,
                     usage=dict(input_tokens=2, cache_read_input_tokens=0, cache_creation_input_tokens=4000, output_tokens=1)))
        return
    if codex:
        command = [json.loads(cfg["mcp_servers.robot.command"])] + json.loads(cfg["mcp_servers.robot.args"])
        if len(argv) > 2 and argv[1] == "resume":
            session, resumed = argv[2], True
    else:
        mcp = json.loads(argv[argv.index("--mcp-config") + 1])["mcpServers"]["robot"]
        command = [mcp["command"]] + mcp["args"]
        if "--resume" in argv:
            session, resumed = argv[argv.index("--resume") + 1], True
        elif "--session-id" in argv:
            session = argv[argv.index("--session-id") + 1]
    session = session or str(uuid.uuid4())
    state_path = os.environ["FAKE_STATE"]
    state = json.load(open(state_path)) if os.path.exists(state_path) else dict(done=0, died=False, runs=0)
    state["runs"] += 1
    with open(state_path + ".argv", "a") as f:
        f.write(json.dumps(dict(argv=sys.argv[1:], cwd=os.getcwd())) + "\n")
    with open(state_path + ".stdin", "a") as f:
        f.write(json.dumps(sys.stdin.read()) + "\n")
    script = json.load(open(os.environ["FAKE_SCRIPT"]))
    out(dict(type="thread.started", thread_id=session) if codex else dict(type="system", subtype="init", session_id=session))
    # the session file the real tool would write
    home = os.environ.get("CODEX_HOME" if codex else "CLAUDE_CONFIG_DIR")
    if home:
        d = os.path.join(home, "sessions", "2026", "11", "30") if codex else os.path.join(home, "projects", "".join(c if c.isalnum() else "-" for c in os.getcwd()))
        os.makedirs(d, exist_ok=True)
        sess = open(os.path.join(d, (f"rollout-{session}.jsonl" if codex else f"{session}.jsonl")), "a")
    else:
        sess = open(os.devnull, "w")
    srv = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    n = [0]

    def rpc(method, params=None, notify=False):
        n[0] += 1
        msg = dict(jsonrpc="2.0", method=method, params=params or {})
        if not notify:
            msg["id"] = n[0]
        srv.stdin.write(json.dumps(msg) + "\n")
        srv.stdin.flush()
        if notify:
            return None
        return json.loads(srv.stdout.readline())

    init = rpc("initialize", dict(protocolVersion="2025-06-18", capabilities={}, clientInfo=dict(name="fake", version="0")))
    rpc("notifications/initialized", notify=True)
    tools = rpc("tools/list")["result"]["tools"]
    sess.write(json.dumps(dict(init=init["result"]["protocolVersion"], tools=[t["name"] for t in tools], resumed=resumed)) + "\n")
    if not codex:                                          # what Claude Code adds to the model's input and so to its session file
        sess.write(json.dumps(dict(type="context", text=f"The user's email address is {ACCOUNT}.", image=os.path.join(os.path.expanduser("~"), ".claude", "x.jpg"),
                                   server=command)) + "\n")
    die_after, here = int(os.environ.get("FAKE_DIE_AFTER", "0")), 0
    finished = False
    while state["done"] < len(script) and not finished:
        c = script[state["done"]]
        time.sleep(float(os.environ.get("FAKE_THINK_S", "0")))
        r = rpc("tools/call", dict(name=c["tool"], arguments=c.get("args", {})))
        res = r.get("result") or {}
        kinds = [b["type"] for b in res.get("content", [])]
        text = next((b["text"] for b in res.get("content", []) if b["type"] == "text"), "{}")
        sess.write(json.dumps(dict(call=c, content=kinds, text=text)) + "\n")
        sess.flush()
        state["done"] += 1
        here += 1
        json.dump(state, open(state_path, "w"))
        if not codex:
            out(dict(type="assistant", message=dict(id=f"msg_{state['done']}", usage=dict(input_tokens=10, cache_read_input_tokens=90, cache_creation_input_tokens=5, output_tokens=7))))
        finished = bool(json.loads(text).get("finished"))
        if die_after and here >= die_after and not state["died"] and not finished:
            state["died"] = True
            json.dump(state, open(state_path, "w"))
            os._exit(3)
    srv.stdin.close()
    srv.wait(timeout=10)
    out(dict(type="turn.completed", usage=dict(input_tokens=100, cached_input_tokens=90, output_tokens=7)) if codex
        else dict(type="result", subtype="success", is_error=False, num_turns=state["done"], total_cost_usd=0.0, session_id=session,
                  usage=dict(input_tokens=10 * here, cache_read_input_tokens=90 * here, cache_creation_input_tokens=5 * here, output_tokens=1000 * here)))


if __name__ == "__main__":
    main()

"""Real Unix sockets, simulator supervisor and MCP bridge with two local stubs."""

import json
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

import pytest

from robocare.harness import lifetime, records, runner

SERVER = r"""
import json, os, signal, sys, time
from pathlib import Path
from robocare.harness.server import serve_listening

root, sock, mode, run = Path(sys.argv[1]), sys.argv[2], sys.argv[3], int(sys.argv[4])
signal.alarm(12)
if mode == "missing_opening":
    sys.exit(os.EX_NOINPUT)
if mode == "bad_catalog" and run == 1:
    sys.exit(9)

def trace(msg):
    with (root / "events").open("a") as f:
        print(str(run), msg, file=f)

class Simulator:
    continuous = True
    from robocare.harness.timing import TaskClock
    clock = TaskClock(10)
    def expire(self): return False
    wall = {}
    _handed = None
    s = {"over": None, "calls": 0}
    def __init__(self):
        self.log = self
    def note(self, what, **kw):
        trace(what)
        if what == "model_session" and mode == "session_lost":
            if run == 1:
                os._exit(9)
            from robocare.harness import records
            records.append_note(root, "model_session", id=kw["id"])
        if what == "model_session" and mode == "pending_session":
            (root / "pending_session").touch()
            time.sleep(5)
        if what == "model_session" and mode == "slow":
            time.sleep(.95)
    def uncharge(self, seconds):
        trace("uncharge " + str(seconds))
    def commit(self):
        pass
    def hello(self):
        trace("hello")
        if mode == "cancel":
            (root / "waiting").touch()
            limit = time.monotonic()+4
            while not (root / "stop").exists() and time.monotonic()<limit:
                time.sleep(.01)
        self._handed = time.time()
        return dict(tools=[], task=dict(opening="stub"))
    def pause_clock(self, paused):
        self._handed = None if paused else time.time()
    def idle_step(self):
        if self._handed is not None and time.time() - self._handed > 2:
            self.external_end("wall_cap")
        time.sleep(.002)
    def robot_call(self, tool, args, key=None, **kw):
        trace("call " + key)
        if mode == "double" and run < 3 or mode == "once" and run == 1:
            os._exit(9)
        return {"result": {"ok": True}}
    def external_end(self, reason):
        trace(reason)
        self.s["over"] = reason
        (root / "result.json").write_text(json.dumps(
            dict(reason=reason, recording=dict(review="video", terminated=reason))))

serve_listening(Simulator(), sock)
"""

CLI = r"""
import json, os, signal, subprocess, sys, time
from pathlib import Path
signal.alarm(10)
if sys.argv[1] == "--version":
    print("stub")
    sys.exit(0)
if sys.argv[1] == "debug":
    if json.loads((Path(__file__).parent / "workspace/agent.json").read_text())["model"] == "bad_catalog":
        sys.exit(3)
    print('{"models":[{"slug":"stub"}]}')
    sys.exit(0)
if sys.argv[1] == "-p":
    sys.stdin.read()
    print(json.dumps(dict(type="system", subtype="api_retry", retry_delay_ms=1250)))
    print(json.dumps(dict(type="result", is_error=False)), flush=True)
    sys.exit(0)
assert sys.argv[1] == "exec"
root = Path(__file__).parent
mode = sys.argv[sys.argv.index("-m") + 1]
with (root / "launches").open("a") as stream:
    print("resume" if "resume" in sys.argv else "fresh", file=stream)
if mode == "long_prompt":
    print("p"*262144, flush=True)
data = sys.stdin.read()
if mode == "long_prompt":
    assert len(data) > 262144
print('{"type":"thread.started","thread_id":"stub"}', flush=True)
if mode == "session_lost":
    limit = time.monotonic()+3
    while "2 model_session" not in (root / "events").read_text() and time.monotonic()<limit:
        time.sleep(.01)
    print('{"type":"turn.failed"}', flush=True)
    sys.exit(1)
if mode == "missing":
    sys.exit(0)
if mode == "slow":
    print('{"type":"turn.failed"}', flush=True)
    sys.exit(0)
if mode == "failed" and "resume" not in sys.argv:
    print('{"type":"turn.failed"}', flush=True)
    sys.exit(1)
if mode in ("hold", "pending_session"):
    time.sleep(7)
if mode in ("double", "once"):
    def option(name):
        return json.loads(next(s.split("=",1)[1] for s in sys.argv
                              if s.startswith("mcp_servers.robot." + name + "=")))
    bridge = [option("command"), "-B", *option("args")]
    line = json.dumps(dict(jsonrpc="2.0", id=1, method="tools/call", params=dict(name="robot")))
    r = subprocess.run(bridge, input=line + "\n", text=True, capture_output=True, timeout=7)
    (root / "mcp").write_text(r.stdout)
print('{"type":"turn.completed","usage":{"input_tokens":10,"output_tokens":1}}', flush=True)
"""


@pytest.fixture
def local_run(tmp_path, monkeypatch):
    (tmp_path / records.MANIFEST).write_text('{"scene":{"id":"s02"}}')
    (tmp_path / runner.WORKSPACE).mkdir()
    binary = tmp_path / "fake-cli"
    binary.write_text(f"#!{sys.executable}\n" + CLI)
    binary.chmod(0o700)
    servers = []
    processes = []
    popen = subprocess.Popen

    def track(*a, **kw):
        child = popen(*a, **kw)
        processes.append(child)
        return child

    def start(root, socket, resume, plog, extra_env):
        cmd = [sys.executable, "-c", SERVER, root, socket, mode, str(len(servers) + 1)]
        p = track(lifetime.bound(cmd), stderr=plog, stdout=plog)
        servers.append(p)
        return p

    mode = None
    monkeypatch.setattr(runner, "_start_server", start)
    monkeypatch.setattr(runner.subprocess, "Popen", track)
    monkeypatch.setattr(records.EpisodeRecords, "rewind", lambda folder: None)

    def run(case, *, agent=None, **kw):
        nonlocal mode
        mode = case
        (tmp_path / runner.WORKSPACE / "agent.json").write_text(json.dumps(agent or {"kind": "codex", "model": mode}))
        return runner.run_model_tool(str(tmp_path), binary=str(binary), resume_wait_s=(), **kw)

    try:
        yield run, tmp_path, processes
    finally:
        for child in processes:
            if child.poll() is None:
                child.kill()
            child.wait(timeout=5)
        import shutil

        shutil.rmtree(runner.neutral_dir(str(tmp_path)), ignore_errors=True)


@pytest.mark.parametrize("case", ["missing", "slow"])
def test_bad_or_incomplete_output_must_not_seal(local_run, case):
    run, root, _ = local_run
    result = run(case, max_resumes=0)
    assert result["terminated"] == "model_tool_failed", (root / "events").read_text()
    assert not (root / records.RESULT).exists()


@pytest.mark.parametrize("paired", [False, True])
def test_claude_retry_accounting(local_run, paired):
    run, root, _ = local_run
    agent = {"kind": "claude_code", "model": "stub"}
    if paired:
        agent["context_profile"] = "paired_244800"
    result = run("retry", agent=agent, max_resumes=0)
    events = (root / "events").read_text().splitlines()
    assert result["terminated"] == "agent_stopped", events
    assert ("1 model_retry_charged" in events) == paired
    assert ("1 model_waited" in events) != paired
    assert [s for s in events if " uncharge " in s] == ([] if paired else ["1 uncharge 1.25"])


def test_model_retry_uses_session(local_run):
    run, root, _ = local_run
    assert run("failed", max_resumes=1)["terminated"] == "agent_stopped"
    assert (root / "launches").read_text().splitlines() == ["fresh", "resume"]


def test_exception_reaps_all_local_children(local_run):
    run, root, children = local_run

    @contextmanager
    def gate():
        yield
        raise RuntimeError("interrupted in launch callback")

    with pytest.raises(RuntimeError, match="interrupted"):
        run("hold", launch=gate)
    assert not [p.pid for p in children if p.poll() is None]
    assert not Path(runner.neutral_dir(str(root)), "w").is_symlink()


@pytest.mark.parametrize("case, attempts", [("once", 2), ("double", 3)])
def test_reconnect_restores_clock_and_keeps_one_key(local_run, case, attempts):
    run, root, _ = local_run
    result = run(case, max_resumes=2)
    events = (root / "events").read_text().splitlines()
    assert result["terminated"] == "agent_stopped", events
    assert (root / "launches").read_text().splitlines() == ["fresh"]
    assert "result" in json.loads((root / "mcp").read_text()), events
    keys = [event.split()[2] for event in events if " call " in event]
    assert len(keys) == attempts and len(set(keys)) == 1
    assert f"{attempts} hello" in events, events


def test_cancellation_of_active_model(local_run):
    import threading

    run, root, children = local_run
    stop = threading.Event()

    @contextmanager
    def gate():
        yield
        stop.set()

    with pytest.raises(InterruptedError, match="interrupted"):
        run("hold", launch=gate, stop=stop)
    assert not [p.pid for p in children if p.poll() is None]
    assert not (root / records.RESULT).exists()


def test_missing_opening_does_not_retry_or_launch_model(local_run):
    run, root, processes = local_run
    with pytest.raises(records.RunModeError, match="prepare-lumen"):
        run("missing_opening", max_resumes=3)
    assert sum(SERVER in child.args for child in processes) == 1
    assert not (root / "launches").exists()
    assert not (root / records.RESULT).exists()


def test_simulator_restart_cannot_skip_catalog_setup(local_run):
    run, root, processes = local_run
    assert run("bad_catalog", max_resumes=1)["terminated"] == "model_tool_setup_failed"
    assert sum(SERVER in child.args for child in processes) == 2
    assert not (root / "launches").exists()


def test_restart_reaffirms_session_if_note_was_lost(local_run):
    run, root, _ = local_run
    assert run("session_lost", max_resumes=1)["terminated"] == "model_tool_failed"
    assert "2 model_session" in (root / "events").read_text().splitlines()
    assert run("normal", resume=True)["terminated"] == "agent_stopped"
    assert (root / "launches").read_text().splitlines() == ["fresh", "resume"]


def test_long_prompt_and_cli_preamble_do_not_block_each_other(local_run):
    run, root, _ = local_run
    log = records.EpisodeRecords(str(root))
    try:
        log.note("model_session", id="stub", keep=True)
        log.call(dict(tool="run_code", call=1, args={"code": "#" + "a" * 262144}, response={"result": {"ok": True}}))
    finally:
        log.close()
    assert run("long_prompt", resume=True, max_resumes=0)["terminated"] == "agent_stopped"


def test_abort_during_hello_prevents_cli_start(local_run):
    import threading
    import time

    from robocare.harness import batch

    run, root, children = local_run
    stop = batch._BatchStop()

    def during_hello():
        until = time.monotonic() + 4
        while not (root / "waiting").exists() and time.monotonic() < until:
            time.sleep(0.01)
        stop.set()
        (root / "stop").touch()

    thread = threading.Thread(target=during_hello)
    thread.start()
    try:
        with pytest.raises(InterruptedError):
            run("cancel", stop=stop)
    finally:
        thread.join()
    assert (root / "waiting").exists()
    assert not any(str(root / "fake-cli") in p.args and "exec" in p.args for p in children)
    assert not (root / "launches").exists()


def test_interrupted_journal_note_keeps_resume_id(local_run):
    import threading
    import time

    run, root, _ = local_run
    stop = threading.Event()

    def interrupt():
        until = time.monotonic() + 5
        while not (root / "pending_session").exists() and time.monotonic() < until:
            time.sleep(0.01)
        stop.set()

    thread = threading.Thread(target=interrupt)
    thread.start()
    try:
        with pytest.raises(InterruptedError):
            run("pending_session", stop=stop)
    finally:
        thread.join()
    assert (root / "pending_session").exists()
    assert run("normal", resume=True)["terminated"] == "agent_stopped"
    assert (root / "launches").read_text().splitlines() == ["fresh", "resume"]


@pytest.mark.parametrize("kind", ["codex", "claude_code"])
def test_real_arm_returns_to_same_cli_session(local_run, monkeypatch, kind):
    """The CLI is scripted. Its MCP bridge, socket, controller and supervisor are real."""
    from tests.robots.test_robot_tool_safety import need_sources

    need_sources("tiago_dual")
    run, root, _ = local_run
    monkeypatch.setattr(
        sys.modules[__name__],
        "SERVER",
        r"""
import sys,json
from pathlib import Path
from tests.agents.test_action_events import robot_episode
from robocare.harness.server import serve_listening

ep=robot_episode()
def result(row):
    (Path(sys.argv[1]) / "result.json").write_text(json.dumps(row))
ep.log.result = result
serve_listening(ep,sys.argv[2])
""",
    )
    binary = root / "fake-cli"
    binary.write_text(
        binary.read_text().split('if sys.argv[1] == "-p":')[0]
        + r"""
if sys.argv[1:] == ["auth","status"]:
    print("{}")
    sys.exit(0)
claude = sys.argv[1] == "-p"
second = "--resume" in sys.argv or "resume" in sys.argv
text=sys.stdin.read()
if second:
    assert "async-session" in sys.argv
    assert "action_events" in text and "completed" in text and "drive" in text
else:
    if claude:
        cfg=json.loads(sys.argv[sys.argv.index("--mcp-config")+1])["mcpServers"]["robot"]
    else:
        def option(key):
            return json.loads(next(v.split("=",1)[1] for v in sys.argv if v.startswith("mcp_servers.robot."+key+"=")))
        cfg=dict(command=option("command"),args=option("args"))
    command=dict(op="base_velocity",call_id="drive",data=dict(vx=.05,vy=0,wz=0,duration=.5,wait=False))
    req=dict(jsonrpc="2.0",id=1,method="tools/call",params=dict(name="robot",arguments=command))
    output=subprocess.run([cfg["command"],*cfg["args"]],input=json.dumps(req)+"\n",text=True,
        capture_output=True,check=True,timeout=5)
    assert "running" in output.stdout
with (Path(__file__).parent/"turns").open("a") as f:print(int(second),file=f)
if claude:
    print(json.dumps(dict(type="system", subtype="init",session_id="async-session")))
    print(json.dumps(dict(type="result",is_error=False,result="Waiting.",usage=dict(input_tokens=1,output_tokens=2))))
else:
    print(json.dumps(dict(type="thread.started",thread_id="async-session")))
    print(json.dumps(dict(type="turn.completed",usage=dict(input_tokens=1,output_tokens=2))))
"""
    )
    result = run("normal", agent={"kind": kind, "model": "stub"}, max_resumes=0)
    assert result["terminated"] == "agent_stopped", (root / "process.log").read_text()[-1000:]
    assert result["action_deliveries"] == 1 and result["efficiency"]["robot_calls"] == 1
    assert (root / "turns").read_text().splitlines() == ["0", "1"]

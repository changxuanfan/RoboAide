"""Supervision and stream parsing tests without real model software."""

import io
import json
import select
import subprocess
import sys
from unittest.mock import MagicMock, Mock

import pytest

from robocare.harness import lifetime, records, runner
from robocare.harness.agent import jail, model_tools, rpc, tool_server


@pytest.mark.skipif(sys.platform != "linux", reason="Linux process supervision")
@pytest.mark.parametrize("graceful", [True, False])
def test_termination_sends_term_before_kill(tmp_path, graceful):
    marker = tmp_path / "saved"
    child = """
import signal, sys, time
from pathlib import Path

def stop(*_):
    Path(sys.argv[1]).touch()
    sys.exit(0)

signal.signal(signal.SIGTERM, stop if sys.argv[2] == "True" else signal.SIG_IGN)
print("ready", flush=True)
time.sleep(4)
"""
    cmd = lifetime.bound([sys.executable, "-c", child, str(marker), str(graceful)], group=True)
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, start_new_session=True) as process:
        try:
            assert select.select([process.stdout], [], [], 5)[0]
            assert process.stdout.readline() == b"ready\n"
            process.terminate()
            process.wait(timeout=2)
            assert marker.is_file() == graceful
        finally:
            if process.poll() is None:
                process.kill()


def test_simulator_stops_if_agent_launch_fails(tmp_path, monkeypatch):
    (tmp_path / records.MANIFEST).write_text('{"scene":{"id":"s02"}}')
    (tmp_path / runner.WORKSPACE).mkdir()
    (tmp_path / runner.WORKSPACE / "agent.json").write_text('{"kind":"scripted"}')
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(5)"])
    monkeypatch.setattr(runner.subprocess, "Popen", lambda *a, **kw: child)
    monkeypatch.setattr(runner, "boundary_probe", lambda *a: {"passed": True})
    monkeypatch.setattr(jail, "spawn_agent", Mock(side_effect=OSError("launch failed")))
    try:
        with pytest.raises(OSError, match="launch failed"):
            runner.run(str(tmp_path))
        assert child.poll() is not None
    finally:
        if child.poll() is None:
            child.kill()
        child.wait(timeout=3)


def test_probe_launch_failure_restores_environment(tmp_path, monkeypatch):
    import os

    manifest = {"scene": {"id": "s02"}, "task": {"dir": str(tmp_path)}, "isolation": {"mode": "jail"}}
    (tmp_path / records.MANIFEST).write_text(json.dumps(manifest))
    # This test exercises a failed spawn. The TCP listener is unused until
    # after launch and would fail first on a fully offline build host.
    monkeypatch.setattr(runner, "socket", Mock(socket=MagicMock(), socketpair=runner.socket.socketpair))
    monkeypatch.setenv(jail.CANARY_ENV, "original")

    def fail_spawn(*args, **kwargs):
        assert os.environ[jail.CANARY_ENV] != "original"
        raise OSError("launch failed")

    monkeypatch.setattr(jail, "spawn_agent", fail_spawn)
    with pytest.raises(OSError, match="launch failed"):
        runner.boundary_probe(str(tmp_path), manifest)
    assert os.environ.get(jail.CANARY_ENV) == "original"


@pytest.mark.parametrize("adapter", [model_tools.Codex, model_tools.ClaudeCode])
def test_json_noise_does_not_terminate_output_reader(adapter):
    assert adapter({}).parse("[]") is None
    assert adapter({}).parse("null") is None


def test_bad_mcp_request_keeps_following_ping():
    bridge = Mock(rpc=rpc)
    data = [
        [],
        {"id": 1, "method": "tools/call", "params": ["bad"]},
        {"id": 2, "method": "tools/call", "params": {"name": "robot", "arguments": ["bad"]}},
        {"id": 3, "method": "ping"},
    ]
    stream = io.StringIO("\n".join(map(json.dumps, data)) + "\n")
    output = io.StringIO()
    tool_server.serve(bridge, stream, output)
    rows = list(map(json.loads, output.getvalue().splitlines()))
    assert [row["error"]["code"] for row in rows[:3]] == [-32600, -32602, -32602]
    assert rows[3] == {"jsonrpc": "2.0", "id": 3, "result": {}}
    bridge.call.assert_not_called()

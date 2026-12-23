"""Time spent after the final call, and service cleanup without any network access."""

import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from roboaide.harness import episode, records, run_code, runner, server
from roboaide.harness.agent import rpc
from roboaide.harness.run_code import egress_proxy
from tests.test_record_episode import World, task


@pytest.mark.parametrize("continuous", [False, True])
def test_final_model_interval_settled_once(continuous, monkeypatch):
    clock = SimpleNamespace(now=100.0)
    monkeypatch.setattr(
        episode,
        "time",
        SimpleNamespace(time=lambda: clock.now, monotonic=time.monotonic, perf_counter=time.perf_counter),
    )
    ep = episode.Episode(task(), World())
    ep.continuous = continuous
    ep.begin()
    clock.now += 3
    ep.robot_call("wait", {"seconds": 0.1})
    clock.now += 17.25
    ep.uncharge(2.0)
    ep.external_end("agent_stopped")
    assert ep.recording["efficiency"]["model_time_s"] == 18.25
    assert ep.log.mem["call"][-1]["model_s"] == 18.25
    second = episode.Episode(task(), World())
    second.continuous = continuous
    second.begin()
    clock.now += 100
    assert second.fast_forward(ep.log.mem["call"]) == []
    assert second.recording["efficiency"]["model_time_s"] == 18.25


@pytest.mark.parametrize("transport", ["inherited", "listening"])
def test_stepped_idle_wait_respects_wall_cap(transport):
    ep = episode.Episode(task(), World(), budget={"time_s": 1.0, "wall_cap_s": 0.5})
    ep.begin()
    ep.wall["start"] -= 1.0
    if transport == "inherited":
        a, b = socket.socketpair()
        with a, b:
            server.serve(ep, rpc.Channel(a), ep.C)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            server.serve_listening(ep, os.path.join(tmp, "s"))
    assert ep.s["over"] == "wall_cap"


def test_failing_server_stops_proxy_and_closes_log(tmp_path, monkeypatch, capsys):
    children = []

    def inert_popen(cmd, **kw):
        assert "--watch-parent" in cmd and kw["stdin"] == subprocess.PIPE
        p = subprocess.Popen(
            [sys.executable, "-B", "-I", "-c", "import time; print('ready',flush=True); time.sleep(5)"], **kw
        )
        children.append(p)
        return p

    monkeypatch.setattr(run_code, "_local_addrs", lambda: [])
    monkeypatch.setattr(
        run_code,
        "subprocess",
        SimpleNamespace(Popen=inert_popen, PIPE=subprocess.PIPE, TimeoutExpired=subprocess.TimeoutExpired),
    )
    manifest = {"scene": {"id": "s02"}, "agents": {"robot": {"kind": "scripted"}}}
    (tmp_path / records.MANIFEST).write_text(json.dumps(manifest))
    ep = episode.Episode(task(), World(), records.EpisodeRecords(str(tmp_path)))
    ep.start_info = {}
    proxy = run_code.EgressProxy(str(tmp_path))
    monkeypatch.setattr(runner, "build_episode", lambda *a, **kw: ep)

    def fail(current, *a, **kw):
        current._egress = proxy
        proxy.start()
        raise RuntimeError("synthetic backend failure")

    monkeypatch.setattr(server, "serve_listening", fail)
    try:
        assert server.main(["--run-dir", str(tmp_path), "--listen", str(tmp_path / "unused")]) == 2
        assert "synthetic backend failure" in capsys.readouterr().err
        assert children[0].poll() is not None
        assert ep.log.log._f.closed
        ep.b.images.close.assert_called_once()
    finally:
        proxy.stop()
        ep.log.close()


def test_proxy_exits_on_parent_pipe_eof(tmp_path, monkeypatch):
    listener = Mock()
    monkeypatch.setattr(
        egress_proxy,
        "socket",
        SimpleNamespace(socket=lambda *a: listener, AF_INET=2, SOCK_STREAM=1, SOL_SOCKET=1, SO_REUSEADDR=2),
    )
    monkeypatch.setattr(egress_proxy, "select", SimpleNamespace(select=lambda *a: ([sys.stdin], [], [])))
    proxy = egress_proxy.Proxy(12345, tmp_path / "empty.log", [])
    proxy.serve(watch_parent=True)
    listener.accept.assert_not_called()
    listener.close.assert_called_once()
    assert proxy.log.closed

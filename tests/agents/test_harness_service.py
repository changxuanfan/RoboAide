"""Time spent after the final call, and service cleanup without any network access."""

import json
import os
import socket
import tempfile
import time
from types import SimpleNamespace

import pytest

from robocare.harness import episode, records, runner, server
from robocare.harness.agent import rpc
from tests.recordings.test_record_episode import World, task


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
def test_stepped_idle_wait_respects_timeout(transport):
    ep = episode.Episode(task(), World(), timeout_s=0.5)
    ep.begin()
    ep.clock.start -= 1.0
    if transport == "inherited":
        a, b = socket.socketpair()
        with a, b:
            server.serve(ep, rpc.Channel(a), ep.C)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            server.serve_listening(ep, os.path.join(tmp, "s"))
    assert ep.s["over"] == "timeout"


def test_failing_server_closes_log(tmp_path, monkeypatch, capsys):
    manifest = {"scene": {"id": "s02"}, "agents": {"robot": {"kind": "scripted"}}}
    (tmp_path / records.MANIFEST).write_text(json.dumps(manifest))
    ep = episode.Episode(task(), World(), records.EpisodeRecords(str(tmp_path)))
    ep.start_info = {}
    monkeypatch.setattr(runner, "build_episode", lambda *a, **kw: ep)

    def fail(current, *a, **kw):
        raise RuntimeError("synthetic backend failure")

    monkeypatch.setattr(server, "serve_listening", fail)
    try:
        assert server.main(["--run-dir", str(tmp_path), "--listen", str(tmp_path / "unused")]) == 2
        assert "synthetic backend failure" in capsys.readouterr().err
        assert ep.log.log._f.closed
        ep.b.images.close.assert_called_once()
    finally:
        ep.log.close()

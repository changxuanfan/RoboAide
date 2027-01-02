"""Committed calls survive reconnects, interleaving and journal replay."""

import json
import os
import select
import socket
import tempfile
import threading
import time

import pytest

from robocare.harness import records, server
from robocare.harness.agent import rpc
from robocare.harness.episode import Episode
from tests.recordings.test_record_episode import World, task


@pytest.mark.parametrize("storage", ["memory", "journal", "restart"])
def test_interleaved_retry_returns_original_without_advancing(tmp_path, storage):
    manifest = {"scene": {"id": "s02"}}
    (tmp_path / records.MANIFEST).write_text(json.dumps(manifest))
    log = records.EpisodeRecords(None if storage == "memory" else tmp_path)
    ep = Episode(task(), World(), log)
    ep.begin()
    try:
        first = ep.robot_call("wait", {"seconds": 0.2}, key="earlier")
        if storage == "restart":
            log.close()
            records.EpisodeRecords.rewind(tmp_path)
            log = records.EpisodeRecords(tmp_path)
            ep = server.start_episode(Episode(task(), World(), log), manifest, True)
        ep.robot_call("wait", {"seconds": 0.1}, key="other-client")
        retry = ep.robot_call("wait", {"seconds": 0.2}, key="earlier")
        assert retry == first and retry["sim_time"] == 0.2
        retry["result"].clear()
        assert ep.robot_call("wait", {"seconds": 0.2}, key="earlier") == first
        assert ep.s["steps"] == 300 and ep.s["calls"] == 2
    finally:
        log.close()
    rows = log.mem["call"] if storage == "memory" else records.records(tmp_path, "call")
    assert [row["key"] for row in rows] == ["earlier", "other-client"]


def test_missing_indexed_reply_does_not_repeat_action(tmp_path):
    log = records.EpisodeRecords(tmp_path)
    ep = Episode(task(), World(), log)
    ep.begin()
    try:
        ep.robot_call("wait", {"seconds": 0.2}, key="earlier")
        ep.robot_call("wait", {"seconds": 0.1}, key="other-client")
        with (tmp_path / records.LOG).open("r+b") as f:
            f.seek(log._call_offsets["earlier"])
            f.write(b"!")
        with pytest.raises(records.RunModeError, match="committed tool reply"):
            ep.robot_call("wait", {"seconds": 0.2}, key="earlier")
        assert ep.s["calls"] == 2
    finally:
        log.close()


def test_long_call_keys_are_rejected_without_sending_a_truncated_key():
    a, b = socket.socketpair()
    with a, b:
        client = rpc.RobotClient(rpc.Channel(a), timeout=0.2)
        with pytest.raises(ValueError, match="128"):
            client.call("wait", {"seconds": 0.1}, key="x" * 129)
        assert not select.select([b], [], [], 0)[0]


def test_listening_server_drains_complete_lines_already_in_buffer():
    ep = Episode(task(), World())
    ep.begin()
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "s")
        thread = threading.Thread(target=server.serve_listening, args=(ep, path), daemon=True)
        thread.start()
        with socket.socket(socket.AF_UNIX) as sock:
            deadline = time.monotonic() + 3
            while True:
                try:
                    sock.connect(path)
                    break
                except (FileNotFoundError, ConnectionRefusedError):
                    assert time.monotonic() < deadline
                    time.sleep(0.01)
            requests = [dict(v=1, id=i, op="call", tool="wait", args={"seconds": 0.1}, key=str(i)) for i in (1, 2)]
            requests.append(dict(v=1, id=3, op="bye"))
            sock.sendall(b"".join(json.dumps(msg).encode() + b"\n" for msg in requests))
            channel = rpc.Channel(sock)
            assert [channel.recv(2)["id"] for _ in requests] == [1, 2, 3]
        thread.join(3)
        assert not thread.is_alive()
        assert ep.s["steps"] == 200

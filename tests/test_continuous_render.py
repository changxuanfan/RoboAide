import json
import threading
from concurrent.futures import Future
from types import SimpleNamespace

import pytest

from roboaide.harness import records
from roboaide.harness.episode import Episode
from roboaide.render.lumen import Capture, ImageStream
from tests.test_record_episode import World, task
from tools.motion_preview import _encoder
from tools.video_segments import Segments, journal, verify


def test_overlapping_budget_and_idle_boundary(tmp_path):
    manifest = dict(scene=dict(id="s02"), formal=False, clock="continuous")
    (tmp_path / records.MANIFEST).write_text(json.dumps(manifest))
    world = World()
    world.capture = lambda: {}
    ep = Episode(task(), world, records.EpisodeRecords(tmp_path))
    ep.continuous = True
    try:
        ep.begin()
        ep._cp_at -= 301
        ep.idle_step()
        assert ep.s["steps"] == 1
        assert ep.s["calls"] == 0
        cp = records.recovery_point(tmp_path, manifest)
        assert cp["which"] == "latest"
        assert cp["state"]["episode"]["steps"] == 1
        ep.s["model_s"] = 3
        assert ep.used() == 3
        ep.pause_clock(True)
        ep.idle_step()
        assert ep.s["steps"] == 1
    finally:
        ep.log.close()


def test_one_world_for_multiple_views_and_replay(tmp_path):
    world = World()
    ep = Episode(task(), world, records.EpisodeRecords(tmp_path))
    ep.continuous = True
    advanced = threading.Event()
    step = world.step

    def move():
        step()
        if world.t >= .105:
            advanced.set()

    world.step = move

    def freeze(b, requests):
        stamp = b.t
        assert len(requests) == 2

        def render(index):
            assert advanced.wait(3)
            return bytes([index+1])

        return stamp, render

    ep.cameras.images = SimpleNamespace(freeze=freeze, close=lambda: None)
    ep.cameras.fixed["other"] = ep.cameras.fixed["head"]
    try:
        ep.begin()
        for _ in range(7):
            ep.idle_step()
        res = ep.robot_call("look", dict(cameras=["head", "other"]))
        images = res["result"]["images"]
        assert [im["t"] for im in images] == [.007, .007]
        assert images[0]["age_s"] == images[1]["age_s"] >= .098
        assert (tmp_path/"workspace"/images[0]["path"]).read_bytes() == b"\1"
        state = world.state_hash()
    finally:
        ep.log.close()
    rows = list(records.read_log(tmp_path))
    calls = [r for r in rows if r["k"] == "call"]
    assert calls[0]["blocked_steps"] >= 98
    replay = Episode(task(), World())
    replay.continuous = True
    replay.cameras.fixed["other"] = replay.cameras.fixed["head"]
    replay.begin()
    assert replay.fast_forward(calls) == []
    assert replay.b.state_hash() == state


def test_fixed_step_groups_cameras_without_advancing_physics(tmp_path):
    ep = Episode(task(), World(), records.EpisodeRecords(tmp_path))
    groups = []

    def freeze(world, requests):
        groups.append(len(requests))
        return world.t, lambda i: bytes([i+1])

    ep.cameras.images = SimpleNamespace(freeze=freeze, close=lambda: None)
    ep.cameras.fixed["other"] = ep.cameras.fixed["head"]
    try:
        ep.begin()
        result = ep.robot_call("look", dict(cameras=["other", "head"]))
        assert groups == [2]
        assert ep.s["steps"] == 0
        assert [im["camera"] for im in result["result"]["images"]] == ["other", "head"]
    finally:
        ep.log.close()


def test_two_frames_in_flight_one_latest():
    futures = [Future(), Future()]
    both = threading.Event()

    def draw(frame):
        if frame.stamp == 1:
            both.set()
        return futures[frame.stamp]

    stream = ImageStream(draw)
    try:
        for i in range(2):
            assert stream.can_submit.wait(2)
            item = Capture(i, "head", (4, 4), None, {}, {})
            stream.get(item.key, lambda: item)
        assert both.wait(2)
        assert not stream.can_submit.is_set()
        futures[0].set_result(b"first")
        original = stream.latest()
        futures[1].set_result(b"second")
        assert original[1] == b"first"
        assert stream.latest()[1] == b"second"
        assert len(stream.frames) == 1
    finally:
        stream.close()


def test_segment_resume_without_duplicate_or_torn_frames(tmp_path):
    exe = _encoder()
    dest = tmp_path / "video"
    with journal(dest, dict(task="kitchen")) as root:
        movie = Segments(exe, root, (32, 24), 20, 240)
        for i in range(5):
            movie.write(bytes([i*20])*32*24*3)
        movie.commit()
        movie.write(bytes(32*24*3))
        movie.close()
    with journal(dest, dict(task="kitchen")) as root:
        movie = Segments(exe, root, (32, 24), 20, 240)
        assert movie.resume == 5
        for i in range(5, 13):
            movie.write(bytes([i*20])*32*24*3)
        movie.finish(tmp_path/"joined.mp4", 13)
        movie.close()
        verify(exe, tmp_path/"joined.mp4", 13)
        movie.path(0).write_bytes(b"damaged")
        with pytest.raises(ValueError, match="missing video segment"):
            Segments(exe, root, (32, 24), 20, 240)
        movie.cleanup()


def test_live_socket_thinking_pause_and_python(tmp_path, monkeypatch):
    """Exercise the Codex server loop without a network or model."""
    import socket
    import time

    from roboaide.harness import run_code, server
    from roboaide.harness.agent.rpc import Channel, RobotClient

    world = World()
    ep = Episode(task(), world, records.EpisodeRecords(tmp_path))
    ep.continuous = True
    ep.log.result = lambda result: None
    ep.begin()
    ep._handed = None
    ep._egress = SimpleNamespace(stop=lambda: None)
    moving = threading.Event()
    running = threading.Event()
    step = world.step

    def step_once():
        step()
        if running.is_set():
            moving.set()
        time.sleep(.0005)

    def work(*args, **kwargs):
        running.set()
        assert moving.wait(2)
        return dict(ok=True, stdout="ok")

    world.step = step_once
    monkeypatch.setattr(run_code, "run_code_net", work)
    # A pytest directory can exceed the Linux socket address limit.
    monkeypatch.chdir(tmp_path)
    path = "server"
    thread = threading.Thread(target=server.serve_listening, args=(ep, path), daemon=True)
    thread.start()
    sock = socket.socket(socket.AF_UNIX)
    client = RobotClient(Channel(sock), timeout=5)
    try:
        for _ in range(200):
            try:
                sock.connect(path)
                break
            except (FileNotFoundError, ConnectionRefusedError):
                time.sleep(.005)
        ep.wall["start"] = 1.
        client.hello()
        start = ep.wall["start"]
        assert start > 1.
        client.hello()
        assert ep.wall["start"] == start
        time.sleep(.02)
        client.note("model_paused")
        paused = ep.s["steps"]
        assert paused > 0
        time.sleep(.02)
        assert ep.s["steps"] == paused
        client.note("model_running")
        reply = client.call("run_code", {"code": "print('ok')"}, key="test")
        assert reply["result"]["ok"] and ep.s["steps"] > paused
        assert client.call("run_code", {}, key="test") == reply
    finally:
        client.bye()
        thread.join(timeout=3)
        sock.close()
        ep.log.close()
    assert not thread.is_alive()
    assert len([x for x in records.read_log(tmp_path) if x.get("tool") == "run_code" and x["k"] == "call"]) == 1


def test_unbound_channel_fails_loudly():
    from roboaide.render.lumen_scene import Scene
    scene = Scene.__new__(Scene)
    scene.targets = {"led": [{"kind": "alias", "ref": "missing"}]}
    with pytest.raises(ValueError, match="Unbound.*led"):
        scene.channels({"emission:led": 1}, {}, {}, None, None, None)


def test_shallow_fill_keeps_physical_display_channel():
    from roboaide.behaviors.fields import LiquidField
    from roboaide.render.visual_channels import _shape_target

    sink = SimpleNamespace(_bind={"level": "sink.level"})
    state = dict(V=.005, pos=[0, 0, .82], axis=[0, 0, 1], kind="water", pouring=False)
    field = SimpleNamespace(static={"sink": dict(r=.25, h=.14, drain=False)}, s=dict(c={"sink": state}, patches=[]),
                            world=SimpleNamespace(behaviors={"sink": sink}))
    shapes = LiquidField.shapes(field)
    assert 0 < shapes[0]["height"] < .00005
    assert _shape_target("sink", sink, field, shapes)
    assert state["V"] == .005


@pytest.mark.parametrize("reported, expected", [(0, 4.), (60, 4.), (None, 64.)])
def test_idle_snapshot_keeps_retry_in_one_model_wait(tmp_path, monkeypatch, reported, expected):
    import time

    from roboaide.harness import episode
    from tests.test_recording_integrity import live

    clock = SimpleNamespace(now=1000.)
    monkeypatch.setattr(episode, 'time', SimpleNamespace(time=lambda: clock.now,
                        monotonic=lambda: clock.now, perf_counter=time.perf_counter))
    ep = live(tmp_path)
    try:
        ep.budget.update(time_s=600., wall_cap_s=1200.)
        ep.continuous = True
        ep._cp_at = clock.now - 288.
        ep._cp_every = 300.
        for second in (0, 12, 60):
            clock.now = 1000. + second
            if second == reported:
                ep.uncharge(60.)
            ep.idle_step()
        cp = records.recovery_point(tmp_path, records.online_manifest(tmp_path))
        assert cp["which"] == "latest"
        assert cp["state"]["episode"]["model_s"] == (0. if reported == 0 else 12.)
        clock.now = 1064.
        ep.external_end("agent_stopped")
        assert ep.recording["efficiency"]["model_time_s"] == expected
    finally:
        ep.log.close()

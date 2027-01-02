"""Use the real robot controller with a small world and no model services."""

import json
import socket
from concurrent.futures import ThreadPoolExecutor

import mujoco
import pytest

from robocare.harness import lifecycle, records, server
from robocare.harness.agent import models, rpc
from robocare.harness.episode import Episode
from tests.agents.test_api_agent import CHAT, chat_reply
from tests.recordings.test_record_episode import World, task
from tests.robots.test_robot_tool_safety import make_layer


def robot_episode(name="tiago_dual", folder=None):
    layer = make_layer(name, {})
    world = World()
    world.robot, world.model, world.data = layer, layer.m, layer.d
    world.dt, world.t = layer.m.opt.timestep, layer.d.time
    world.info = {"robot": name}

    def step():
        layer.step(world.dt)
        mujoco.mj_step(world.model, world.data)
        world.t = world.data.time

    world.step = step
    spec = task()
    spec.public_payload = lambda: dict(opening="Test scene")
    ep = Episode(spec, world, records.EpisodeRecords(folder))
    ep.begin()
    return ep


def drive(duration=0.6):
    return dict(vx=0.05, vy=0, wz=0, duration=duration)


def issue(ep, op, data, cid=None):
    args = dict(op=op, data=data)
    if cid:
        args["call_id"] = cid
    return ep.robot_call("robot", args)["result"]


@pytest.mark.parametrize("name", ["tiago_dual", "g1", "rby1a"])
def test_invalid_fields_do_not_move_robot(name):
    ep = robot_episode(name)
    assert not ep.robot_call("look", dict(cameras=[]))["result"]["ok"]
    for op in ("state", "camera_info", "capabilities", "job", "depth", "action_batch", "stop"):
        reply = issue(ep, op, {"camerra": "head"})
        assert not reply["ok"] and "camerra" in reply["error"]
    bad = [dict(op="base_velocity", data=drive()), dict(op="gripper", data={}, typo=2)]
    assert not issue(ep, "action_batch", {"actions": bad})["ok"]
    assert not ep.b.robot.actions and ep.s["steps"] == 0
    caps = issue(ep, "capabilities", {})["capabilities"]
    assert json.dumps(caps, ensure_ascii=False, separators=(",", ":")) in ep.manual


def test_wait_deadlines_and_selected_id():
    ep = robot_episode()
    assert issue(ep, "wait_events", {})["reason"] == "idle"
    issue(ep, "base_velocity", dict(**drive(1.4), wait=False), "base")
    issue(ep, "gripper", dict(side="right", opening_m=0.05, force_n=8.0, wait=False), "hand")
    assert "call_ids" in issue(ep, "wait_events", dict(call_id="base"))["error"]
    assert not issue(ep, "wait_events", dict(call_ids=[]))["ok"]
    assert ep.s["steps"] == 0
    for delay, ticks in [(0.0, 0), (0.001, 1), (0.019, 19), (0.021, 21), (0.0015, 2), (0.1, 100), (0.4, 400)]:
        before = ep.s["steps"]
        reply = issue(ep, "wait_events", dict(call_ids=["base"], timeout_s=delay))
        assert reply["timeout"] and ep.s["steps"] - before == ticks
    ready = issue(ep, "wait_events", dict(call_ids=["base", "base"]))
    assert [e["call_id"] for e in ready["events"]] == ["base"]
    assert ep.s["steps"] == 1460
    assert issue(ep, "wait_events", dict(call_ids=["base"]))["events"] == ready["events"]
    assert issue(ep, "job", {"call_id": "hand"})["execution"]["execution_status"] == "completed"
    assert lifecycle.turn_end(ep) == {} and ep.s["steps"] == 1460


@pytest.mark.parametrize("wait", [True, False])
def test_holding_mode_is_stoppable_but_does_not_block(wait):
    ep = robot_episode("rby1a")
    modes = dict(command={"arm_left": {"kind": "gravity_compensation", "on": True}})
    batch = [dict(op="submit", data=modes), dict(op="base_velocity", data=drive(0.7))]
    issue(ep, "action_batch", dict(actions=batch, wait=wait), "batch")
    if not wait:
        notice = lifecycle.turn_end(ep)
        assert notice["events"] == [dict(call_id="batch", execution_status="running", phase="holding")]
        assert lifecycle.acknowledge(ep, notice["delivery"])["accepted"]
    assert lifecycle.turn_end(ep) == {}
    result = issue(ep, "wait_events", {"call_ids": ["batch"]})
    assert result["holding"] == ["batch"] and not result["still_running"]
    assert ep.s["steps"] == 740
    assert issue(ep, "wait_events", {})["reason"] == "idle"
    status = issue(ep, "state", {})["state"]
    assert status["busy"] and not status["pending_actions"] and status["holding_actions"] == ["batch.0"]
    assert issue(ep, "stop", dict(call_id="batch"))["ok"]
    assert not ep.b.robot._active


def test_receipts_survive_replay_and_action_retries(tmp_path):
    ep = robot_episode(folder=str(tmp_path))
    try:
        cmd = dict(**drive(), wait=False)
        for cid in ("a", "b"):
            issue(ep, "base_velocity", cmd, cid)
        notice = lifecycle.turn_end(ep)
        assert notice["events"] == [dict(call_id="a", execution_status="failed", phase="failed")]
        assert lifecycle.turn_end(ep) == notice
        assert not lifecycle.acknowledge(ep, 2)["accepted"]
        for _ in range(2):
            assert lifecycle.acknowledge(ep, 1)["accepted"]
        assert issue(ep, "base_velocity", cmd, "a")["retried"]
        ep.robot_call("wait", dict(seconds=1))
        assert not ep.b.robot._active
        assert lifecycle.turn_end(ep)["events"][0]["call_id"] == "b"
        restored = robot_episode()
        assert not restored.fast_forward(records.records(tmp_path, "call"))
        lifecycle.restore(restored.s, records.records(tmp_path, "note"))
        assert restored.s["turn_waiting"]
        assert lifecycle.turn_end(restored) == lifecycle.turn_end(ep)
        assert lifecycle.acknowledge(restored, 2)["accepted"]
        assert lifecycle.turn_end(restored) == {}
    finally:
        ep.log.close()


@pytest.mark.parametrize("reason", ["completed", "blocked", "unsafe", "timeout"])
def test_terminal_outcome_wins_over_pending_action(reason):
    ep = robot_episode()
    issue(ep, "base_velocity", dict(**drive(), wait=False), "drive")
    if reason == "timeout":
        ep.external_end(reason)
    else:
        ep.robot_call("done", dict(outcome=reason))
    assert lifecycle.turn_end(ep) == {"finished": True}
    assert ep.s["steps"] == 0 and "success" not in ep.recording
    assert ep.recording["agent_outcome"] == (None if reason == "timeout" else reason)
    assert ep.recording["pending_actions"] == ["drive"]


def test_api_turn_delivers_once_over_robot_socket(tmp_path, monkeypatch):
    monkeypatch.setenv("TEST_TOKEN", "fake")
    ep = robot_episode()
    args = dict(op="base_velocity", data=dict(**drive(), wait=False), call_id="abc")
    command = dict(id="move", type="function", function=dict(name="robot", arguments=json.dumps(args)))
    transport = models.FakeTransport([chat_reply("tool_calls", [command]), chat_reply("stop"), chat_reply("stop")])
    agent = models.ToolLoopAgent(models.make_model(CHAT, transport), state_path=str(tmp_path / "state.json"))
    a, b = socket.socketpair()
    with a, b, ThreadPoolExecutor(1) as pool:
        a.settimeout(5)
        future = pool.submit(server.serve, ep, rpc.Channel(a), ep.C)
        assert agent.run(rpc.RobotClient(rpc.Channel(b), timeout=5)) == "model_end_turn"
        future.result(timeout=5)
    last = transport.requests[-1]["body"]["messages"][-1]
    assert json.loads(last["content"])["action_events"][0]["call_id"] == "abc"
    assert ep.recording["action_deliveries"] == 1 and ep.s["calls"] == 1
    assert list(ep.b.robot.actions) == ["abc"]


@pytest.mark.parametrize("ack_committed", [False, True])
def test_api_restart_between_delivery_and_receipt(tmp_path, monkeypatch, ack_committed):
    from robocare.harness.runner import InprocClient

    monkeypatch.setenv("TEST_TOKEN", "fake")
    ep = robot_episode(folder=str(tmp_path))
    path = str(tmp_path / "client.json")
    args = dict(op="base_velocity", data=dict(**drive(), wait=False), call_id="once")
    command = dict(id="move", type="function", function=dict(name="robot", arguments=json.dumps(args)))
    tr = models.FakeTransport([chat_reply("tool_calls", [command]), chat_reply("stop")])

    class Disconnect(InprocClient):
        def acknowledge(self, delivery):
            if ack_committed:
                super().acknowledge(delivery)
            raise rpc.Closed()

    try:
        with pytest.raises(rpc.Closed):
            models.ToolLoopAgent(models.make_model(CHAT, tr), path).run(Disconnect(ep))
        restored = robot_episode()
        assert restored.fast_forward(records.records(tmp_path, "call")) == []
        notes = list(records.records(tmp_path, "note"))
        step = next(n["steps"] for n in notes if n["what"] == "idle_boundary")
        restored.replay_idle(step - restored.s["steps"])
        lifecycle.restore(restored.s, notes)
        tr = models.FakeTransport([chat_reply("stop")])
        assert models.ToolLoopAgent(models.make_model(CHAT, tr), path).run(InprocClient(restored)) == "model_end_turn"
        messages = tr.requests[0]["body"]["messages"]
        assert sum("action_events" in str(m.get("content")) for m in messages) == 1
        assert restored.s["calls"] == restored.s["deliveries"] == 1
        assert list(restored.b.robot.actions) == ["once"]
    finally:
        ep.log.close()


def test_between_turn_wait_replays_before_next_call(tmp_path):
    ep = robot_episode(folder=str(tmp_path))
    try:
        issue(ep, "base_velocity", dict(**drive(), wait=False), "a")
        reply = lifecycle.turn_end(ep)
        assert lifecycle.acknowledge(ep, reply["delivery"])["accepted"]
        ep.robot_call("wait", {"seconds": 0.05})
        restored = robot_episode()
        assert not restored.fast_forward(records.records(tmp_path, "call"))
        lifecycle.restore(restored.s, records.records(tmp_path, "note"))
        assert ep.s["steps"] == restored.s["steps"] > 600
        assert lifecycle.turn_end(restored) == {}
    finally:
        ep.log.close()


def test_expiry_in_the_middle_of_an_event_wait(monkeypatch):
    ep = robot_episode()
    issue(ep, "base_velocity", dict(**drive(), wait=False), "drive")
    monkeypatch.setattr(ep.clock, "expired", lambda: ep.s["steps"] >= 11)
    assert lifecycle.turn_end(ep) == {"finished": True}
    assert ep.s["over"] == "timeout" and ep.s["steps"] == 11
    assert ep.recording["action_deliveries"] == 0

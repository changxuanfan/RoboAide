"""Exercise model adapters, message history and keyed simulation calls without a network."""

import json
from unittest.mock import Mock

import pytest

from robocare.harness import cli, fetch, records, runner, server
from robocare.harness.agent import models
from robocare.harness.episode import Episode
from tests.recordings.test_record_episode import World, task

CHAT = dict(kind="chat", model="local", url="https://example.invalid", api_key_env="TEST_TOKEN")


def chat_reply(reason, calls=()):
    message = dict(role="assistant", content="")
    if calls:
        message["tool_calls"] = calls
    return dict(choices=[dict(finish_reason=reason, message=message)])


def wait(i):
    return dict(id=str(i), type="function", function=dict(name="wait", arguments='{"seconds":0.1}'))


@pytest.mark.parametrize("reverse", [False, True])
def test_script_and_model_exclusive(monkeypatch, reverse):
    launch = Mock()
    monkeypatch.setattr(runner, "run_task", launch)
    script, model = ["--script", "tests/fixtures/turn.json"], ["--robot-model", "local"]
    args = model + script if reverse else script + model
    with pytest.raises(SystemExit):
        cli.main(["run", "dummy", *args])
    launch.assert_not_called()


@pytest.mark.parametrize("matches,code", [(True, 0), (None, 0), (False, 1)])
def test_incompatible_assets_fail_check(monkeypatch, matches, code):
    monkeypatch.setattr(fetch, "run", lambda **kw: [])
    monkeypatch.setattr(cli, "_mobile_structure", lambda *_: matches)
    assert cli.main(["fetch", "--check"]) == code


@pytest.mark.parametrize("calls", [[], [wait(1)], [wait(1), {"function": {}}]])
@pytest.mark.parametrize("reason", ["length", "content_filter"])
def test_incomplete_chat_calls_are_never_dispatched(monkeypatch, calls, reason):
    monkeypatch.setenv("TEST_TOKEN", "fake")
    transport = models.FakeTransport([chat_reply(reason, calls), chat_reply("stop")])
    model = models.make_model(CHAT, transport)
    client = Mock()
    client.hello.return_value = dict(task=dict(opening="test"), tools=[])
    result = models.ToolLoopAgent(model).run(client)
    client.call.assert_not_called()
    assert result == ("model_refusal" if reason == "content_filter" else "model_end_turn")
    assert transport.requests[0]["url"] == CHAT["url"]
    assert not any("tool_calls" in item for item in transport.requests[-1]["body"]["messages"])


@pytest.mark.parametrize("kind", ["chat", "anthropic"])
@pytest.mark.parametrize("bad", [None, [], ["blocked"], "unsafe"])
def test_non_object_input_does_not_become_done(monkeypatch, kind, bad):
    monkeypatch.setenv("TEST_TOKEN", "fake")
    if kind == "chat":
        invalid = dict(id="1", type="function", function=dict(name="done", arguments=json.dumps(bad)))
        replies = [chat_reply("tool_calls", [invalid, wait(2)]), chat_reply("stop")]
    else:
        calls = [
            dict(type="tool_use", id="1", name="done", input=bad),
            dict(type="tool_use", id="2", name="wait", input=dict(seconds=0.1)),
        ]
        replies = [dict(stop_reason="tool_use", content=calls), dict(stop_reason="end_turn", content=[])]
    transport = models.FakeTransport(replies)
    model = models.make_model(dict(CHAT, kind=kind), transport)
    ep = Episode(task(), World())
    ep.begin()
    client = Mock()
    client.hello.return_value = dict(task=dict(opening="test"), tools=[])
    client.call.side_effect = ep.robot_call

    assert models.ToolLoopAgent(model).run(client) == "model_end_turn"
    assert ep.s["over"] is None and ep.s["steps"] == 100
    assert [call.args[0] for call in client.call.call_args_list] == ["wait"]
    messages = transport.requests[-1]["body"]["messages"]
    if kind == "chat":
        results = [msg for msg in messages if msg["role"] == "tool"]
        assert [r["tool_call_id"] for r in results] == ["1", "2"]
    else:
        results = messages[-1]["content"]
        assert [r["tool_use_id"] for r in results] == ["1", "2"]
        assert results[0]["is_error"]
    assert "object" in json.loads(results[0]["content"])["error"]


@pytest.mark.parametrize("committed", [0, 1, 2])
def test_resumed_api_turn_uses_original_replies(tmp_path, monkeypatch, committed):
    monkeypatch.setenv("TEST_TOKEN", "fake")
    path = str(tmp_path / "conversation.json")
    manifest = {"scene": {"id": "s02"}}
    (tmp_path / records.MANIFEST).write_text(json.dumps(manifest))
    ep = Episode(task(), World(), records.EpisodeRecords(tmp_path))
    ep.begin()
    client = Mock()
    client.hello.return_value = dict(task=dict(opening="test"), tools=[], calls_done=0)

    def interrupted(*args, **kw):
        if committed == 0:
            raise ConnectionError
        reply = ep.robot_call(*args, **kw)
        if ep.s["calls"] == committed:
            raise ConnectionError
        return reply

    client.call.side_effect = interrupted
    transport = models.FakeTransport([chat_reply("tool_calls", [wait(1), wait(2)]), chat_reply("stop")])
    try:
        with pytest.raises(ConnectionError):
            models.ToolLoopAgent(models.make_model(CHAT, transport), path).run(client)
    finally:
        ep.log.close()
    records.EpisodeRecords.rewind(tmp_path)
    log = records.EpisodeRecords(tmp_path)
    try:
        fresh = Episode(task(), World(), log)
        fresh.start_info = {}
        recovered = server.start_episode(fresh, manifest, True)
        client.hello.return_value.update(calls_done=committed)
        client.call.side_effect = recovered.robot_call
        models.ToolLoopAgent(models.make_model(CHAT, transport), path).run(client)
        assert recovered.s["steps"] == 200 and recovered.s["calls"] == 2
    finally:
        log.close()
    messages = transport.requests[-1]["body"]["messages"]
    results = [msg for msg in messages if msg["role"] == "tool"]
    assert [msg["tool_call_id"] for msg in results] == ["1", "2"]
    assert [json.loads(msg["content"])["sim_time"] for msg in results] == [0.1, 0.2]


def test_in_process_retries_use_the_same_call_key():
    ep = Episode(task(), World())
    ep.begin()
    client = runner.InprocClient(ep)
    first = client.call("wait", {"seconds": 0.1}, key="same")
    assert client.call("wait", {"seconds": 0.1}, key="same") == first
    assert ep.s["steps"] == 100 and ep.s["calls"] == 1


def test_legacy_pending_turn_never_resubmitted(tmp_path, monkeypatch):
    monkeypatch.setenv("TEST_TOKEN", "fake")
    path = tmp_path / "conversation.json"
    transport = models.FakeTransport([chat_reply("tool_calls", [wait(1)]), chat_reply("stop")])
    old = models.make_model(CHAT, transport)
    old.start("test", [], "go")
    old.complete()
    path.write_text(json.dumps(old.state()))
    client = Mock()
    client.hello.return_value = dict(calls_done=1)
    models.ToolLoopAgent(models.make_model(CHAT, transport), str(path)).run(client)
    client.call.assert_not_called()
    assert not any("tool_calls" in item for item in transport.requests[-1]["body"]["messages"])


def test_failed_conversation_save_preserves_pending_action(tmp_path):
    path = tmp_path / "conversation.json"
    model = Mock()
    model.state.return_value = {"messages": [{"role": "user", "content": "36 °C"}]}
    agent = models.ToolLoopAgent(model, path)
    agent._save(pending=[dict(key="first")])
    model.state.return_value = {"messages": [object()]}
    with pytest.raises(TypeError):
        agent._save()
    assert list(tmp_path.iterdir()) == [path]
    assert json.loads(path.read_text())["pending"] == [dict(key="first")]

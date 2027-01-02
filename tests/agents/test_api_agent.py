"""Exercise model adapters, message history and keyed simulation calls without a network."""

import http.client
import json
import urllib.error
from unittest.mock import MagicMock, Mock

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


@pytest.mark.parametrize(
    "failure",
    [
        urllib.error.URLError("no route"),
        TimeoutError("read timed out"),
        ConnectionResetError("reset"),
        http.client.IncompleteRead(b"{"),
        b"<html>",
    ],
)
def test_broken_connections_are_retried(monkeypatch, failure):
    monkeypatch.setenv("TEST_TOKEN", "fake")
    monkeypatch.setattr("time.sleep", lambda _: None)
    good = json.dumps(chat_reply("stop")).encode()
    outcomes = [failure, failure, good]

    def urlopen(request, timeout):
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        reply = MagicMock(status=200)
        reply.__enter__.return_value = reply
        reply.read.return_value = outcome
        return reply

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    model = models.make_model(CHAT, models.UrllibTransport())
    model.start("", [], "hello")
    assert model.complete()["stop"] == "end"
    assert not outcomes and model.usage["requests"] == 3
    outcomes[:] = [failure] * 4
    with pytest.raises(models.ModelError, match="503"):
        model.complete()


def tool_turn(kind, *calls):
    """One model reply with (name, arguments) calls. Chat sends the arguments as text, and ... leaves them out."""
    if kind == "chat":
        rows = [
            dict(id=str(i), type="function", function=dict(name=n) if a is ... else dict(name=n, arguments=a))
            for i, (n, a) in enumerate(calls, 1)
        ]
        return chat_reply("tool_calls" if rows else "stop", rows)
    rows = [
        dict(type="tool_use", id=str(i), name=n, **({} if a is ... else dict(input=a)))
        for i, (n, a) in enumerate(calls, 1)
    ]
    return dict(stop_reason="tool_use" if rows else "end_turn", content=rows)


def run_turns(monkeypatch, kind, *replies):
    monkeypatch.setenv("TEST_TOKEN", "fake")
    transport = models.FakeTransport(list(replies))
    model = models.make_model(dict(CHAT, kind=kind), transport)
    ep = Episode(task(), World())
    ep.begin()
    client = Mock()
    client.hello.return_value = dict(task=dict(opening="test"), tools=[])
    client.call.side_effect = ep.robot_call
    return models.ToolLoopAgent(model).run(client), ep, transport


@pytest.mark.parametrize("kind", ["chat", "anthropic"])
@pytest.mark.parametrize("bad", [None, [], ["blocked"], "unsafe"])
def test_non_object_input_does_not_become_done(monkeypatch, kind, bad):
    if kind == "chat":
        first = tool_turn(kind, ("done", json.dumps(bad)), ("wait", '{"seconds":0.1}'))
    else:
        first = tool_turn(kind, ("done", bad), ("wait", dict(seconds=0.1)))
    end, ep, transport = run_turns(monkeypatch, kind, first, tool_turn(kind))

    assert end == "model_end_turn"
    assert ep.s["over"] is None and ep.s["steps"] == 100
    # The refused call stays in the log and counts.
    assert [(r["tool"], r["counted"], r["response"]["result"].get("ok")) for r in ep.log.mem["call"]][0] == (
        "done",
        True,
        False,
    )
    assert ep.s["calls"] == 2
    messages = transport.requests[-1]["body"]["messages"]
    if kind == "chat":
        results = [msg for msg in messages if msg["role"] == "tool"]
        assert [r["tool_call_id"] for r in results] == ["1", "2"]
    else:
        results = messages[-1]["content"]
        assert [r["tool_use_id"] for r in results] == ["1", "2"]
        assert results[0]["is_error"]
    assert "JSON object" in json.loads(results[0]["content"])["result"]["error"]


@pytest.mark.parametrize(
    "kind,empty", [("chat", ""), ("chat", ...), ("chat", "{}"), ("anthropic", ...), ("anthropic", {})]
)
def test_empty_arguments_mean_none_and_never_completion(monkeypatch, kind, empty):
    first = tool_turn(kind, ("robot", empty), ("done", empty))
    end, ep, _ = run_turns(monkeypatch, kind, first, tool_turn(kind))
    assert end == "model_end_turn" and ep.s["over"] is None
    robot, done = (row["response"]["result"] for row in ep.log.mem["call"])
    assert robot["ok"] and not done["ok"]
    assert "'outcome' is missing" in done["error"]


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

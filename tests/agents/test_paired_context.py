"""The optional CLI comparison protocol must survive resume and stay out of legacy runs."""

import pytest

from robocare.harness import batch, config
from robocare.harness.agent import model_tools


def make_model(kind, **extra):
    raw = dict(name="case", select={}, models=dict(a=dict(harness=kind, model="test", effort="medium", **extra)))
    return config.validate(raw, ["task"], ["tiago_dual"])["models"]["a"]


@pytest.mark.parametrize("kind", ["codex", "claude_code"])
@pytest.mark.parametrize("resume", [True, False])
def test_paired_commands(kind, resume):
    for paired in [False, True]:
        model = make_model(kind, **({"context_profile": "paired_244800"} if paired else {}))
        tool = model_tools.make(batch._model_spec(model))
        cmd = tool.command("bench", None, "/tmp", "/tmp", session_id="stub", resume=resume)
        if kind == "claude_code":
            assert ("--autocompact" in cmd) == paired
            if paired:
                assert cmd[cmd.index("--autocompact") + 1] == "277800"
            assert cmd[cmd.index("--effort") + 1] == "medium"
        else:
            assert ("model_auto_compact_token_limit=244800" in cmd) == paired
            assert ("model_context_window=272000" in cmd) == paired
            assert ('model_auto_compact_token_limit_scope="total"' in cmd) == paired
            assert 'model_reasoning_effort="medium"' in cmd


def test_paired_identity():
    ep = dict(task="task", model="a", robot="g1", episode=0)
    model = make_model("claude_code", context_profile="paired_244800")
    manifest = dict(
        run_id=config.episode_name(ep),
        task=dict(id="task", hashes=dict(task="id")),
        scene=dict(options=dict(robot="g1")),
        randomization=dict(episode=0),
        agents=dict(robot=batch._model_spec(model)),
    )
    assert batch.matches_episode(manifest, ep, model, "task", "id")
    assert not batch.matches_episode(manifest, ep, make_model("claude_code"), "task", "id")
    with pytest.raises(config.ConfigError):
        make_model("claude_code", context_profile="wrong")

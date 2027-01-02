"""The two operating modes share safety instructions and keep distinct clocks."""

import pytest

from robocare.harness import runner
from robocare.harness.agent import models, prompts


def test_common_instructions_do_not_change_the_clock():
    task = dict(opening="I need help with {manual}.", instruction="Read the label.")
    live, first = models.opening_texts(dict(task=task, tools=[dict(name="robot")]))
    standin, second = models.opening_texts(dict(task=task, tools=[]))
    assert first == second == "Instruction: Read the label."
    for system in (live, standin):
        assert task["opening"] in system
        assert "fresh observations" in system
        assert "unsafe" in system and "blocked" in system
        assert "without a tool call ends the episode" in system
        assert "{operating_mode}" not in system
    assert "world keeps moving" in live and "overhead camera" not in live
    assert "world keeps moving" not in standin and "overhead camera" in standin


def test_template_hash_covers_shared_and_mode_specific_instructions(tmp_path, monkeypatch):
    hashes = []
    for index, (common, live) in enumerate([("a", "b"), ("c", "b"), ("c", "d")]):
        guide = tmp_path / f"{index}.md"
        guide.write_text(f"### system_common\n{common} {{operating_mode}}\n### system\n{live}\n### system_standin\nx")
        monkeypatch.setattr(prompts, "PUBLIC_MD", guide)
        hashes.append((runner._prompt_sha("system"), runner._prompt_sha("system_standin")))
    assert len({live for live, _ in hashes}) == 3
    assert hashes[0][1] != hashes[1][1] == hashes[2][1]


@pytest.mark.parametrize("heading", ["### repeated", "### bad-key", "#### unknown"])
def test_invalid_text_keys_are_rejected(tmp_path, heading):
    file = tmp_path / "public.md"
    file.write_text(f"### repeated\nfirst\n{heading}\nsecond")
    with pytest.raises(ValueError, match="public.md:3"):
        prompts._templates(file)


def test_only_named_fields_are_replaced():
    assert '{"quantity": "body temperature"' in prompts.text("tools/report")
    with pytest.raises(KeyError, match="missing"):
        prompts.text("agent/instruction")
    with pytest.raises(KeyError, match="unexpected"):
        prompts.text("agent/instruction", instruction="hello", answer="hidden")

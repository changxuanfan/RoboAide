"""The asset pack format guard (roboaide.paths.check_pack): a pack whose manifest is not of the format the code reads stops the first
object lookup with both formats in the message; a matching pack, or no pack at all, passes.
    python -m pytest tests/unit/test_pack_format.py"""
import json

import pytest

from roboaide import paths


def _pack(tmp_path, **manifest):
    (tmp_path / "manifest.json").write_text(json.dumps(dict(version="0.2.0", files={}, **manifest)))
    return str(tmp_path)


def test_other_format_fails_with_both(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "ASSETS", _pack(tmp_path))                  # no "format" key: format 1, the 0.2.0 release
    with pytest.raises(RuntimeError, match=f"format 1 .*reads format {paths.PACK_FORMAT}"):
        paths.object_dir("armchair")


def test_matching_format_and_no_pack_pass(tmp_path):
    assert paths.check_pack(_pack(tmp_path, format=paths.PACK_FORMAT)) is None
    assert paths.check_pack(str(tmp_path / "no_pack")) is None

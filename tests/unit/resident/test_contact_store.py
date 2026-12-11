"""A contact-shape part fitted for a new body is stored in the user cache, never in the package's published rows."""
import hashlib
import json
import os
import types

from roboaide.resident import contact_body


def _sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest() if os.path.exists(path) else None


def test_new_body_row_goes_to_user_cache(tmp_path, monkeypatch):
    derived = tmp_path / "resident" / "contact_shapes_bodies.json"
    monkeypatch.setattr(contact_body, "DERIVED", str(derived))
    monkeypatch.setattr(contact_body, "_files", lambda h: ((contact_body.BODIES, "newbody"), (contact_body.BODIES, "newbody")))
    monkeypatch.setattr(contact_body, "_skin_hash", lambda h: "skin-of-newbody")
    published = _sha(contact_body.BODIES)
    human = types.SimpleNamespace(prefix="t_")
    contact_body._store(human, "rest", {"version": contact_body.VERSION, "bones": {}})
    contact_body._store(human, "seated", {"version": contact_body.VERSION, "bones": {}})
    assert _sha(contact_body.BODIES) == published                      # the package's file is untouched
    row = json.load(open(derived))["newbody"]
    assert set(row) >= {"rest", "seated", "body_hash", "prefix"}
    assert contact_body.body_record("newbody")["seated"]["version"] == contact_body.VERSION
    first = next(iter(json.load(open(contact_body.BODIES))))           # a published row is still read
    assert contact_body.body_record(first) is not None

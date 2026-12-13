"""Every name an object.json of the pack gives for a class of roboaide/physics/materials.py is defined there, no room build:

    material        materials.MATERIALS   (an unknown name falls back to DEFAULT without a word: a typo would go unnoticed)
    role            materials.ROLES       (joints and the behaviours that carry a force role)
    limit_class     materials.LIMITS
    contact_class   materials.contact_class: CONTACT, "light" or SPECIAL

A class removed from materials.py while an asset still names it, or a name misspelt in an asset, fails here. Run on the pack the
repository points at (paths.OBJECTS) before a pack is frozen.

    PYTHONPATH=. .venv/bin/python tests/unit/physics/test_pack_references.py
"""
import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
import pytest

from roboaide import paths
from roboaide.physics import materials as MT

DEFINED = dict(material=lambda v: v in MT.MATERIALS, role=lambda v: v in MT.ROLES, limit_class=lambda v: v in MT.LIMITS,
               contact_class=lambda v: v in MT.CONTACT or v in MT.SPECIAL or v == "light")


def references(meta, where=""):
    """(key, name, where) of every class name in one object.json, at any depth."""
    if isinstance(meta, dict):
        for k, v in meta.items():
            if k in DEFINED and isinstance(v, str) and v:
                yield k, v, f"{where}/{k}"
            yield from references(v, f"{where}/{k}")
    elif isinstance(meta, list):
        for i, v in enumerate(meta):
            yield from references(v, f"{where}[{i}]")


def undefined():
    out = []
    files = sorted(glob.glob(os.path.join(paths.OBJECTS, "*", "object.json")))
    for f in files:
        name = os.path.basename(os.path.dirname(f))
        for k, v, where in references(json.load(open(f, encoding="utf-8"))):
            if not DEFINED[k](v):
                out.append(f"{name}{where}: {k} {v!r} is not defined in materials.py")
    return files, out


def test_pack_references():
    files, bad = undefined()
    if not files:
        pytest.skip("no asset pack at " + paths.OBJECTS)
    assert not bad, "\n".join(bad)


def test_finds_references():
    meta = {"bodies": {"lid": {"material": "nope", "joint": {"role": "lid_hinge_x", "limit_class": "limit_thread"}}}}
    got = {(k, v) for k, v, _ in references(meta)}
    assert got == {("material", "nope"), ("role", "lid_hinge_x"), ("limit_class", "limit_thread")}
    assert not DEFINED["material"]("nope") and DEFINED["limit_class"]("limit_thread")


if __name__ == "__main__":
    files, bad = undefined()
    print(f"{len(files)} object.json, {len(bad)} undefined")
    print("\n".join(bad))
    sys.exit(1 if bad else 0)

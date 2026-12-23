"""Collision-only renumbering must preserve every released layout and variant."""
import json
from copy import deepcopy

import pytest
import zstandard

from roboaide.render import rigs, standard
from roboaide.render.lumen_bundle import _identity
from tools.reindex_layouts import _checked, _mapping, _plan, reindex


@pytest.fixture
def pack(tmp_path):
    root = tmp_path / "source"
    visual = root / "visual"
    (visual / "layouts").mkdir(parents=True)
    specs = []
    rows = []
    entries = {}
    state = {"visible:lamp": True}
    for i in range(2):
        skin = {"head_signature": f"face{i}"}
        look = dict(assets=[dict(object="lamp", body="lamp_base", part="base")], skins={"head": skin})
        spec = dict(objects=[dict(name="geom3", v="gv3", f="gf3")], skins=[], look=look, geometry_sha256="fixed")
        specs.append(spec)
        rows.append(dict(id=f"T{i}", robot="standin", ordinal=0, sha256=f"task{i}"))
    primary = standard.layout(specs[0], state)[1]
    keys = [primary, rigs.digest(["other"])]
    variants = {primary: {}}
    for row, spec, key in zip(rows, specs, keys, strict=True):
        recipe = dict(bodies=rigs.bodies(spec), opening=state, variant=rigs.variant_id(spec))
        data = zstandard.ZstdCompressor().compress(json.dumps(recipe).encode())
        (visual / "layouts" / (key + ".json.zst")).write_bytes(data)
        entries[row["id"].lower()] = dict(_identity(row), layout=key)
        variants[primary][rigs.variant_id(spec)] = key
    groups = {rigs.rig_id(specs[0]): keys}
    for name, value in [("index", groups), ("openings", entries), ("variants", variants)]:
        (visual / (name + ".json")).write_text(json.dumps(value))
    rigs.build([(key, spec, state) for key, spec in zip(keys, specs, strict=True)], visual / "rigs.json.zst", root=root)
    for spec in specs:
        spec["objects"][0].update(name="geom7", v="gv7", f="gf7")
    return root, rows, specs, state


def test_reindex_preserves_variants_and_attribution(tmp_path, pack):
    root, rows, specs, state = pack
    plan = _plan(root, rows, {"lamp"})
    assert plan == rows
    out = tmp_path / "candidate" / "visual"
    changes = tmp_path / "changes.json"
    pairs = [_checked(root, row, s, state) for row, s in zip(rows, specs, strict=True)]
    assert reindex(root, out, plan, reversed(pairs), changes=changes) == 2
    mapping = json.loads(changes.read_bytes())
    for row, spec in zip(rows, specs, strict=True):
        old = json.loads((root / "visual/openings.json").read_bytes())[row["id"].lower()]["layout"]
        new = standard.layout_key(spec, state, root=out.parent)
        assert new and new != old
        assert json.loads((out / "openings.json").read_bytes())[row["id"].lower()]["layout"] == new
        src, dst = [f"visual/layouts/{key}.json.zst" for key in (old, new)]
        assert (root / src).read_bytes() == (out.parent / dst).read_bytes()
        assert mapping[src] is None
        assert mapping[dst] == {"from": src}
        assert _checked(out.parent, row, spec, state) in pairs
    with pytest.raises(FileExistsError):
        reindex(root, out, plan, pairs)
    second = tmp_path / "repeat" / "visual"
    assert reindex(out.parent, second, plan, pairs) == 0
    assert (second / "variants.json").read_bytes() == (out / "variants.json").read_bytes()


@pytest.mark.parametrize("change", ["geometry", "object", "appearance", "resident", "sidecar", "state"])
def test_rejects_visible_changes(pack, change):
    root, rows, specs, state = pack
    spec = deepcopy(specs[0])
    if change == "geometry":
        spec["geometry_sha256"] = "new"
    elif change == "object":
        spec["look"]["assets"][0]["body"] = "different"
    elif change == "appearance":
        spec["objects"][0]["material"] = "different"
    elif change == "resident":
        spec["look"]["skins"]["head"]["head_signature"] = "new"
    elif change == "sidecar":
        sidecar = root / "objects/lamp/visual.json"
        sidecar.parent.mkdir(parents=True)
        sidecar.write_text("{}")
    else:
        state = {"visible:lamp": False}
    with pytest.raises(ValueError):
        _checked(root, rows[0], spec, state)


def test_missing_and_conflicting_captures(tmp_path, pack):
    root, rows, specs, state = pack
    out = tmp_path / "candidate"
    with pytest.raises(ValueError, match="No published layout"):
        _plan(root, rows, {"missing"})
    with pytest.raises(ValueError, match="Missing captures"):
        reindex(root, out, rows, [_checked(root, rows[0], specs[0], state)])
    with pytest.raises(ValueError, match="split"):
        reindex(root, out, rows, [("t0", "a"), ("t1", "b")])
    with pytest.raises(ValueError, match="single layout"):
        _mapping({"rig": ["same"]}, {"t0": {"layout": "same"}, "t1": {"layout": "same"}}, {}, rows,
                 [("t0", "a"), ("t1", "b")])
    assert not out.exists()


@pytest.mark.parametrize("separate", [False, True])
def test_refresh_settled_liquid_columns_only(tmp_path, pack, separate):
    root, rows, specs, state = pack
    state["liquid:shapes"] = [
        dict(shape="body", name="cup", center=[0, 0, .1], axis=[0, 0, 1], height=.04),
        dict(shape="stream", name="tap", z=.5),
    ]
    files = {}
    for path in (root / "visual/layouts").iterdir():
        recipe = standard._read(root, path.name.split(".")[0])
        recipe["opening"] = state
        path.write_bytes(zstandard.ZstdCompressor().compress(json.dumps(recipe).encode()))
        files[str(path.relative_to(root))] = dict(licence="CC0", attribution="test")
    (root / "manifest.json").write_text(json.dumps(dict(files=files)))
    updated = deepcopy(state)
    updated["liquid:shapes"][0].update(center=[0, 0, .1001], axis=[-.0001, 0, 1], height=.03999)
    with pytest.raises(ValueError):
        _checked(root, rows[0], specs[0], updated)
    for index, field, value in [(0, "height", 0), (0, "name", "mug"), (0, "center", [1]), (0, "axis", [0, 0, 0]), (1, "z", 0)]:
        bad = deepcopy(updated)
        bad["liquid:shapes"][index][field] = value
        with pytest.raises(ValueError):
            _checked(root, rows[0], specs[0], bad, liquid_columns=True)
    states = [updated, deepcopy(updated)]
    if separate:
        states[1]["liquid:shapes"][0]["center"][2] += .0001
    captures = [_checked(root, r, s, u, liquid_columns=True) for r, s, u in zip(rows, specs, states, strict=True)]
    changes = tmp_path / "changes.json"
    out = tmp_path / "updated"
    assert reindex(root, out / "visual", rows, captures, changes=changes) == 2
    edits = json.loads(changes.read_bytes())
    for spec, updated in zip(specs, states, strict=True):
        key = standard.layout_key(spec, updated, root=out)
        assert standard._read(out, key)["opening"] == updated
        assert edits[f"visual/layouts/{key}.json.zst"] == dict(licence="CC0", attribution="test")

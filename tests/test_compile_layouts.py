"""New release openings can reuse meshes without inheriting stale device or resident state."""

import json
from copy import deepcopy

import pytest

from roboaide.render import rigs, standard
from tools import compile_layouts as compiler


def _row(name):
    return dict(id=name, sha256="task", robot="robot", ordinal=0)


@pytest.fixture
def source(tmp_path):
    root = tmp_path / "source"
    visual = root / "visual"
    (visual / "layouts").mkdir(parents=True)
    state = {"emission:desk": 0}
    light = dict(name="desk", type="POINT", pos=[0, 0, 2], power=4)
    spec = dict(objects=[], skins=[], geometry_sha256="mesh", look=dict(assets=[], lights=[light]))
    recipe = dict(
        bodies=[],
        groups=[],
        opening=state,
        aux={},
        scene=dict(lights=[["desk", "POINT", [], [1, 1, 1], 0, 0.1]], chunks=[], instances={}, materials={}),
        bindings=dict(graph={}, light_parents={}, channels={"desk": [dict(kind="light", ref="desk", watts=4)]}),
        meta={},
    )
    key = standard.layout(spec, state)[1]
    (visual / "index.json").write_text(json.dumps({rigs.rig_id(spec): [key]}))
    (visual / "layouts" / (key + ".json.zst")).write_bytes(compiler._pack(recipe))
    rigs.build([(key, spec, state)], visual / "rigs.json.zst", root=root)
    return root, spec


def test_recompiled_lamp_keeps_source_material_state(tmp_path, source):
    root, spec = source
    start = {"emission:desk": 1}
    target = tmp_path / "target"
    result = compiler.compile_opening(root, _row("S01-01"), spec, start)
    entries = compiler.write_indexes(target / "visual", [result])
    key = standard.layout_key(spec, start, root=target)
    assert key == entries["s01-01"]["layout"]
    assert standard._read(target, key)["opening"] == start
    standard.assemble_layout(target, key, root=target)
    assert json.loads((target / "bindings.json").read_bytes())["initial"] == {"emission:desk": 0}
    spec["geometry_sha256"] = "different"
    with pytest.raises(ValueError, match="geometry"):
        compiler.compile_opening(root, _row("S01-01"), spec, start)


def test_partial_build_and_shared_layout(tmp_path, source):
    root, spec = source
    records = tmp_path / "records"
    state = {"emission:desk": 1}
    for task in ["S01-02", "S01-01"]:
        result = compiler.compile_opening(root, _row(task), spec, state)
        results = compiler._merge(records, [result])
    visual = tmp_path / "pack/visual"
    entries = compiler.write_indexes(visual, results)
    assert entries.keys() == {"s01-01", "s01-02"}
    assert len(list((visual / "layouts").iterdir())) == 1
    results[0]["profile"]["geometry"] = "changed"
    with pytest.raises(ValueError, match="Conflicting rig profiles"):
        compiler.write_indexes(visual, results)
    assert json.loads((visual / "openings.json").read_bytes()) == entries


def test_resident_transfer_requires_matching_live_bindings(tmp_path):
    folder = tmp_path / "visual/layouts"
    folder.mkdir(parents=True)
    recipe = dict(
        meta=dict(actors=[["face", "head"]], materials=dict(slot="skin")),
        groups=[[["visual/resident/a.glb", "head", "face", ["slot"]]]],
        bindings=dict(graph={}, skins=dict(face=0)),
        scene=dict(layers=dict(face=[5, 15]), objects=dict(face=[0]), translucent=[]),
        aux={"heads.npz": "a.npz"},
    )
    donor = deepcopy(recipe)
    donor["groups"][0][0][:2] = ["visual/resident/b.glb", "head~1"]
    donor["aux"]["heads.npz"] = "b.npz"
    key = rigs.digest("donor")
    (folder / (key + ".json.zst")).write_bytes(compiler._pack(donor))
    compiler._resident(tmp_path, recipe, {key: dict(resident="b")}, "b")
    assert recipe == donor
    recipe["bindings"]["skins"]["face"] = 1
    with pytest.raises(ValueError, match="anchor"):
        compiler._resident(tmp_path, recipe, {key: dict(resident="b")}, "b")


def test_variant_keys_and_tables_are_independent_of_capture_order(tmp_path, source):
    root, spec = source
    state = {"emission:desk": 1}
    first = compiler.compile_opening(root, _row("S01-01"), spec, state)
    second = deepcopy(first)
    second["task"] = "s01-02"
    other = deepcopy(spec)
    other["look"]["skins"] = {"head": {"head_signature": "different"}}
    second["tag"] = rigs.variant_id(other)
    second["profile"] = rigs._profile(other)
    destination = tmp_path / "pack/visual"
    entries = compiler.write_indexes(destination, [first, second])
    assert entries["s01-01"]["layout"] != entries["s01-02"]["layout"]
    for key, scene in (("s01-01", spec), ("s01-02", other)):
        assert standard.layout_key(scene, state, root=destination.parent) == entries[key]["layout"]
    original = {p: p.read_bytes() for p in destination.rglob("*") if p.is_file()}
    compiler.write_indexes(destination, [second, first])
    assert original == {p: p.read_bytes() for p in destination.rglob("*") if p.is_file()}


def test_night_preset_preserves_switch_control_and_requires_compatible_backdrop(tmp_path):
    folder = tmp_path / "visual/layouts"
    folder.mkdir(parents=True)
    recipe = dict(
        groups=[[["visual/environment/a.glb", "backdrop", "sky", ["surface"]]]],
        scene=dict(objects=dict(sky=[0]), materials=dict(surface=[[1] * 3, [18] * 3, None])),
        bindings=dict(channels=dict(desk=[dict(kind="light", ref="lamp", watts=4)])),
    )
    donor = deepcopy(recipe)
    donor["groups"][0][0][1] = "backdrop~2"
    key = rigs.digest("night")
    (folder / (key + ".json.zst")).write_bytes(compiler._pack(donor))
    request = dict(environment=dict(backdrop="night"), lights=[])
    profile = dict(lights=[dict(name="lamp"), dict(name="sun")])
    profiles = {key: request}
    state = {"emission:desk": 0}
    result = compiler._lighting(tmp_path, recipe, profiles, profile, request, state)
    assert result["lights"] == [dict(name="lamp")]
    assert request["lights"] == []
    assert recipe["groups"] == donor["groups"]
    recipe["scene"]["objects"]["sky"] = [1]
    with pytest.raises(ValueError, match="backdrop"):
        compiler._lighting(tmp_path, recipe, profiles, profile, request, state)

"""Room edits must not silently select an incompatible release rig."""

import json
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import zstandard

from roboaide.render import rigs, standard


def _load(owner, label):
    return SimpleNamespace(doc={"materials": [{}]}), dict(name=label, primitives=[{"material": 0}])


def _publish(root, spec, state, recipe):
    visual = root / "visual"
    (visual / "layouts").mkdir(parents=True, exist_ok=True)
    for old in (visual / "layouts").glob("*.json.zst"):
        old.unlink()
    key = standard.layout(spec, state)[1]
    (visual / "index.json").write_text(json.dumps({standard.rig_id(spec): [key]}))
    raw = json.dumps(recipe).encode()
    (visual / "layouts" / (key + ".json.zst")).write_bytes(zstandard.ZstdCompressor().compress(raw))
    rigs.build([(key, spec, state)], visual / "rigs.json.zst", root=root)
    return key


@pytest.fixture
def opening(tmp_path):
    rows = [
        dict(body="a_base", object="box", part="base"),
        dict(body="b_base", object="tin", part="base"),
        dict(body="c_base", object="lamp", part="base", states=[dict(values=[0, 1])]),
    ]
    look = dict(
        assets=rows,
        lights=[dict(name="desk", pos=[1, 2, 3], type="POINT", power=4, parent="c_base")],
        targets={"c_led": [dict(body="c_base", object="indicator", kind_hint="emission")]},
        sun=dict(dir=[0, 0, -1], strength=12),
    )
    spec = dict(objects=[], skins=[], look=look, geometry_sha256="a" * 64)
    state = {"image:c_led": "off"}
    matrix = np.eye(4).tolist()
    actors = ["Part00000", "Part00001", "Part00002"]
    channels = {row["body"]: [dict(kind="holder", ref=i)] for i, row in enumerate(rows)}
    channels["c_led"] = [dict(kind="object", ref=actors[2], h=2)]
    channels["desk"] = [dict(kind="light", ref="desk", watts=4)]
    recipe = dict(
        bodies=standard.bodies(spec),
        opening=state,
        aux={},
        groups=[
            [["objects/box/mesh.glb", "base", actors[0], ["box"]]],
            [["objects/lamp/mesh.glb", "base", actors[2], ["lamp"]]],
        ],
        copies={actors[1]: ["objects/tin/mesh.glb", "base", ["tin"]]},
        meta=dict(actors=[[a, a] for a in actors], materials={k: k for k in ("box", "tin", "lamp")}),
        scene=dict(
            instances={actors[1]: actors[0]},
            chunks=["lumen000.glb", "lumen001.glb"],
            objects=dict.fromkeys(actors),
            materials={},
            translucent=[actors[0]],
            lights=[["desk", "POINT", [0] * 9, [1] * 3, 4, 0.12], ["sun", "SUN", [0] * 9, [1] * 3, 12, 0.12]],
        ),
        bindings=dict(
            slots=[[0, 1]],
            graph={actor: ["body", i, matrix, [0, 1] if i == 2 else None, False] for i, actor in enumerate(actors)},
            channels=channels,
            light_parents={"desk": ["body", 2, matrix]},
        ),
    )
    key = _publish(tmp_path, spec, state, recipe)
    assert standard.layout_key(spec, state, root=tmp_path) == key
    return spec, state


def test_room_light_position_color_power_and_sun(tmp_path, opening):
    spec, state = opening
    look = spec["look"]
    look["sun"]["strength"] = 5
    assert standard.layout_key(spec, state, root=tmp_path) is None
    look["lights"][0].update(power=2, pos=[2, 3, 4], color=[0.2, 0.4, 0.7])
    look["lights"].extend(
        [
            dict(name="wall", type="AREA", pos=[1, 2, 3], power=10, size=[0.5, 0.3]),
            dict(name="beam", type="SPOT", pos=[2, 3, 4], power=3, spot=72, blend=0.3),
        ]
    )
    recipe = standard._layout(tmp_path, spec, state)
    lights = {x[0]: x for x in recipe["scene"]["lights"]}
    assert lights["sun"][4] == 5
    assert lights["desk"][3:5] == [[0.2, 0.4, 0.7], 2]
    assert lights["wall"][2][:3] == [100, -200, 300]
    assert lights["wall"][5:] == [0.5, {"height": 0.3}]
    assert lights["beam"][6] == {"spot": 72, "blend": 0.3}
    table = recipe["bindings"]
    assert table["channels"]["desk"][0]["watts"] == 2
    assert np.array_equal(np.array(table["light_parents"]["desk"][2])[:3, 3], [2, 3, 4])
    look["lights"].pop(0)
    recipe = standard._layout(tmp_path, spec, state)
    assert "desk" not in recipe["bindings"]["channels"]
    assert "desk" not in recipe["bindings"]["light_parents"]


def test_target_reuse_removal_and_invalid_slot(tmp_path, opening):
    spec, state = opening
    targets = spec["look"]["targets"]
    targets["renamed"] = targets.pop("c_led")
    recipe = standard._layout(tmp_path, spec, {"image:renamed": "on"})
    assert "c_led" not in recipe["bindings"]["channels"]
    assert recipe["bindings"]["channels"]["renamed"][0]["ref"] == "Part00002"
    assert recipe["opening"] == {}
    with pytest.raises(ValueError, match="no visual target"):
        standard._layout(tmp_path, spec, state)
    targets["renamed"][0]["object"] = "missing"
    with pytest.raises(ValueError, match="No bound visual slot"):
        standard._layout(tmp_path, spec, {})


def test_removing_source_promotes_other_owner_and_remaps_all_indices(tmp_path, opening):
    spec, state = opening
    spec["look"]["assets"].pop(0)
    spec["look"]["assets"].reverse()
    recipe = standard._layout(tmp_path, spec, state)
    scene, table = recipe["scene"], recipe["bindings"]
    assert not scene["instances"] and not scene["translucent"] and not recipe["copies"]
    assert "Part00000" not in scene["objects"] and "Part00000" not in table["graph"]
    assert scene["chunks"] == ["lumen001.glb"]
    assert recipe["groups"][0][-1] == ["objects/tin/mesh.glb", "base", "Part00001", ["tin"]]
    assert table["graph"]["Part00001"][1] == 1
    assert table["channels"]["b_base"][0]["ref"] == 1
    assert table["channels"]["c_led"][0]["h"] == 0
    assert table["light_parents"]["desk"][1] == 0


def test_sidecar_rebinds_existing_part_and_added_prop(tmp_path, opening):
    spec, state = opening
    sidecar = tmp_path / "objects" / "box" / "visual.json"
    sidecar.parent.mkdir(parents=True)
    info = dict(
        meshes=[dict(name="lid", slots=[0])],
        channels={".led": [dict(kind="object", ref=0)]},
        defaults={"visible:.led": False},
    )
    sidecar.write_text(json.dumps({"base": info}))
    assert standard.layout_key(spec, state, root=tmp_path) is None
    spec["look"]["assets"].insert(0, dict(body="first_base", object="box", part="base"))
    recipe = standard._layout(tmp_path, spec, state, load=_load)
    table = recipe["bindings"]
    assert table["defaults"] == {"visible:first.led": False, "visible:a.led": False}
    assert table["channels"]["first.led"][0]["h"] == 0
    assert table["channels"]["a.led"][0]["h"] == 1
    assert table["channels"]["c_led"][0]["h"] == 3
    assert len({r[2] for group in recipe["groups"] for r in group}) == 4


def test_body_swap_replaces_geometry_without_count_change(tmp_path, opening):
    spec, state = opening
    spec["look"]["assets"][1]["object"] = "bowl"
    recipe = standard._layout(tmp_path, spec, state, load=_load)
    assert recipe["groups"][-1][-1][0] == "objects/bowl/mesh.glb"
    assert "Part00001" not in recipe["scene"]["instances"]


@pytest.mark.parametrize(
    "change,error",
    [
        (lambda spec: spec.update(geometry_sha256="b" * 64), "static mesh geometry"),
        (lambda spec: spec["look"].update(daylight=False), "daylight"),
        (lambda spec: spec["look"]["assets"][2]["states"][0].update(values=[0, 2]), "joint selectors"),
        (lambda spec: spec["look"]["assets"][2].update(body="b_base"), "Duplicate visual body"),
        (lambda spec: spec["look"]["assets"][2].update(file="/tmp/wrong.glb"), "Visual source"),
        (lambda spec: spec["look"]["lights"][0].update(parent="bad"), "missing body"),
        (lambda spec: spec["look"]["sun"].update(intensity=0), "Unsupported fields"),
    ],
)
def test_incompatible_edits_are_explicit(tmp_path, opening, change, error):
    spec, state = opening
    change(spec)
    with pytest.raises(ValueError, match=error):
        standard._layout(tmp_path, spec, state)


def test_geometry_digest_ignores_placement_but_detects_vertex_changes(tmp_path):
    import mujoco

    from roboaide.render.export import Exporter

    model = mujoco.MjModel.from_xml_string('<mujoco><worldbody><geom type="box" size="1 1 1"/></worldbody></mujoco>')
    exporter = Exporter(model)

    def geometry():
        exporter.write_static(tmp_path)
        return json.loads((tmp_path / "static.json").read_bytes())["geometry_sha256"]

    before = geometry()
    model.geom_pos[0, 1] = 2
    assert geometry() == before
    model.geom_size[0, 1] = 2
    assert geometry() != before


def test_ambiguous_openings_and_missing_authoring_inputs_refused(tmp_path, opening):
    spec, state = opening
    key = standard.layout_key(spec, state, root=tmp_path)
    records = rigs.index(tmp_path)
    original = standard._layout(tmp_path, spec, state)
    with pytest.raises(ValueError, match="Ambiguous"):
        rigs.select(spec, state, [key, key], records, lambda _: deepcopy(original))
    (tmp_path / "visual/rigs.json.zst").unlink()
    spec["look"]["assets"].reverse()
    with pytest.raises(ValueError, match="Install"):
        standard._layout(tmp_path, spec, state)


def test_same_named_body_slot_survives_inserted_joint_and_reordering(tmp_path, opening):
    spec, state = opening
    folder = tmp_path / "objects/umbrella"
    folder.mkdir(parents=True)
    (folder / "visual.json").write_text(
        json.dumps(
            {
                "shaft": dict(
                    meshes=[dict(name="folded", slots=[0], select=[0, 0]), dict(name="open", slots=[0], select=[0, 1])]
                )
            }
        )
    )
    rows = spec["look"]["assets"]
    rows.reverse()
    rows.insert(0, dict(body="red_shaft", object="umbrella", part="shaft", states=[dict(values=[0, 0.4])]))
    table = standard._layout(tmp_path, spec, state, load=_load)["bindings"]
    assert table["slots"] == [[0, 0.4], [0, 1]]
    assert table["graph"]["Part00002"][3] == [1, 1]
    assert table["graph"]["Part00003"][3] == [0, 0]
    assert table["graph"]["Part00004"][3] == [0, 1]


def test_matching_support_and_resident_follow_bodies_instead_of_slots(tmp_path, opening):
    spec, state = opening
    original = standard._layout(tmp_path, spec, state)
    head = tmp_path / "face.npz"
    head.write_bytes(b"resident-a")
    look = spec["look"]
    look["skins"] = {"person": dict(uv=str(head))}
    look["support_surfaces"] = [dict(index=2, names=["fabric"])]
    _publish(tmp_path, spec, state, original)
    look["assets"].reverse()
    look["support_surfaces"][0]["index"] = 0
    assert standard._layout(tmp_path, spec, state)["bindings"]["light_parents"]["desk"][1] == 0
    look["support_surfaces"][0]["index"] = 1
    with pytest.raises(ValueError, match="support_surfaces"):
        standard._layout(tmp_path, spec, state)
    look["support_surfaces"][0]["index"] = 0
    head.write_bytes(b"resident-b")
    with pytest.raises(ValueError, match="resident"):
        standard._layout(tmp_path, spec, state)


def test_adding_a_cup_keeps_the_original_faucet_variant(tmp_path, opening):
    spec, state = opening
    main = standard._layout(tmp_path, spec, state)
    record = rigs.index(tmp_path)
    key = standard.layout(spec, state)[1]
    other = "b" * 64
    data = dict(record, layouts={key: record["layouts"][key], other: record["layouts"][key]})
    cup = {"shape": "body", "name": "cup"}
    detergent = {"shape": "body", "name": "detergent"}
    flow = {"shape": "stream", "name": "tap"}
    closed = dict(main, opening={"liquid:shapes": [detergent]})
    running = dict(main, opening={"liquid:shapes": [detergent, flow]})
    _, _, chosen = rigs.select(
        spec, {"liquid:shapes": [cup, detergent]}, [other, key], data, {key: closed, other: running}.__getitem__
    )
    assert chosen is closed


def test_inserted_device_requires_the_correct_declared_target(tmp_path, opening):
    spec, state = opening
    folder = tmp_path / "objects/electronics"
    folder.mkdir(parents=True)
    (folder / "object.json").write_text(
        json.dumps(dict(targets={"led": dict(body="base", object="bulb", kind="emission")}))
    )
    (folder / "visual.json").write_text(
        json.dumps(
            {"base": dict(meshes=[dict(name="bulb", slots=[0])], channels={"led": [dict(kind="object", ref=0)]})}
        )
    )
    spec["look"]["assets"].append(dict(body="side_base", object="electronics", part="base"))
    spec["look"]["targets"]["side_led"] = [dict(body="side_base", object="bulb", kind_hint="emission")]
    result = standard._layout(tmp_path, spec, state, load=_load)
    assert result["bindings"]["channels"]["side_led"][0]["h"] == 3
    spec["look"]["targets"]["side_led"][0]["object"] = "nonexistent"
    with pytest.raises(ValueError, match="No bound visual slot"):
        standard._layout(tmp_path, spec, state, load=_load)


def test_authoring_index_is_portable_and_deterministic(tmp_path, opening):
    spec, state = opening
    original = standard._layout(tmp_path, spec, state)
    index = tmp_path / "visual/rigs.json.zst"
    value = index.read_bytes()
    assert _publish(tmp_path, spec, state, original) == standard.layout_key(spec, state, root=tmp_path)
    assert index.read_bytes() == value
    assert str(tmp_path).encode() not in zstandard.ZstdDecompressor().decompress(value)
    index.unlink()
    with pytest.raises(ValueError, match="Install"):
        standard.layout_key(spec, state, root=tmp_path)
    assert standard.layout_key(spec, state, root=tmp_path, authoring=True) == standard.layout(spec, state)[1]


def test_room_placeholders_and_duplicate_sky_portals_do_not_block_new_props(tmp_path, opening):
    spec, state = opening
    recipe = standard._layout(tmp_path, spec, state)
    look = spec["look"]
    look["targets"]["optional_strip"] = []
    look["targets"]["c_led"] = look["targets"]["c_led"][0]
    portal = dict(name="sky_portal", type="AREA", portal=True)
    look["lights"].extend([portal, portal.copy()])
    _publish(tmp_path, spec, state, recipe)
    look["assets"].append(dict(body="first_base", object="cube", part="base"))
    look["targets"]["copy"] = [look["targets"]["c_led"]]
    changed = standard._layout(tmp_path, spec, state, load=_load)
    assert changed["bindings"]["channels"]["copy"] == recipe["bindings"]["channels"]["c_led"]
    assert changed["scene"]["lights"] == recipe["scene"]["lights"]


def test_removing_bulb_or_light_cannot_leave_a_partial_binding(tmp_path, opening):
    spec, state = opening
    recipe = standard._layout(tmp_path, spec, state)
    look = spec["look"]
    look["targets"]["c_led"].append({"light": "desk"})
    recipe["bindings"]["channels"]["c_led"].extend(recipe["bindings"]["channels"]["desk"])
    _publish(tmp_path, spec, state, recipe)
    without_bulb = deepcopy(spec)
    without_bulb["look"]["assets"].pop()
    without_bulb["look"]["lights"][0].pop("parent")
    with pytest.raises(ValueError, match="missing surface"):
        standard._layout(tmp_path, without_bulb, state)
    look["lights"].clear()
    with pytest.raises(ValueError, match="Unknown source"):
        standard._layout(tmp_path, spec, state)


def test_instance_defaults_and_joint_selectors_are_independent(tmp_path, opening):
    spec, state = opening
    folder = tmp_path / "objects/fan"
    folder.mkdir(parents=True)
    (folder / "visual.json").write_text(
        json.dumps(
            dict(
                base=dict(
                    meshes=[dict(name="blade", slots=[0], select=[0, 0])],
                    channels={"": [dict(kind="object", ref=0)]},
                    defaults={"visible:": False},
                )
            )
        )
    )
    for suffix in ("first", "second"):
        spec["look"]["assets"].append(
            dict(body=suffix + "_base", object="fan", part="base", states=[dict(values=[0, 1])])
        )
    table = standard._layout(tmp_path, spec, state, load=_load)["bindings"]
    assert table["defaults"] == {"visible:first": False, "visible:second": False}
    first = table["channels"]["first"][0]["ref"]
    second = table["channels"]["second"][0]["ref"]
    assert table["graph"][first][3] == [1, 0]
    assert table["graph"][second][3] == [2, 0]


def test_metadata_paths_remain_portable_in_a_renamed_staging_directory(tmp_path, monkeypatch):
    from roboaide import paths
    from roboaide.render.object_visuals import read_metadata

    root = tmp_path / "candidate"
    font = root / "library/fonts/digits.ttf"
    font.parent.mkdir(parents=True)
    font.write_bytes(b"font")
    monkeypatch.setattr(paths, "ASSETS", str(root))
    file = tmp_path / "object.json"
    file.write_text("{")
    with pytest.raises(ValueError, match="Invalid object metadata"):
        read_metadata(file)
    file.write_text(
        json.dumps(
            dict(
                bodies={"dial": {"parent": "base", "large_array": [0] * 30}},
                targets={"screen": {"text": {"font": "library/fonts/digits.ttf"}}},
            )
        )
    )
    first = read_metadata(file)
    assert first["bodies"] == {"dial": {"parent": "base"}}
    assert first["targets"]["screen"]["text"]["font"] == str(font)
    first["targets"]["screen"].clear()
    assert rigs._stable(read_metadata(file)["targets"]) == {
        "screen": {"text": {"font": "assets/library/fonts/digits.ttf"}}
    }


def test_shared_tables_keep_lookup_independent_of_opening_order(tmp_path):
    def profile(tag):
        return dict(
            lights=[dict(name="reading", power=1)], targets={}, environment={}, extra={}, panels={}, resident=tag
        )

    def encode(keys):
        profiles = {name: profile(name) for name in keys}
        data = dict(version=1, layouts=profiles, tables=rigs._share(profiles))
        return zstandard.ZstdCompressor().compress(json.dumps(data, sort_keys=True).encode())

    data = encode(["a", "b"])
    assert data == encode(["b", "a"])
    rows = rigs._index(data)["layouts"]
    assert rows["a"]["lights"] is rows["b"]["lights"]
    assert rows["a"] == profile("a") and rows["b"] == profile("b")
    raw = json.loads(zstandard.ZstdDecompressor().decompress(data))
    raw["layouts"]["a"]["lights"] = -1
    with pytest.raises(ValueError, match="Invalid lights reference"):
        rigs._index(zstandard.ZstdCompressor().compress(json.dumps(raw).encode()))

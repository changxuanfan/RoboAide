"""Contracts for standalone and connected rooms and for movable devices."""

import ast
import inspect
import json
from importlib import import_module
from pathlib import Path

import mujoco
import numpy as np
import pytest

from benchmark import objects
from benchmark.home.assembly import prefix_look
from benchmark.home.bindings import prefix_rows
from robocare import paths
from robocare.behaviors import World
from robocare.physics.model import build
from robocare.render.gl_devices import prepare

ROOT = Path(paths.BENCHMARK)
ROOMS = [f"s0{i}" for i in range(1, 7)]


def test_common_scene_contract():
    for key in [*ROOMS, "home"]:
        folder = ROOT / key
        for item in ("assembly.py", "room.py", "adapter.py", "bindings.py", "openings/__init__.py", "data", "tasks"):
            assert (folder / item).exists(), (key, item)
        adapter = import_module(f"benchmark.{key}.adapter")
        assert adapter.SCENE_ID == key
        inspect.signature(adapter.build).bind(scene_state=None, persona=None, options={})
        if key != "home":
            binder = import_module(f"benchmark.{key}.bindings")
            inspect.signature(binder.bind).bind(None, None, {}, {})


def test_no_static_sibling_room_dependencies():
    for package in [*ROOMS, "objects"]:
        for src in (ROOT / package).rglob("*.py"):
            for node in ast.walk(ast.parse(src.read_text())):
                names = []
                if isinstance(node, ast.Import):
                    names = [a.name for a in node.names]
                elif isinstance(node, ast.ImportFrom):
                    names = [node.module or ""]
                    if node.module == "benchmark":
                        names.extend("benchmark." + a.name for a in node.names)
                for name in names:
                    target = name.split(".")[:2]
                    if target[:1] == ["benchmark"] and len(target) > 1 and target[1] in ROOMS:
                        assert target[1] == package, (src, name)


def make_scene(*specs):
    scene = dict(world="", assets="", look=dict(assets=[]))
    objects.place(scene, specs)
    m, d = build(scene)
    rows, frames, fields = objects.bind(scene, ([], {}, {}))
    return scene, World(m, d, rows, frames, fields)


def tick(w, count=1):
    for _ in range(count):
        w.data.time += w.dt
        mujoco.mj_forward(w.model, w.data)
        w.step()


def test_duplicate_and_bad_names_leave_destination_untouched():
    scene = dict(world="", assets="", look=dict(assets=[]))
    with pytest.raises(ValueError, match="Duplicate instance"):
        objects.place(scene, [{"object": "apple"}] * 2)
    for name in ("../unsafe", "s01/moved", "a b"):
        with pytest.raises(ValueError):
            objects.place(scene, [dict(object="apple", name=name)])
    assert scene == dict(world="", assets="", look=dict(assets=[]))
    with pytest.raises(ValueError):
        objects.group([dict(object="apple", room="elsewhere")], ROOMS)


def test_fridges_are_independent_and_display_tracks_body():
    specs = [
        dict(object="fridge_freezer_integrated", name=n, xy=[2 * i, 0], fixed=True) for i, n in enumerate(("a", "b"))
    ]
    scene, w = make_scene(*specs)
    tick(w)
    saved = w.capture_state()
    w.data.joint("b_door_l").qpos[0] = 0.3
    tick(w)
    assert w.behaviors["b"].s["light"] and not w.behaviors["a"].s["light"]
    assert "text:b_display" in w.visual_state
    assert scene["look"]["targets"]["b_display"][0]["body"] == "b_housing"
    mounts = prepare(w.model, "s05", scene["look"]).mounts
    assert any(k == "text:b_display" and i == w.model.body("b_housing").id for k, _, i, *_ in mounts)
    w.restore_state(saved)
    tick(w)
    assert not w.behaviors["b"].s["light"]


def test_home_prefix_preserves_local_pair_and_display():
    scene, w = make_scene(dict(object="microwave_builtin", name="oven", fixed=True))
    look = prefix_look(scene["look"], "s02/", (1, 2))
    assert look["object_displays"]["text:s02/oven_display"][0]["body"] == "s02/oven_housing"
    rows, frames = scene["placed"]
    names = {w.model.joint(i).name for i in range(w.model.njnt)}
    out, _, _ = prefix_rows(rows, frames, {}, names, "s02/")
    oven = next(r for r in out if r["type"] == "MicrowaveOven")
    assert oven["bind"]["display"] == "s02/oven_display"
    assert oven["bind"]["start"] == "s02/oven_start_btn.pressed"


def test_pairing_does_not_depend_on_original_room_or_placement_order():
    _, w = make_scene(
        dict(object="remote_tv", name="remote", pair="panel"),
        dict(object="tv_wall_55", name="near", fixed=True, xy=[1, 0]),
        dict(object="tv_wall_55", name="panel", fixed=True, xy=[2, 0]),
    )
    tick(w, 10)
    button = w.behaviors["remote_power"]._bind["joint"]
    w.data.joint(button).qpos[0] = w.model.joint(button).range[1]
    tick(w, 10)
    assert not w.behaviors["panel"].s["on"]  # Queued on this turn, dispatched on the next.
    tick(w)
    assert w.behaviors["panel"].s["on"] and not w.behaviors["near"].s["on"]


def test_fixed_container_releases_its_own_cap():
    _, w = make_scene(dict(object="water_bottle", name="drink", fixed=True))
    assert w.model.body("drink_bottle").jntnum[0] == 0
    assert w.model.joint("drink_cap_free_free").type[0] == mujoco.mjtJoint.mjJNT_FREE
    assert w.behaviors["drink_cap"]._bind["free_qpos"] == "drink_cap_free_free"


def test_rotated_dispenser_places_sheets_at_slot():
    _, w = make_scene(
        dict(object="tissue_box", name="paper", fixed=True, pose=[1.0, 2.0, 3.0, 0.70710678, 0.70710678, 0.0, 0.0])
    )
    root = w.data.body("paper_box")
    expected = root.xpos + root.xmat.reshape(3, 3)[:, 2] * 0.08
    for i in range(3):
        np.testing.assert_allclose(w.data.body(f"paper_s{i}_sheet").xpos, expected, atol=1e-6)
    assert w.behaviors["paper"]._bind["forces"] == [f"paper_hold{i}" for i in range(3)]


def test_multiple_placements_share_mesh_and_keep_prior_bindings():
    single = dict(object="desk_lamp", name="reading", fixed=True)
    scene, w = make_scene(single)
    objects.place(scene, [dict(single, name="writing", xy=[2, 0])])
    model, data = build(scene)
    assert model.nmesh == w.model.nmesh
    for zone in ("bath", "room"):
        rows, frames, fields = objects.bind(scene, ([], {}, {"light": {"zones": [zone]}}))
        world = World(model, data, rows, frames, fields)
        tick(world)
        assert set(world.fields["light"].lamps) == {"reading", "writing"}


def test_object_metadata_belongs_to_real_assets():
    data = json.loads((ROOT / "objects/data/components.json").read_bytes())
    for key, definition in data.items():
        description = json.loads((Path(paths.OBJECTS) / key / "object.json").read_bytes())
        for kind in ("targets", "screens", "displays"):
            for parts in definition.get(kind, {}).values():
                assert all(part["body"] in description["bodies"] for part in parts), (key, kind)


def test_local_screen_and_mount_are_independent_and_replace_legacy_defaults():
    from types import SimpleNamespace

    from benchmark.objects.surfaces import display_targets, mounts

    local = dict(
        screens={"panel": [dict(body="shell", object="status")]},
        displays={"text:_panel": [dict(body="shell", size=[1, 2])]},
    )
    obj = SimpleNamespace(name="oven_builtin", meta={"portable": local})
    look, targets = {}, {}
    mounts(look, {"one": obj, "two": obj})
    for name in ("one", "two"):
        display_targets(targets, obj, name, portable=True)
    assert set(targets) == {"one_panel", "two_panel"}
    assert targets["two_panel"][0]["body"] == "two_shell"
    first, second = look["object_displays"].values()
    first[0]["size"][0] = 3
    assert second[0]["size"] == local["displays"]["text:_panel"][0]["size"] == [1, 2]
    with pytest.raises(ValueError, match="Duplicate display"):
        mounts(look, {"one": obj})


@pytest.mark.parametrize("receiver", ["ac_split_wall", "ac_tower_round"])
def test_pair_ac_and_remote_in_both_orders(receiver):
    remote = dict(object="remote_ac_wall", name="handset", pair="wall")
    ac = dict(object=receiver, name="wall", fixed=True)
    for sequence in ((remote, ac), (ac, remote)):
        _, w = make_scene(*sequence)
        tick(w, 10)
        assert w.behaviors["handset_lcd"]._bind["source"] == "wall_ac.setpoint_c"
        channel = w.behaviors["wall_ac"].p["channel"]
        assert w.behaviors["handset_remote"].p["channel"] == channel
        if receiver == "ac_tower_round":
            assert w.behaviors["wall_panel"].p["channel"] == channel


def test_disconnected_jug_has_no_invented_cartridge():
    _, w = make_scene(dict(object="filter_jug", name="pitcher"))
    tick(w, 12)
    assert w.behaviors["pitcher"].s["cartridge"] == ""
    assert w.behaviors["pitcher_water"]._bind["opening"] == "pitcher_chamber"


def test_placement_extension_cannot_silently_reuse_a_device():
    scene = dict(world="", assets="", look=dict(assets=[]))
    row = dict(object="desk_lamp", name="work", bindings=[dict(name="{N}", type="Lamp")])
    with pytest.raises(ValueError, match="Duplicate device"):
        objects.place(scene, [row])
    assert not scene["world"]


def test_home_qualifies_references_without_rewriting_protocol_values():
    scene, _ = make_scene(
        dict(object="airpot_pump", name="pot", fixed=True),
        *(
            dict(object="desk_lamp", name=n, fixed=True, xy=[i, 0])
            for i, n in enumerate(("hi", "auto", "off", "room"), 1)
        ),
    )
    rows, frames = scene["placed"]
    rows.append(dict(name="wall", type="BistableRocker", params={"initial": "off"}))
    rows.append(dict(name="pump", type="AirPump", params={"source": "pot_airpot"}))
    out, _, fields = prefix_rows(rows, frames, {"light": {"zones": ["room"]}}, set(), "s02/")
    params = {r["name"]: r["params"] for r in out}
    assert params["s02/pot_airpot_lock"]["on_side"] == "hi"
    assert params["s02/pot_airpot_lock"]["initial"] == "auto"
    assert params["s02/wall"]["initial"] == "off"
    assert params["s02/pump"]["source"] == "s02/pot_airpot"
    assert fields["light"]["zones"] == ["room"]


def test_unpaired_handset_cannot_operate_a_receiver_named_tv():
    _, w = make_scene(
        dict(object="remote_tv", name="spare"), dict(object="tv_wall_55", name="tv", fixed=True, xy=[1, 0])
    )
    tick(w, 10)
    key = w.behaviors["spare_power"]._bind["joint"]
    w.data.joint(key).qpos[0] = w.model.joint(key).range[1]
    tick(w, 11)
    assert w.behaviors["spare"].s["command_count"] == 1
    assert not w.behaviors["tv"].s["on"]


def test_explicit_frame_does_not_require_an_extra_device():
    _, w = make_scene(dict(object="apple", name="fruit", frames=dict(marker=dict(body="body", pos=[0.0, 0.0, 0.1]))))
    assert w.frames["fruit_marker"]["body"] == "fruit_body"
    assert w.frames["fruit_marker"]["pos"] == [0.0, 0.0, 0.1]


@pytest.mark.parametrize("receiver", ["ac_split_wall", "ac_tower_round"])
def test_remote_menu_keys_and_ac_channel_are_independent(receiver):
    _, w = make_scene(
        dict(object="remote_tv", name="handset", pair="wall_ir"),
        dict(object=receiver, name="wall", fixed=True, xy=[1, 0]),
        dict(object="tv_wall_55", name="wall_ir", fixed=True, xy=[2, 0]),
    )
    tick(w, 10)
    assert len(w.behaviors["handset"]._bind["buttons"]) == 25
    for key in ("power", "menu", "ok"):
        joint = w.behaviors["handset_" + key]._bind["joint"]
        w.data.joint(joint).qpos[0] = w.model.joint(joint).range[1]
        tick(w, 11)
        w.data.joint(joint).qpos[0] = 0.0
        tick(w, 11)
    assert w.behaviors["wall_ir"].s["subtitles"]
    assert not w.behaviors["wall_ac"].s["on"]


def test_filter_bypass_preserves_oil_and_attributes():
    _, w = make_scene(dict(object="filter_jug", name="jug", fixed=True))
    liquid = w.fields["liquid"]
    liquid.add("jug_res", 0.1, kind="oil", attrs={"salt": 5})
    tick(w, 50)
    mix, attrs = liquid.contents("jug_water")
    assert set(mix) == {"oil"} and attrs == pytest.approx({"salt": 5})
    assert mix["oil"] + liquid.volume("jug_res") == pytest.approx(0.1)


def test_home_rejects_replacing_an_authored_instance():
    from benchmark.home.assembly import local

    with pytest.raises(ValueError, match="Duplicate instance: trolley"):
        local("s02", objects=[dict(object="apple", name="trolley")])


def test_contact_rules_match_installed_parts():
    from robocare.physics import selfcollide
    from robocare.physics.asset import Asset

    for name, row in selfcollide.table()["assets"].items():
        meta = Asset(name).meta
        pieces = selfcollide.geom_names(meta)
        assert row["signature"] == selfcollide.signature(meta), name
        assert row["n_geoms"] == len(pieces), name
        for a, b, _ in row["pairs"]:
            assert a in pieces and b in pieces, (name, a, b)


@pytest.mark.parametrize("diameter_mm", [0, 4, 8, 14])
def test_reacher_reopens_after_a_full_squeeze(diameter_mm):
    from robocare.physics import selfcollide
    from robocare.physics.asset import Asset

    tool = Asset("reacher_folding")
    body = tool.body_xml(fixed=True, prefix="tool")
    contacts = tool.contact_xml() + selfcollide.contact_xml(tool, "tool", fixed=True, body_xml=body)
    linkage = tool.meta["equality"].replace("{P}", tool.prefix)
    # Zero tests an empty squeeze, where the tips can cross without a workpiece.
    rod = ""
    if diameter_mm:
        rod = f'<geom name="rod" type="cylinder" pos=".841 0 0" size="{diameter_mm / 2000} .025"/>'
    model = mujoco.MjModel.from_xml_string(
        '<mujoco><compiler balanceinertia="true"/><option gravity="0 0 0" timestep=".001"/>'
        f"<asset>{tool.asset_xml}</asset><worldbody>{body}{rod}</worldbody>"
        f"<contact>{contacts}</contact><equality>{linkage}</equality></mujoco>"
    )
    data = mujoco.MjData(model)
    jaws = ("tool_jaw_a", "tool_jaw_b")
    mujoco.mj_step(model, data, nstep=80)
    torque = data.joint("tool_trigger").qfrc_applied
    torque[0] = 0.55
    mujoco.mj_step(model, data, nstep=320)
    if diameter_mm:
        target = model.geom("rod").id
        touching = {model.geom_bodyid[g] for c in data.contact if target in c.geom for g in c.geom}
        assert all(model.body(j).id in touching for j in jaws)
    else:
        for j in jaws:
            assert np.degrees(data.joint(j).qpos[0]) == pytest.approx(tool.meta["grabber"]["jaw_open_deg"], abs=0.5)
    torque[0] = 0.0
    mujoco.mj_step(model, data, nstep=450)
    assert all(abs(data.joint(j).qpos[0]) < np.radians(1) for j in (*jaws, "tool_trigger"))
    assert not data.warning.number.any()

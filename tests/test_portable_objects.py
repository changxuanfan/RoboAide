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
from roboaide import paths
from roboaide.behaviors import World
from roboaide.physics.model import build
from roboaide.render.gl_devices import prepare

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
    specs = [dict(object="fridge_freezer_integrated", name=n, xy=[2*i, 0], fixed=True) for i, n in enumerate(("a", "b"))]
    scene, w = make_scene(*specs)
    tick(w)
    saved = w.capture_state()
    w.data.joint("b_door_l").qpos[0] = .3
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
    _, w = make_scene(dict(object="remote_tv", name="remote", pair="panel"),
                      dict(object="tv_wall_55", name="near", fixed=True, xy=[1, 0]),
                      dict(object="tv_wall_55", name="panel", fixed=True, xy=[2, 0]))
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
    _, w = make_scene(dict(object="tissue_box", name="paper", fixed=True,
                           pose=[1., 2., 3., .70710678, .70710678, 0., 0.]))
    root = w.data.body("paper_box")
    expected = root.xpos + root.xmat.reshape(3, 3)[:, 2] * .08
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
    for name in ("components", "displays"):
        data = json.loads((ROOT / "objects" / "data" / (name + ".json")).read_bytes())
        for key in data:
            assert (Path(paths.OBJECTS) / key / "object.json").is_file()


def test_pair_ac_and_remote_in_both_orders():
    remote = dict(object="remote_ac_wall", name="handset", pair="wall")
    ac = dict(object="ac_split_wall", name="wall", fixed=True)
    for sequence in ((remote, ac), (ac, remote)):
        _, w = make_scene(*sequence)
        tick(w, 10)
        assert w.behaviors["handset_lcd"]._bind["source"] == "wall_ac.setpoint_c"
        assert w.behaviors["handset_remote"].p["channel"] == w.behaviors["wall_ac"].p["channel"]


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

"""Regression cases for user placements and opening scopes."""

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import mujoco
import numpy as np
import pytest
import yaml

from benchmark.home.adapter import Apartment, HomeBackend
from benchmark.scene import check_options, scene_options
from robocare import catalog
from robocare.behaviors import World
from robocare.harness import runner, service, task
from robocare.harness.backend import MujocoBackend, Registry
from robocare.harness.rules import Constants

ROOMS = [f"s0{i}" for i in range(1, 7)]


def custom_task(folder, scene, state, placements, initial):
    """A user task without a registered service or a catalog ID."""
    canary = task.CANARY_PREFIX + "test"
    private = dict(
        meta=dict(
            schema_version=1,
            scene=scene,
            id="local-example",
            title="Local setup",
            split="dev",
            scene_options=dict(robot="standin", images="mujoco", objects=placements),
            **{"class": "general"},
        ),
        role_card=dict(canary=canary, persona="P2", posture=state, goal="Set up the table."),
        initial_state=dict(canary=canary, objects=initial, setup=dict(settle_s=0.002)),
        randomization=dict(canary=canary, base_seed=1, episodes=1),
    )
    public = dict(instruction="Set up the table.", opening="The table is ready.", tool_profile="standard")
    for name, data in (("public", public), ("private", private)):
        (folder / f"{name}.yaml").write_text(yaml.safe_dump(data))
    return task.Task(folder)


@pytest.mark.parametrize("scene", [*ROOMS, "home"])
def test_placement_names_are_local_to_the_task(tmp_path, scene):
    module = task.scene_module(scene)
    state = module.NAMES["scene_states"][0]
    room = "s02" if scene == "home" else scene
    prefix = "s02/" if scene == "home" else ""
    objects = [dict(object="apple", room=room, name=n) for n in ("sample", "support")]
    initial = {prefix + "sample": dict(at=prefix + "support/top")}
    spec = custom_task(tmp_path, scene, state, objects, initial)
    assert spec.calibration is None
    assert prefix + "sample" not in module.NAMES["objects"]
    with pytest.raises(task.TaskError, match="sample"):
        custom_task(tmp_path, scene, state, objects[1:], initial)


@pytest.mark.parametrize("scene", [*ROOMS, "home"])
def test_adapter_rejects_wrong_room_and_image_before_building(scene):
    adapter = task.scene_module(scene)
    with pytest.raises(ValueError, match="room"):
        adapter.build(options=dict(objects=[dict(object="apple", room="elsewhere")]))
    with pytest.raises(ValueError, match="image backend"):
        adapter.build(options=dict(images="bad_render"))


def test_kitchen_names_match_the_opening(tmp_path):
    initial = {"bun_1": dict(at="plate/top")}
    for opening in ("empty", "old_person_table", "old_person_table_rx"):
        with pytest.raises(task.TaskError, match="bun_1"):
            custom_task(tmp_path, "s02", opening, [], initial)
    custom_task(tmp_path, "s02", "breakfast", [], initial)
    custom_task(
        tmp_path, "s02", "old_person_table", [dict(object="apple", name="extra")], {"extra": dict(at="spoon/top")}
    )


def test_resolving_an_empty_opening_does_not_load_other_services(monkeypatch):
    from benchmark.s01 import openings

    monkeypatch.setitem(openings.OPENINGS, "S01-01", service.OpeningSpec())
    monkeypatch.setitem(openings.OPENINGS, "S01-02", service.OpeningSpec(".missing.prepare"))
    monkeypatch.setitem(sys.modules, "benchmark.s01.openings.missing", None)
    assert service.resolve("s01", "S01-01") == service.Opening()
    with pytest.raises(ModuleNotFoundError):
        service.resolve("s01", "S01-02")


def model_with_objects(names):
    xml = "".join(
        f'<body name="{n}_body" pos="{i} 0 1"><freejoint/><geom size=".04"/></body>' for i, n in enumerate(names)
    )
    model = mujoco.MjModel.from_xml_string(f"<mujoco><worldbody>{xml}</worldbody></mujoco>")
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


def test_home_applies_task_settings_and_room_qualified_anchors():
    names = ["s02/fruit", "s03/cup", "s02/dish", "s03/tray", "robot_blocks", "p_apple"]
    m, d = model_with_objects(names)
    sim = Apartment({r: World(m, d, []) for r in ("s01", "s02", "s03", "home")})
    resident = SimpleNamespace(mark_start=Mock())
    b = HomeBackend("home", m, d, sim, resident, Registry(), instance_bodies={n + "_body": n for n in names})
    b.home, b.spawn, b.sleep_on_start = {"people": {}}, None, False
    assert not b.human and not b.robot_bodies
    assert sorted(names) == b.reg.names()["objects"]
    for n in names:
        for suffix in ("", "/center", "/grasp", "/top"):
            assert b.frame(n + suffix) is not None
    b.info["state"] = "h02-01"
    b.step = lambda: mujoco.mj_step(m, d)
    init = dict(time_of_day="night", objects={"s02/fruit": {"at": "s02/dish/top"}}, setup=dict(settle_s=0.002))
    realized = dict(episode=0, seed=148, placements={"s03/cup": "s03/tray/top"})
    b.apply_initial(init, realized, Constants())
    resident.mark_start.assert_called_once_with()
    assert b.episode_seed == 148 and not b.sleep
    for w in sim.rooms.values():
        assert w.fields["clock"].start == 22.5 * 3600
    for obj, support in (("s02/fruit", "s02/dish"), ("s03/cup", "s03/tray")):
        np.testing.assert_allclose(b.pose(obj)[0][:2], b.pose(support)[0][:2])
        assert b.pose(obj)[0][2] > b.pose(support)[0][2]


def test_nursery_openings_move_only_the_actual_cargo():
    names = ["care_cart", "cart_supply", "chest_food_plate", "cart_extra", "chest_food_plate_extra"]
    m, d = model_with_objects(names)
    b = MujocoBackend(
        "s06", m, d, None, None, Registry(), object_names=names[:3], instance_bodies={n + "_body": n for n in names[3:]}
    )
    b.cargo, b.family_key = {"care_cart": names[:2]}, "S06-10"
    spec = task.Task(catalog.ROOT / "s06/tasks/s06-10", metadata_only=True)
    xy = np.array(spec.init["setup"]["cargo"]["care_cart"])
    service.prepare(b, spec.init, {"episode": 0})
    assert list(b.layout_joints()) == [(name + "_body", i) for i, name in enumerate(names[:3])]
    np.testing.assert_allclose([b.pose(name)[0][:2] for name in names], [xy, xy + [1.0, 0.0], [2, 0], [3, 0], [4, 0]])


@pytest.mark.stress
def test_custom_task_uses_declared_objects_without_editing_a_registry(tmp_path):
    objects = [dict(object="apple", name=name, xy=[i, 20], z=0.5) for i, name in enumerate(("robot_toy", "supply"))]
    t = custom_task(tmp_path, "s02", "empty", objects, {"robot_toy": {"at": "supply/top"}})
    b, _ = runner.build_backend(t, runner.realize(t, 0), runner.scene_options(t))
    np.testing.assert_allclose(b.pose("robot_toy")[0][:2], b.pose("supply")[0][:2], atol=0.001)
    assert not b.unstable


def test_time_alias_and_precedence():
    from benchmark.scene import scene_options

    assert scene_options("s01", {"lighting_time": "night"}) == {"time": "night"}
    with pytest.raises(ValueError, match="Conflicting"):
        scene_options("s04", {"lighting_time": "day", "time": "night"})
    for scene in [*ROOMS, "home"]:
        spec = SimpleNamespace(scene=scene, meta={}, init={"time_of_day": "evening"}, constants=Constants())
        assert runner.clock_time_options(spec, {})["time"] == "evening"
        assert runner.clock_time_options(spec, {"time": "day"})["time"] == "day"
        spec.meta["scene_options"] = {"lighting_time": "night"}
        assert runner.scene_options(spec, {"time": "day"})["time"] == "day"
        assert "lighting_time" not in runner.scene_options(spec, {"time": "day"})


@pytest.mark.parametrize(
    "scene,options",
    [
        ("s03", dict(raning=True)),
        ("s05", dict(lights="all_on")),
        ("s01", dict(nursery_service="x")),
        ("home", dict(lite=True)),
    ],
)
def test_unknown_scene_options_are_rejected(scene, options):
    with pytest.raises(ValueError, match=next(iter(options))):
        scene_options(scene, options)


@pytest.mark.parametrize("scene", ["s03", "s05"])
def test_unknown_opening_is_rejected(scene):
    with pytest.raises(ValueError, match="nowhere"):
        task.scene_module(scene).build(scene_state="nowhere")


def test_every_task_uses_known_options():
    tasks = sorted(Path(runner.__file__).parents[2].glob("benchmark/*/tasks/*/private.yaml"))
    assert len(tasks) == 120
    for path in tasks:
        row = task.Task(str(path.parent))
        check_options(row.scene, runner.resident_sleep_options(row, runner.scene_options(row)))

"""Openings, live device outputs and mechanical constraints in video runs."""
import importlib
import sys
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import mujoco
import numpy as np
import pytest
import yaml

from benchmark.common import load_home
from benchmark.home import adapter as home
from benchmark.home import people, practice_guard
from benchmark.objects.bathroom.towel import FlexTowel
from benchmark.objects.lounge import parcel
from benchmark.s04 import adapter as bath
from benchmark.s05 import room as child_room
from benchmark.s06 import adapter as nursery
from roboaide import catalog
from roboaide.behaviors import World
from roboaide.behaviors.library.kitchen_aids import bindings_kitchen_scale
from roboaide.harness import service
from roboaide.harness.backend import MujocoBackend, Registry
from roboaide.harness.rules import Constants
from roboaide.robots import clearance


class SceneHooks(unittest.TestCase):
    def test_registered_openings(self):
        registered = {}
        for row in catalog.requests():
            scene, key = row["scene"], row["id"]
            path = (catalog.ROOT / row["file"]).with_name("private.yaml")
            task = yaml.safe_load(path.read_bytes())
            init = task["initial_state"]
            clearance.require_fixed_pose(key, task["meta"]["scene_options"]["robot_pose"])
            self.assertEqual(init["service"], key)
            opening = service.resolve(scene, key)
            self.assertIsInstance(opening, service.Opening)
            self.assertIsInstance(opening.calibrate_hand, bool)
            for hook in (opening.prepare, opening.begin_capture):
                if hook is not None:
                    self.assertTrue(callable(hook), key)
            registered.setdefault(scene, set()).add(key)
        for scene, expected in registered.items():
            registry = importlib.import_module(f"benchmark.{scene}.openings").OPENINGS
            self.assertEqual(set(registry), expected)

    def test_bath_door_matches_both_rooms(self):
        from benchmark.composition import bath_door_owner

        door, = [o for o in load_home()["openings"] if set(o.get("between", [])) == {"s01", "s04"}]
        self.assertEqual((door["id"], door["kind"]), ("door_s01_s04", "door_hinged"))
        self.assertEqual(bath_door_owner(), ("s04", "door_bath_hinged_af2"))

    def test_child_support_frames_match_the_pose(self):
        for name, (gesture, _, _) in people.CHILD_SUPPORTS.items():
            plan = people.resolve({"child": f"s05/{gesture}@{name}"})
            self.assertEqual(plan["child"], ("s05", gesture, name))
            with self.assertRaises(ValueError):
                people.resolve({"child": f"s05/stand@{name}"})
            with self.assertRaises(ValueError):
                people.resolve({"child": f"s05/{gesture}@floor"})

    def test_fixed_start_rejects_search_and_preserves_state(self):
        for key, pose in (("H03-01", "h02-01"), ("S01-01", "bed_foot"), ("S01-01", [1, 2, np.nan])):
            with self.assertRaises(ValueError):
                clearance.require_fixed_pose(key, pose)
        m = mujoco.MjModel.from_xml_string("""<mujoco><worldbody>
          <body name="robot/base"><freejoint/><geom size=".1"/></body>
          <body name="wall" pos=".26 0 0"><geom size=".1"/></body>
        </worldbody></mujoco>""")
        d = mujoco.MjData(m)
        d.qvel[0] = .25
        before = [v.copy() for v in (m.geom_margin, d.qpos, d.qvel, d.xpos)]
        with self.assertRaisesRegex(ValueError, "S01-01 staged fixed start"):
            clearance.check_fixed(m, d, "S01-01", "staged")
        for old, current in zip(before, (m.geom_margin, d.qpos, d.qvel, d.xpos)):
            np.testing.assert_array_equal(old, current)
        d.qpos[0] = -.08
        clearance.check_fixed(m, d, "S01-01", "settled")

    def test_home_requester_and_robot_start_in_origin_room(self):
        rooms = load_home()["rooms"]
        for key, scene in catalog.services():
            if scene != "home":
                continue
            with self.subTest(key=key):
                state = key.lower()
                path = catalog.ROOT / scene / "tasks" / state / "private.yaml"
                task = yaml.safe_load(path.read_bytes())
                self.assertEqual(task["role_card"]["posture"], state)
                origin = "s" + key[1:3]
                requester = {"s05": "child", "s06": "mother"}.get(origin, "old_person")
                cast = people.resolve(home.CASTS[state])
                self.assertEqual(cast[requester][0], origin)
                if origin == "s06":
                    self.assertEqual({who for who, _, _ in people._s06_specs(cast)}, set(cast))
                if origin == "s04":
                    self.assertIn(cast[requester][1], bath.NAMES["scene_states"])
                place = task["meta"]["scene_options"]["robot_pose"]
                x, y, _ = home.PLACES[place]
                interior = np.array(rooms[origin]["interior"]).reshape(-1, 2, 2)
                self.assertTrue(any(x0 < x < x1 and y0 < y < y1 for (x0, y0), (x1, y1) in interior))

    def test_visible_instrument_follows_live_readings(self):
        model = mujoco.MjModel.from_xml_string("""<mujoco><worldbody>
          <body><joint name="kitchen_scale_dial_pointer"/><geom size=".01"/></body>
          <body pos="0 0 1"><joint name="kitchen_scale_dial_dial"/><geom size=".01"/></body>
        </worldbody></mujoco>""")
        data = mujoco.MjData(model)
        world = World(model, data, bindings_kitchen_scale())
        reading = world.behaviors["kitchen_scale"].s
        for degrees, grams, overload in ((90., 0., False), (180., 500., False), (450., 2000., True)):
            data.qpos[:] = np.radians([degrees, 90.])
            world.advance(8)
            self.assertAlmostEqual(reading["grams"], grams)
            self.assertEqual(reading["overload"], overload)
            self.assertEqual(world.visual_state["value:kitchen_scale_dial_needle"], degrees - 90.)

    def test_tableware_settles_live_then_uses_robot_layout(self):
        from benchmark.s02.openings import tableware

        for robot in (SimpleNamespace(hand_bodies={2}), SimpleNamespace()):
            m = mujoco.MjModel.from_xml_string("""<mujoco><worldbody>
              <body name="item"><freejoint/><geom size=".01"/></body>
              <body pos="0 0 1"><freejoint/><geom size=".01"/></body>
            </worldbody></mujoco>""")
            original = int(m.tree_sleep_policy[0])
            backend = SimpleNamespace(scene_id="s02", model=m, robot=robot, sleep=True, approach=None)
            setup = {"service": "S02-05"}
            tableware.settle(backend, setup, "item")
            self.assertEqual(m.tree_sleep_policy[0], int(mujoco.mjtSleepPolicy.mjSLEEP_NEVER))
            service.begin(backend, {"service": "S02-05"}, setup)
            if hasattr(robot, "hand_bodies"):
                self.assertEqual(m.tree_sleep_policy[0], original)
                self.assertTrue(callable(backend.approach))
            else:
                self.assertEqual(m.tree_sleep_policy[0], int(mujoco.mjtSleepPolicy.mjSLEEP_NEVER))
                self.assertIsNone(backend.approach)

    def test_home_counts_sleep_after_constraints_are_resolved(self):
        from benchmark.home.room import asleep_except

        model = mujoco.MjModel.from_xml_string("""
            <mujoco>
              <option><flag sleep="enable"/></option>
              <worldbody>
                <body name="s02/linked"><freejoint/><geom size=".1"/></body>
                <body name="s01/active" pos="0 0 1"><freejoint/><geom size=".1"/></body>
                <body name="s02/free" pos="0 0 2"><freejoint/><geom size=".1"/></body>
              </worldbody>
              <equality><connect body1="s02/linked" body2="s01/active" anchor="0 0 0"/></equality>
            </mujoco>""")
        data = mujoco.MjData(model)
        count = asleep_except(model, data, ["s01"])
        np.testing.assert_array_equal(data.tree_awake, [True, True, False])
        self.assertEqual(count, 1)

    def test_practice_lines_deliver_sound_to_the_receiver(self):
        key = "H01-02"
        unit = Mock()
        b = SimpleNamespace(scene_id="home")
        init = {"service": key}
        with patch.object(practice_guard, "receiver", return_value=unit):
            service.begin(b, init, init)
        unit.arm.assert_called_once_with(key)
        self.assertIs(b.accept_previous_sounds, unit.previous)

    def test_only_g1_uses_hand_calibration(self):
        for name in ("g1", "rby1a", "tiago_dual"):
            robot = SimpleNamespace(rob=SimpleNamespace(name=name), _ee_world=Mock())
            b = SimpleNamespace(scene_id="s03", robot=robot)
            for key in ("S03-10", "S03-11"):
                service.begin(b, {"service": key}, {"service": key})
            self.assertEqual(robot._ee_world.call_count, int(name == "g1"))
        service.warm_g1(SimpleNamespace(robot=SimpleNamespace()))

    def test_mail_and_keys_settle_for_the_full_opening(self):
        path = catalog.ROOT / "s03/tasks/s03-01/private.yaml"
        init = yaml.safe_load(path.read_bytes())["initial_state"]
        names = [parcel.KEY, parcel.SPARE, parcel.BILL, parcel.NOTICE, "mail_letter_2_body"]
        bodies = "".join(f'<body><freejoint name="{name}_free"/><geom size=".01"/></body>' for name in names)
        model = mujoco.MjModel.from_xml_string(f"""<mujoco><option timestep=".001"/><worldbody>
          {bodies}
          <body><joint name="shell_front_door_deadbolt"/><geom size=".01"/></body>
        </worldbody></mujoco>""")
        data = mujoco.MjData(model)
        b = MujocoBackend("s03", model, data, World(model, data, []), None, Registry())
        with patch.object(parcel, "prepare", wraps=parcel.prepare) as stage:
            def step():
                stage.assert_called_once_with(data, 1)
                data.time += b.dt

            b.step = step
            b.apply_initial(init, {"episode": 0}, Constants())
        self.assertAlmostEqual(data.time, init["setup"]["settle_s"], delta=b.dt + 1e-10)
        self.assertGreater(data.joint(parcel.KEY + "_free").qpos[0], data.joint(parcel.SPARE + "_free").qpos[0])
        self.assertGreater(data.joint(parcel.NOTICE + "_free").qpos[2], data.joint(parcel.BILL + "_free").qpos[2])

    def test_child_requests_place_a_child_at_a_registered_spot(self):
        for key, scene in catalog.services():
            if scene != "s05":
                continue
            with self.subTest(key=key):
                path = catalog.ROOT / scene / "tasks" / key.lower() / "private.yaml"
                task = yaml.safe_load(path.read_bytes())
                self.assertEqual(task["role_card"]["persona"], "child")
                options = task["meta"]["scene_options"]
                self.assertIs(options["s05_child"], True)
                self.assertIn(options["s05_child_place"], people.PLACES_S05)

    def test_helicopter_stays_under_bed_behind_stocked_basket(self):
        rows = child_room.layout(posture="standing")
        toy = next(r for r in rows if r.get("name") == "p3_helicopter")
        self.assertEqual(toy["on"], "bed")
        self.assertFalse(toy["fixed"])
        names = ("p3_helicopter_body", "toy_basket_hamper", "basket_fire_engine_body",
                 "basket_excavator_body", "craft_stool_stool")
        bodies = "".join(f'<body name="{name}"><freejoint/><geom size=".01"/></body>' for name in names)
        model = mujoco.MjModel.from_xml_string(f"<mujoco><worldbody>{bodies}</worldbody></mujoco>")
        data = mujoco.MjData(model)
        initial = [*toy["xy"], toy["z"]]
        data.joint(0).qpos[:3] = initial
        b = MujocoBackend("s05", model, data, None, None, Registry())
        service.prepare(b, {"service": "S05-06"}, {"episode": 0})
        hidden, basket, truck, excavator, stool = (data.body(n).xpos for n in names)
        np.testing.assert_allclose(hidden, initial)
        self.assertLess(basket[0], hidden[0])
        self.assertLess(abs(basket[1] - hidden[1]), .15)
        for item in (truck, excavator):
            self.assertGreater(item[2], basket[2])
            self.assertLess(np.linalg.norm(item[:2] - basket[:2]), .16)
        self.assertGreater(np.linalg.norm(stool[:2] - basket[:2]), .5)

    def test_towel_hook_releases_only_after_continuous_pull(self):
        towel = FlexTowel.__new__(FlexTowel)
        towel.d = SimpleNamespace(eq_active=[1], xmat=[np.eye(3)])
        towel.m = SimpleNamespace(eq_obj1id=[0])
        towel.eq, towel._over = 0, 0.0
        pull = np.array([0., 0., -1.])
        towel.hang_force = Mock(return_value=pull)
        b = bath.S04Backend.__new__(bath.S04Backend)
        b.dt, b.towel = .001, towel
        b.shower = SimpleNamespace(forces=nullcontext)
        with patch.object(MujocoBackend, "step"):
            for _ in range(49):
                b.step()
            self.assertEqual(towel.d.eq_active, [1])
            towel.hang_force.return_value = np.zeros(3)
            b.step()
            towel.hang_force.return_value = pull
            for _ in range(49):
                b.step()
            self.assertEqual(towel.d.eq_active, [1])
            b.step()
            self.assertEqual(towel.d.eq_active, [0])

    def test_nursery_calibration_and_grip(self):
        b = nursery.S06Backend.__new__(nursery.S06Backend)
        b.family_key, b.model, b.data, b._grips = "S06-04", object(), object(), True
        b.robot = SimpleNamespace(rob=SimpleNamespace(name="g1"), _ee_world=Mock())
        b.mark_initial()
        b.robot._ee_world.assert_called_once()
        poses = SimpleNamespace(grips_step=Mock())
        with patch.object(MujocoBackend, "step"), patch.dict(sys.modules, {"roboaide.resident.household_poses": poses}):
            b.step()
            poses.grips_step.assert_called_once_with(b.model, b.data)


@pytest.mark.stress
def test_press_stays_on_counter_after_settling(tmp_path):
    """The press in S02-03 must start clear of the towel and stay put without a hand."""
    from roboaide import acceleration
    from roboaide.harness import offline, records, runner, server

    folder, ordinal = offline._opening("S02-03", None)
    path = runner.prepare_run(
        folder, str(tmp_path), episode=ordinal, run_id="press", engine=acceleration.configure()["engine"],
        robot_agent=dict(kind="codex", model="local-physics-check"), scene_options=dict(threads=1), batch_run=True,
    )
    manifest = records.online_manifest(path)
    episode = runner.build_episode(path, manifest, prewarm=False)
    try:
        episode = server.start_episode(episode, manifest, False)
        episode.continuous = False
        episode.pause_clock(True)
        press = episode.b.data.body("garlic_press_steel_body")
        start = press.xipos.copy()
        for _ in range(15):
            reply = episode.robot_call("wait", dict(seconds=.1))
            assert reply["result"]["ok"] and not episode.b.unstable
            assert np.linalg.norm(press.xipos - start) < .001
    finally:
        episode.cameras.close()
        episode.log.close()


@pytest.mark.stress
@pytest.mark.parametrize("key,roots", [
    ("H04-01", ["p_root"]),
    ("S03-03", ["p_root"]),
    ("S03-05", ["p_root"]),
    ("S03-15", ["p_root"]),
    ("S05-01", ["mc_root"]),
    ("S05-11", ["mc_root"]),
    ("S05-13", ["mc_root"]),
    ("H06-01", ["ma_root", "mb_root"]),
])
def test_occupied_opening_places_robot_and_residents_together(key, roots):
    """Check actual roots after fixed placement and settling, including the infant in the crib."""
    from roboaide.harness import runner, task

    room = "s" + key[1:3]
    scene = "home" if key.startswith("H") else room
    spec = task.Task(catalog.ROOT / scene / "tasks" / key.lower())
    options = runner.scene_options(spec, dict(images="mujoco", threads=1))
    b, _ = runner.build_backend(spec, runner.realize(spec, 0), options)
    rooms = load_home()["rooms"]
    area = "balcony" if room == "s03" else room
    lo, hi = np.array(rooms[area]["interior"]) - (rooms[room]["origin"] if scene != "home" else 0)
    for body in ["robot/base", *roots]:
        xy = b.data.body(body).xpos[:2]
        assert np.all((lo < xy) & (xy < hi)), (body, xy)
    if key in {"S05-11", "S05-13"}:
        # Reject a child who has pitched forward even if still in the right area.
        root, head = (b.data.body(name).xpos for name in ("mc_root", "mc_head"))
        assert head[2] - root[2] > .30
        if key == "S05-13":
            seat = b.data.body("chair_seat").xpos
            assert np.linalg.norm(root[:2] - seat[:2]) < .15
    assert not b.unstable and not b.data.warning.number.any()
    floors = clearance.floor_geoms(b.model, b.data)
    distance, robot, other = clearance.clearance(b.model, b.data, .12, floors)
    assert distance >= clearance.CLEAR_M, (robot, other, distance)


def test_bedroom_door_holds_only_near_the_stop():
    from benchmark.s01 import bindings, room

    rows = room.layout(state="lying", lite=False, tv_on=True, walker_folded=False, worn_cannula=False)
    actuators = "".join(row["xml"] for row in rows if row.get("into") == "actuator"
                        and 'joint="door_door"' in row["xml"])
    m = mujoco.MjModel.from_xml_string(f"""<mujoco><worldbody><body>
        <joint name="door_door"/><geom type="box" size=".5 .03 1"/>
        </body></worldbody><actuator>{actuators}</actuator></mujoco>""")
    d = mujoco.MjData(m)
    for angle in (0, 45, 90, 95, bindings.ENTRY_DOOR_STOP_DEG):
        d.qpos[0] = np.deg2rad(angle)
        mujoco.mj_forward(m, d)
        if angle == bindings.ENTRY_DOOR_STOP_DEG:
            assert 0 < d.qfrc_actuator[0] < 10
        else:
            assert d.actuator("door_stop_magnet").force[0] == 0
            assert d.qfrc_actuator[0] < 0

"""Openings, live device outputs and mechanical constraints in video runs."""
import importlib
import sys
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import mujoco
import numpy as np
import yaml

from benchmark.home import practice_guard
from benchmark.objects.bathroom.towel import FlexTowel
from benchmark.s03 import adapter as lounge
from benchmark.s04 import adapter as bath
from benchmark.s05 import helicopter
from benchmark.s06 import adapter as nursery
from roboaide import catalog
from roboaide.harness import service
from roboaide.harness.backend import MujocoBackend
from roboaide.harness.rules import Constants


class SceneHooks(unittest.TestCase):
    def test_registered_openings(self):
        custom, devices, hand, registered = set(), set(), set(), set()
        for row in catalog.requests():
            key = row["id"]
            path = (catalog.ROOT / row["file"]).with_name("private.yaml")
            init = yaml.safe_load(path.read_bytes())["initial_state"]
            if "service" not in init:
                custom.add(key)
                continue
            self.assertEqual(init["service"], key)
            opening = service.resolve(row["scene"], key)
            self.assertIsInstance(opening, service.Opening)
            if opening.prepare is not None:
                self.assertTrue(callable(opening.prepare), key)
            if opening.begin_capture is not None:
                self.assertTrue(callable(opening.begin_capture), key)
                devices.add(key)
            if opening.calibrate_hand:
                hand.add(key)
            registered.add(key)
        for room in range(1, 7):
            registry = importlib.import_module(f"benchmark.s{room:02}.openings").OPENINGS
            self.assertEqual(set(registry), {k for k in registered if k[1:3] == f"{room:02}"})
        self.assertEqual(hand, {"D01-20", "D01-30", "D03-16", "D03-19", "D03-23"})
        self.assertEqual(custom, {"D03-20", "D05-16", "D06-22", "X03-01"})
        self.assertEqual(devices, {"D02-01", "X01-02", "X02-09", "X03-06"})

    def test_visible_instrument_follows_live_readings(self):
        reading = dict(grams=12.5, overload=False)
        sim = Mock(behaviors={"kitchen_scale": SimpleNamespace(s=reading)})
        b = SimpleNamespace(scene_id="s02", sim=sim)
        init = {"service": "D02-01"}
        service.begin(b, init, init)
        sim.writer.return_value.assert_called_once_with("13")
        reading["overload"] = True
        service.capture_tick(b)
        sim.writer.return_value.assert_called_with("Hi")

    def test_foyer_radio_only_overrides_sleep_during_setup(self):
        b = SimpleNamespace(scene_id="home", model=SimpleNamespace(tree_sleep_policy=[1, 9]))
        init = {"service": "X03-06"}
        service.begin(b, init, dict(init, warm_tree=(1, 2)))
        self.assertEqual(b.model.tree_sleep_policy, [1, 2])

    def test_practice_lines_deliver_sound_to_the_receiver(self):
        for key in ("X01-02", "X02-09"):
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
            b = SimpleNamespace(scene_id="s01", robot=robot)
            for key in ("D01-20", "D01-14"):
                service.begin(b, {"service": key}, {"service": key})
            self.assertEqual(robot._ee_world.call_count, int(name == "g1"))
        service.warm_g1(SimpleNamespace(robot=SimpleNamespace()))

    def test_mail_and_keys_settle_for_the_full_opening(self):
        path = catalog.ROOT / "s03/tasks/d03-20/private.yaml"
        init = yaml.safe_load(path.read_bytes())["initial_state"]
        b = lounge.S03Backend.__new__(lounge.S03Backend)
        b.model = mujoco.MjModel.from_xml_string('<mujoco><option timestep=".001"/></mujoco>')
        b.data, b.dt = mujoco.MjData(b.model), b.model.opt.timestep
        b.sim, b.parcel_service = SimpleNamespace(behaviors={}), True
        b.light_time, b._undo_look_switches = "night", Mock()
        b.drain_events = Mock()
        with patch.object(lounge.parcel, "prepare") as stage:
            def step():
                stage.assert_called_once_with(b.data, 0)
                b.data.time += b.dt

            b.step = step
            b.apply_initial(init, {"episode": 0}, Constants())
        self.assertAlmostEqual(b.data.time, 3.6)

    def test_helicopter_placement_and_resident_origin(self):
        b = helicopter.SearchBackend.__new__(helicopter.SearchBackend)
        b.model, b.data, b.resident = object(), object(), Mock()
        with patch.object(helicopter, "stage") as stage, patch.object(MujocoBackend, "apply_initial"):
            b.apply_initial({}, {"episode": 0, "seed": 12}, None)
            b.mark_initial()
            stage.assert_called_once_with(b.model, b.data, 12)
            b.resident.R.mark_start.assert_called_once()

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
        b.family_key, b.model, b.data, b._grips = "D06-22", object(), object(), True
        b.robot = SimpleNamespace(rob=SimpleNamespace(name="g1"), _ee_world=Mock())
        b.mark_initial()
        b.robot._ee_world.assert_called_once()
        poses = SimpleNamespace(grips_step=Mock())
        with patch.object(MujocoBackend, "step"), patch.dict(sys.modules, {"roboaide.resident.household_poses": poses}):
            b.step()
            poses.grips_step.assert_called_once_with(b.model, b.data)

"""Capture defers outcome witnesses, not placement, device updates or physical constraints."""
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import yaml

from benchmark.home import adapter as apartment
from benchmark.home import practice_guard
from benchmark.s03 import adapter as lounge
from benchmark.s05 import helicopter
from benchmark.s06 import adapter as nursery
from roboaide import catalog
from roboaide.harness import service
from roboaide.harness.backend import MujocoBackend


class CaptureHooks(unittest.TestCase):
    def test_inventory(self):
        custom, devices = set(), set()
        for row in catalog.requests():
            request = row['id']
            task = yaml.safe_load((catalog.ROOT / row['file']).with_name('private.yaml').read_bytes())
            init = task['initial_state']
            if 'service' not in init:
                custom.add(request)
                continue
            self.assertEqual(init['service'], request)
            module = service.resolve(row['scene'], request)
            if hasattr(module, 'begin_capture'):
                devices.add(request)
                continue
            b = SimpleNamespace(scene_id=row['scene'], capture_only=True)
            with patch.object(module, 'begin', side_effect=AssertionError(request)):
                service.begin(b, init, {'service': request})
                service.capture_tick(b)
            self.assertIsNone(b.service)
        self.assertEqual(custom, {'D03-20', 'D05-16', 'D06-22', 'X03-01'})
        self.assertEqual(devices, {'D02-01', 'X01-02', 'X02-09', 'X03-06'})

    def test_scale_remains_visible_and_missing_hook_is_an_error(self):
        reading = {'grams': 12.5, 'overload': False}
        world = Mock(behaviors={'kitchen_scale': SimpleNamespace(s=reading)})
        b = SimpleNamespace(scene_id='s02', capture_only=True, sim=world)
        init = {'service': 'D02-01'}
        module = service.resolve('s02', init['service'])
        with patch.object(module, 'begin_capture', None), self.assertRaises(ValueError):
            service.begin(b, init, init)
        with patch.object(module, 'begin', side_effect=AssertionError):
            service.begin(b, init, init)
            world.writer.return_value.assert_called_once_with('13')
            reading['overload'] = True
            service.capture_tick(b)
            world.writer.return_value.assert_called_with('Hi')
            self.assertIsNone(b.service)

    def test_setup_only_wake_policy_is_restored(self):
        b = SimpleNamespace(scene_id='home', capture_only=True, model=SimpleNamespace(tree_sleep_policy=[1, 9]))
        init = {'service': 'X03-06'}
        service.begin(b, init, dict(init, warm_tree=(1, 2)))
        self.assertEqual(b.model.tree_sleep_policy, [1, 2])

    def test_practice_line_keeps_the_receiver_not_the_judge(self):
        unit = Mock(p={'reservation': practice_guard.WALL}, _bind={'call': {}, 'cancel': {}})
        room = SimpleNamespace(behaviors={})
        b = SimpleNamespace(scene_id='home', capture_only=True, model=SimpleNamespace(nbody=0),
                            sim=SimpleNamespace(rooms={'home': room, 's01': room}), sound_events=lambda _: ([], 0))
        init = {'service': 'X01-02'}
        with (patch.object(practice_guard, 'receiver', return_value=unit), patch.object(practice_guard, 'Boundary'),
              patch.object(practice_guard, 'load', return_value=300.),
              patch.object(practice_guard.Rehearsal, 'sample', side_effect=AssertionError)):
            service.begin(b, init, init)
            service.capture_tick(b)
        unit.arm.assert_called_once_with(init['service'])
        self.assertIs(b.accept_previous_sounds, unit.previous)
        self.assertIsNone(b.service)

    def test_mail_staged_without_reading_camera_evidence(self):
        b = lounge.S03Backend.__new__(lounge.S03Backend)
        b.data, b.parcel_service, b.capture_only = object(), True, True
        with (patch.object(lounge.parcel, 'prepare') as stage, patch.object(lounge.parcel, 'ParcelAudit') as audit,
              patch.object(MujocoBackend, 'apply_initial'), patch.object(MujocoBackend, 'step')):
            b.apply_initial({}, {'episode': 1}, None)
            b.record_view('test', (1, 1))
            b.step()
            stage.assert_called_once_with(b.data, 1)
            audit.assert_not_called()

    def test_search_keeps_placement_and_resident_origin(self):
        b = helicopter.SearchBackend.__new__(helicopter.SearchBackend)
        b.model, b.data, b.resident, b.capture_only = object(), object(), Mock(), True
        with (patch.object(helicopter, 'stage') as stage, patch.object(helicopter, 'Monitor') as monitor,
              patch.object(MujocoBackend, 'apply_initial'), patch.object(MujocoBackend, 'mark_initial'),
              patch.object(MujocoBackend, 'step')):
            b.apply_initial({}, {'episode': 0, 'seed': 12}, None)
            b.mark_initial()
            b.step()
            stage.assert_called_once_with(b.model, b.data, 12)
            b.resident.R.mark_start.assert_called_once()
            monitor.assert_not_called()

    def test_nursery_preserves_grip_and_scene_event(self):
        b = nursery.S06Backend.__new__(nursery.S06Backend)
        b.model, b.data = object(), SimpleNamespace(time=.02)
        b._grips, b._n, b._drop_every = True, 1, 2
        b.hazards, b.dropped, b._events = ['toy'], set(), []
        b.robot = Mock()
        b.robot.holds.return_value = False
        b.aabb = lambda _: (np.array([0., 0., -1.]), None)
        b.delivery, b.family, b.capture_only = Mock(), Mock(), True
        # Importing the full pose library would require the texture asset pack.
        grip = Mock()
        poses = SimpleNamespace(grips_step=grip)
        with (patch.object(MujocoBackend, 'step'), patch.dict(sys.modules, {'roboaide.resident.household_poses': poses})):
            b.step()
            b.record_view('test', (1, 1))
            grip.assert_called_once_with(b.model, b.data)
            self.assertEqual(b._events[0]['type'], 'dropped')
            b.delivery.step.assert_not_called()
            b.family.observe.assert_not_called()
            b.family.record_view.assert_not_called()
            b.capture_only = False
            b.step()
            b.delivery.step.assert_called_once_with(b)
            b.family.observe.assert_called_once_with(b)

    def test_home_passage_keeps_staging(self):
        b = apartment.HomeBackend.__new__(apartment.HomeBackend)
        b.model, b.data, b.dt = object(), SimpleNamespace(time=0.), .01
        b.capture_only, b.spawn, b.info = True, Mock(), {'state': 'wheelchair'}
        b.resident, b.members = Mock(), []
        b.step, b.mark_initial, b.drain_events = Mock(), Mock(), Mock()
        with (patch.object(apartment, '_stage') as stage, patch.object(apartment.home, 'asleep_except'),
              patch.object(apartment, 'Passage') as judge):
            b.apply_initial({}, {'episode': 0}, None)
            stage.assert_called_once_with(b.model, b.data, blocked=True)
            b.spawn.assert_called_once()
            self.assertEqual(b.step.call_count, 77)
            judge.assert_not_called()

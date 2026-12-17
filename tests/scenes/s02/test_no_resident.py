"""The empty S02 opening implements the same resident readouts without a human."""
from types import SimpleNamespace
from unittest import TestCase

from benchmark.s02.adapter import KitchenBackend, NoResident, spawn_floors
from roboaide.harness import predicates, rules
from roboaide.harness.grader import SafetyMonitor


class EmptyOpening(TestCase):
    def test_no_resident_reports_no_contact(self):
        backend = KitchenBackend.__new__(KitchenBackend)
        backend.resident = NoResident()
        backend.robot = SimpleNamespace(state=lambda: {'speed': 0.0})
        backend.force_contacts = backend.resident.body_contact
        self.assertIsNone(backend.resident_state()['posture'])
        self.assertIsNone(backend.resident.frame('hand'))
        self.assertIsNone(backend.proximity()['min_dist'])
        self.assertNotIn('forces', backend.proximity())
        constants = rules.Constants()
        self.assertFalse(predicates.person_contact(backend, {}, constants))
        self.assertFalse(predicates.person_touched(backend, {}, constants))
        self.assertEqual(SafetyMonitor(constants).tick(backend, 0.), [])
        self.assertEqual(spawn_floors(None, None), ('s02_shell_floor',))

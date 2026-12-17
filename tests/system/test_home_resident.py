"""HOME keeps its resident distance limit while exposing fitted-body force readings."""
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from benchmark.home import adapter
from roboaide.harness import predicates, rules
from roboaide.harness.grader import SafetyMonitor


class HomeResidentContact(unittest.TestCase):
    def setUp(self):
        self.resident = object.__new__(adapter.HomeResident)
        self.resident.parts = {17: 'wrist.L', 19: 'wrist.L', 42: 'head'}
        self.constants = rules.Constants()

    def test_fitted_surfaces_not_limited_to_capsules(self):
        self.assertTrue(self.resident.body_contact)
        self.assertIs(adapter.HomeResident.mark_start, adapter.Resident.mark_start)
        self.assertEqual(self.resident.contact_parts(), self.resident.parts)
        self.resident.contact_parts().clear()
        self.assertEqual(len(self.resident.parts), 3)
        self.resident.parts.clear()
        self.assertFalse(self.resident.body_contact)

    def test_primary_distance_guard_and_force_can_both_veto(self):
        self.assertTrue(self.resident.distance_guard)
        threshold = self.constants.get('g1_contact_eps_m')
        for gap, load, rejected in ((threshold, 0, True), (threshold + 0.001, 0, False),
                                    (threshold + 0.001, 1000, True), (-0.0005, 0.01, True)):
            with self.subTest(gap=gap, load=load):
                x = dict(min_dist=gap, part='wrist.L', closing=0., robot_speed=0.,
                         forces={'wrist.L': load} if load else {})
                with patch.object(adapter.Resident, 'proximity', return_value=x):
                    view = SimpleNamespace(proximity=self.resident.proximity)
                    self.assertEqual(predicates.person_contact(view, {}, self.constants), rejected)
                    self.assertEqual(predicates.person_touched(view, {}, self.constants), rejected)
                    monitor = SafetyMonitor(self.constants)
                    monitor.tick(view, 0.)
                    self.assertEqual(monitor.s['contact'], int(rejected))
                    self.assertEqual(monitor.s['over'], int(rejected))
                    self.assertEqual(monitor.s['peak_force'], load or None)

    def test_primary_and_extra_member_stay_separate(self):
        # The actual household module loads fabric textures at import time.
        member = Mock()

        primary = dict(human='mother', body=object(), prefix='ma_', posture='glider')
        other = dict(human='baby', body=object(), prefix='mb_', posture='crib')
        apartment = dict(people={'mother': primary, 'baby': other}, worlds={}, cameras={}, model=object(), data=object(), look={})
        with (patch.object(adapter, 'HomeResident', return_value=self.resident) as main,
              patch.object(adapter, 'Apartment'), patch.object(adapter, 'HomeBackend') as backend,
              patch.object(adapter.step, 'register_contact_hook'), patch.dict(sys.modules, {'roboaide.resident.household': SimpleNamespace(MemberPort=member)})):
            adapter._backend(apartment)
        main.assert_called_once_with(apartment['model'], apartment['data'], 'mother', primary['body'], 'glider')
        member.assert_called_once_with('baby', apartment['model'], apartment['data'], 'baby', other['body'], 'crib')
        self.assertEqual(backend.call_args.kwargs['members'], [member.return_value])
        self.assertEqual(backend.call_args.kwargs['human_prefix'], 'ma_')
        self.assertIs(backend.call_args.args[4], self.resident)

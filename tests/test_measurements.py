"""Production measurements must survive compaction and avoid loading the simulator."""
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from roboaide.harness import evidence


class Measurements(unittest.TestCase):
    def test_endpoint_filter_keeps_displacement_and_fall_candidates(self):
        pose = [1., 2., 3., 0.]
        before = {k: pose for k in ('idle', 'tilted', 'shifted', 'fallen')}
        after = dict(idle=pose, tilted=[1.00001, 2., 3., 95.],
                     shifted=[1.05, 2., 3., 95.], fallen=[1., 2., 2.7, 0.])
        self.assertEqual(evidence.moved(before, after, 1e-4), {'shifted', 'fallen'})
        self.assertEqual(evidence.moved(before, after, 1e-6), {'shifted', 'fallen', 'tilted'})

    def test_measurement_deltas_keep_empty_and_missing_force_maps_distinct(self):
        x = dict(min_dist=.1, robot_speed=.2, closing=.2)
        b = SimpleNamespace(proximity=lambda: x, resident_state=lambda: {'posture': 'seated'}, obs=lambda k: False)
        ep = SimpleNamespace(b=b, s={}, sensor_keys=['button'], measurements=[])
        view = evidence.View(ep.sensor_keys, {})
        for step, forces in enumerate((None, {}, {'arm': 8.}, {'arm': 8.}, {}, None)):
            x.pop('forces', None)
            if forces is not None:
                x['forces'] = forces
            ep.s['steps'] = 10 * step
            evidence.sample(ep, step * .01, [])
            delta = json.loads(json.dumps(ep.measurements[-1][-1]))
            if step == 3:
                self.assertEqual(delta, {})
            view.update(delta)
            self.assertEqual(x, view.proximity())
            self.assertFalse(view.obs('button'))

    def test_catalog_uses_only_supported_sensor_inputs(self):
        from roboaide.harness.task import Task, service_paths

        with patch('roboaide.harness.task.scene_module', side_effect=AssertionError('adapter')):
            folders = list(service_paths())
            self.assertEqual(len(folders), 240)
            for folder in folders:
                grader = Task(folder, measurements_only=True).grader
                self.assertTrue(evidence.keys(grader))
                self.assertTrue(all(grader.atoms[k][0] == 'caused_by' for k in grader.hidden))

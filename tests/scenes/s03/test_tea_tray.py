"""S03 tea-set placement using the shipped poses, not a simulation or a policy."""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from benchmark.s03.openings import d03_08, d03_26
from roboaide import paths

TEA = ('ct_tray_wood_body', 'teapot_body', 'teapot_lid', 'ct_cup_a_body', 'ct_cup_b_body')


class BenchPlacement(TestCase):
    def setUp(self):
        source = Path(paths.room_data('s03', 'room_state.json'))
        self.original = json.loads(source.read_bytes())['empty|dry']
        layout = json.loads(source.with_name('layout.json').read_bytes())['rows']
        self.socks = next(row['xy'] for row in layout if row.get('name') == 'bench_socks')

    def test_group_and_clearance(self):
        for service in (d03_08, d03_26):
            with self.subTest(service=service.__name__):
                joints = {k: SimpleNamespace(qpos=np.array(v, float)) for k, v in self.original.items() if k.endswith('_free')}
                joints['shell_switch_panel_living_2_knob'] = SimpleNamespace(qpos=np.zeros(1))
                service.prepare(SimpleNamespace(data=SimpleNamespace(joint=joints.__getitem__)), {})
                tray = joints['ct_tray_wood_body_free'].qpos
                delta = tray - self.original['ct_tray_wood_body_free']
                np.testing.assert_allclose(delta[1:], [.038, .055, 0, 0, 0, 0], atol=1e-10)
                for name in TEA:
                    key = name + '_free'
                    np.testing.assert_allclose(joints[key].qpos - self.original[key], delta, atol=1e-10)
                for key in ('entry_bench_bench_free', 'bench_purse_body_free', 'tote_bag_tote_free'):
                    np.testing.assert_array_equal(joints[key].qpos, self.original[key])

                # Project the tray's long axis against the bench props. Half extents in metres,
                # rounded out from the dry opening. The socks are fixed to the bench, not a free joint.
                w, _, _, z = tray[3:]
                axis = np.abs([-2 * w * z, 1 - 2 * z * z])
                purse = joints['bench_purse_body_free'].qpos[:2]
                for center, radius in ((self.socks, [.041, .064]), (purse, [.061, .042])):
                    self.assertGreater((tray[:2] - center) @ axis - radius @ axis, .213)
                self.assertLess(tray[0] + .2251, 8.10 - .005)  # east wall
                bench = joints['entry_bench_bench_free'].qpos[:2]
                self.assertTrue(np.all(abs(tray[:2] - bench) < [.33, .04]))

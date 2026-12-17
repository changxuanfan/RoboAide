"""Tied resident distance bounds must preserve the reference's exact result and bone."""
import unittest
from unittest.mock import patch

import mujoco
import numpy as np

from roboaide.resident.person import Resident


def _probe(x, y, z):
    model = mujoco.MjModel.from_xml_string(f'''
        <mujoco><worldbody>
          <geom type="sphere" size=".02"/>
          <geom type="box" size=".01 .22 .01" pos="{x} 0 0"/>
          <geom type="box" size=".01 .22 .01" pos="-{x} 0 0"/>
          <geom type="sphere" size=".02" pos="{y} 0 0"/>
          <geom type="sphere" size=".02" pos="-{z} 0 0"/>
        </worldbody></mujoco>''')
    r = object.__new__(Resident)
    r.m, r.d = model, mujoco.MjData(model)
    mujoco.mj_forward(r.m, r.d)
    r.parts = {1: 'wrist.L', 2: 'wrist.R', 3: 'head', 4: 'spine03'}
    r._g = np.array(list(r.parts))
    r.set_robot_geoms([0])
    return r


class NearestOrder(unittest.TestCase):
    def check_search(self, r, fallback):
        expected, bone = r._nearest_reference(r._robot)
        with patch.object(r, '_nearest_reference', wraps=r._nearest_reference) as ref:
            distance, part = r.nearest()
            self.assertEqual((distance.hex(), part), (expected.hex(), bone))
            self.assertEqual(ref.call_count, int(fallback))

    def test_irrelevant_tie(self):
        # Both thin boxes have smaller sphere bounds, but the head is closer.
        r = _probe(.28, .15, .4)
        self.check_search(r, False)
        self.assertEqual(r.nearest()[1], 'head')

    def test_dynamic_radius_after_cache_fill(self):
        r = _probe(.5, .046, .05)
        self.assertEqual(r.nearest()[1], 'head')  # 6 mm vs 10 mm
        r.m.geom_size[4, 0] = r.m.geom_rbound[4] = .028
        r.m.geom_aabb[4, 3:] = .028
        mujoco.mj_forward(r.m, r.d)
        self.check_search(r, False)
        self.assertEqual(r.proximity()['min_dist'], .002)
        self.assertEqual(r.nearest()[1], 'spine03')

    def test_nonfinite_bound_after_cache_fill(self):
        r = _probe(.5, .046, .05)
        self.assertEqual(r.nearest()[1], 'head')
        # One invalid bound must not hide the other geoms on that body.
        r.m.geom_rbound[4] = np.nan
        self.check_search(r, True)

    def test_tie_across_prefix(self):
        r = _probe(.5, .15, .15)
        lb = np.array([.3, .3, .11, .11])
        # One tied pair is outside the prefix. Exhaustion must retry with both visible.
        self.assertEqual(r._measure(r._robot, lb, np.zeros(4, int), np.arange(4), head=1), (None, None))

    def test_winning_ties(self):
        # A sphere distance can stop the search at a tied neighbour before it is measured.
        self.check_search(_probe(.28, .15, .15), True)
        self.check_search(_probe(.28, .5, .5), True)
        self.check_search(_probe(3., 2., 2.), True)

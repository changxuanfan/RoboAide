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

    def test_warm_search_with_moving_and_resized_shapes(self):
        # A large enough set for the hint. Move abruptly across the body, into
        # contact, beyond the cutoff and back, with unrelated orientations.
        from roboaide.resident import person
        shapes = ['type="sphere" size=".03"', 'type="capsule" size=".025 .08"',
                  'type="cylinder" size=".03 .05"', 'type="box" size=".02 .05 .08"',
                  'type="ellipsoid" size=".06 .04 .03"', 'type="mesh" mesh="tet"']
        geoms = ''.join(f'<geom {shapes[i % len(shapes)]}/>' for i in range(128))
        r = object.__new__(Resident)
        r.m = mujoco.MjModel.from_xml_string(f'''<mujoco><asset>
            <mesh name="tet" vertex="0 0 0 .05 0 0 0 .12 0 0 0 .06"/>
            </asset><worldbody>{geoms}</worldbody></mujoco>''')
        r.d = mujoco.MjData(r.m)
        mujoco.mj_forward(r.m, r.d)
        r._g = np.arange(64, 128)
        r.parts = {i: str(i) for i in r._g}
        r.set_robot_geoms(range(64))
        rng = np.random.default_rng(232)
        with patch.object(person, '_within_projection', wraps=person._within_projection) as project:
            for shift in (.45, .46, -.35, -.37, .18, 0., 2., .32, .31):
                r.d.geom_xpos[:] = rng.uniform(-.11, .11, (128, 3))
                r.d.geom_xpos[:64, 0] += shift
                for mat in r.d.geom_xmat:
                    q = rng.normal(size=4)
                    mujoco.mju_quat2Mat(mat, q / np.linalg.norm(q))
                radius = rng.uniform(.02, .09)
                r.m.geom_size[66, 0] = r.m.geom_rbound[66] = radius
                r.m.geom_aabb[66, 3:] = radius
                expected, bone = r._nearest_reference(r._robot)
                distance, part = r.nearest()
                self.assertEqual((distance.hex(), part), (expected.hex(), bone))
            self.assertGreater(project.call_count, 0)

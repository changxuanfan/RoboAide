"""Named frames still follow pose writes made without advancing the clock."""
from unittest import TestCase

import mujoco
import numpy as np

from roboaide.behaviors.core import World


class FrameReuse(TestCase):
    def test_fresh_arrays_and_same_time_writes(self):
        m = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
            <body name="cup"><freejoint/><geom type="sphere" size=".1"/></body>
        </worldbody></mujoco>''')
        d = mujoco.MjData(m)
        offset = np.array([.125, .25, .5])
        w = World(m, d, [], frames={'rim': {'body': 'cup', 'pos': offset}})
        read, body = w._frame('rim', 'test')
        for x, q in [(0., [1., 0., 0., 0.]), (.125, [.5, .5, .5, .5]), (0., [1., 0., 0., 0.])]:
            d.qpos[0], d.qpos[3:7] = x, q
            mujoco.mj_forward(m, d)
            self.assertEqual(d.time, 0.)
            for dx in (0., 0., .25):
                offset[0] += dx
                pos, rot = read()
                mat = d.xmat[body].reshape(3, 3)
                self.assertEqual(pos.tobytes(), (d.xpos[body] + mat @ offset).tobytes())
                self.assertEqual(rot.tobytes(), (mat @ np.eye(3)).tobytes())
                pos[:] = rot[:] = -99.

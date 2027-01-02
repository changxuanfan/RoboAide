"""Real contact-force ports: repeated body pairs do not imply repeated forces."""

from unittest import TestCase

import mujoco

from robocare.behaviors import World
from robocare.physics import contacts


class ForceDynamics(TestCase):
    def test_same_time_swaps_and_live_loads(self):
        boxes = "".join(
            f'<body name="box{i}" pos="{i * 0.15} 0 .04"><freejoint/>'
            f'<geom type="box" size=".04 .04 .04" mass="{i + 1}"/></body>'
            for i in range(3)
        )
        m = mujoco.MjModel.from_xml_string(f"""<mujoco><worldbody>
            <body name="tray"><geom type="plane" size="1 1 .03"/></body>{boxes}
        </worldbody></mujoco>""")
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        worlds = [World(m, d, []), World(m, d, [])]
        orders = [(0, 1, 2), (1, 2, 0)]
        ports = [
            [w._reader("contact_force", [f"box{i}", "tray"], "test")[0] for i in order]
            for w, order in zip(worlds, orders, strict=True)
        ]
        previous = None
        for lifted in (0, 1, 2, 0):
            for depth in (0.0395, 0.039):
                d.qpos[2::7] = depth
                d.qpos[2 + 7 * lifted] = 0.07
                mujoco.mj_forward(m, d)
                table = contacts.table(m, d)
                self.assertEqual(table.n, 8)  # two four-point contacts throughout
                for w, readers, order in zip(worlds, ports, orders, strict=True):
                    actual = [read() for read in readers]
                    self.assertEqual(actual, [table.normal_between(a, b, active_only=False) for a, b in w._cports])
                    self.assertEqual(actual[order.index(lifted)], 0.0)
                    self.assertGreater(sum(actual), 0.0)
                if depth == 0.039:
                    self.assertNotEqual(actual, previous)
                previous = actual

"""Native kitchen window contact check. Run explicitly with the verified scene pack:

python -m pytest -q tests/scenes/s03/native_wind_window.py
"""

from unittest import TestCase

import mujoco

from robocare import paths
from robocare.physics import contacts, model, selfcollide
from robocare.physics.asset import Asset
from tests.scenes.test_wind_window import open_window


class NativeWindWindow(TestCase):
    def setUp(self):
        paths.check_pack(strict=True)

    def test_no_initial_intersection(self):
        p = "shell_win_s02_n"
        a = Asset("window_slider_s02n")
        body = a.body_xml(prefix=p, fixed=True)
        pairs = a.contact_xml() + selfcollide.contact_xml(a, p, fixed=True, body_xml=body)
        xml = (
            model.HEAD
            + f"<asset>{a.asset_xml}</asset><worldbody>{body}</worldbody>"
            + f"<contact>{pairs}</contact></mujoco>"
        )
        m = mujoco.MjModel.from_xml_string(xml)
        d = mujoco.MjData(m)
        open_window(m, d)
        pair = {m.body(p + "_sash_in").id, m.body(p + "_stop").id}
        table = contacts.table(m, d)
        for i, bodies in enumerate(table.body):
            if set(bodies) == pair:
                self.assertGreaterEqual(table.dist[i], -1e-5)

        # Absence of contact rows alone cannot establish a positive gap.
        sash, stop = (m.body(p + suffix).id for suffix in ("_sash_in", "_stop"))
        distances = [
            mujoco.mj_geomDistance(m, d, i, j, 0.1, None)
            for i in range(m.ngeom)
            if m.geom_bodyid[i] == sash
            for j in range(m.ngeom)
            if m.geom_bodyid[j] == stop
        ]
        self.assertEqual(len(distances), 7)
        self.assertAlmostEqual(min(distances), 0.002, delta=1e-5)

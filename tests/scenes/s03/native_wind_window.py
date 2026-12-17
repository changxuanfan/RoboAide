"""Native X03-10 contact check. Run explicitly with the verified scene pack:

    python -m pytest -q tests/scenes/s03/native_wind_window.py
"""
from unittest import TestCase
from unittest.mock import patch

import mujoco

from benchmark.s03.services import x03_10
from roboaide import paths
from roboaide.physics import contacts, model, selfcollide
from roboaide.physics.asset import Asset


class NativeWindWindow(TestCase):
    def setUp(self):
        paths.check_pack(strict=True)
        with patch.object(x03_10, 'configure') as configure:
            x03_10.prepare(None, {})
        self.opening = configure.call_args.args[2]['opening']

    def test_no_initial_intersection(self):
        p = 'shell_win_s02_n'
        a = Asset('window_slider_s02n')
        body = a.body_xml(prefix=p, fixed=True)
        pairs = a.contact_xml() + selfcollide.contact_xml(a, p, fixed=True, body_xml=body)
        xml = (model.HEAD + f'<asset>{a.asset_xml}</asset><worldbody>{body}</worldbody>'
               + f'<contact>{pairs}</contact></mujoco>')
        m = mujoco.MjModel.from_xml_string(xml)
        d = mujoco.MjData(m)
        for name, value in self.opening.items():
            if name.startswith(p + '_'):
                d.joint(name).qpos[0] = value
        mujoco.mj_forward(m, d)
        pair = {m.body(p + '_sash_in').id, m.body(p + '_stop').id}
        table = contacts.table(m, d)
        for i, bodies in enumerate(table.body):
            if set(bodies) == pair:
                self.assertGreaterEqual(table.dist[i], -1e-5)

        # Absence of contact rows alone cannot establish a positive gap.
        sash, stop = (m.body(p + suffix).id for suffix in ('_sash_in', '_stop'))
        distances = [mujoco.mj_geomDistance(m, d, i, j, .1, None)
                     for i in range(m.ngeom) if m.geom_bodyid[i] == sash
                     for j in range(m.ngeom) if m.geom_bodyid[j] == stop]
        self.assertEqual(len(distances), 7)
        self.assertAlmostEqual(min(distances), .002, delta=1e-5)

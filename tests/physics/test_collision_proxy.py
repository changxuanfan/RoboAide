"""Check diagnostic draw-list membership without a display or benchmark assets."""

import unittest
from types import SimpleNamespace

import mujoco as mj
import numpy as np

from robocare.harness.observe import MujocoImages
from robocare.render.gl_devices import CollisionProxy


class CollisionProxyTests(unittest.TestCase):
    def _draw(self, body="", *, visual=False):
        geometry = ""
        if body:
            visible = '<geom name="visible" group="0" type="box" size=".1 .1 .1"/>' if visual else ""
            geometry = (
                f'<body name="{body}">{visible}<geom name="contact" group="3" type="box" size=".1 .1 .1"/></body>'
            )
        model = mj.MjModel.from_xml_string(f"<mujoco><worldbody>{geometry}</worldbody></mujoco>")
        data = mj.MjData(model)
        mj.mj_forward(model, data)
        scene = mj.MjvScene(model, maxgeom=20)
        original = model.geom_rgba.copy()

        def draw(data, *, camera, scene_option):
            mj.mjv_updateScene(model, data, scene_option, None, camera, mj.mjtCatBit.mjCAT_ALL, scene)

        CollisionProxy(model).update(SimpleNamespace(update_scene=draw), model, data, mj.MjvCamera())
        np.testing.assert_array_equal(model.geom_rgba, original)
        return [
            model.geom(g.objid).name
            for g in scene.geoms[: scene.ngeom]
            if g.objtype == mj.mjtObj.mjOBJ_GEOM and g.objid >= 0
        ]

    def test_robot_slash(self):
        self.assertEqual(self._draw("robot/link", visual=True), ["visible"])

    def test_robot_underscore(self):
        self.assertEqual(self._draw("robot_link", visual=True), ["visible"])

    def test_furniture(self):
        self.assertEqual(self._draw("cabinet"), ["contact"])

    def test_no_geometry(self):
        self.assertEqual(self._draw(), [])

    def test_opt_in(self):
        self.assertFalse(MujocoImages().proxy)
        self.assertTrue(MujocoImages(proxy=True).proxy)

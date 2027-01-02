"""Joint calibration must match full MuJoCo gravity and actuator loads."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import mujoco
import numpy as np

from robocare.physics import materials


class AssetMeasurement(unittest.TestCase):
    def test_range_gravity_and_reference_load(self):
        bodies = """
          <body name="m_arm">
            <joint name="m_turn" type="hinge" axis="0 1 0" ref="4" range="-50 60"/>
            <geom type="box" pos=".1 0 0" size=".1 .02 .02"/>
            <body name="m_tip" pos=".2 0 0">
              <joint name="m_lift" type="slide" axis="0 0 1" range="-.01 .02"/>
              <geom size=".025"/>
            </body>
          </body>"""
        actuator = '<position joint="m_turn" kp="5" gear="1" />'
        with tempfile.TemporaryDirectory() as root, patch.object(materials, "_DYN_CACHE", {}):
            Path(root, "object.json").write_text("{}")
            meta = dict(
                bodies={k: dict(parent="root", joint=dict(role="lever")) for k in ("arm", "tip")}, actuator=actuator
            )
            asset = SimpleNamespace(dir=root, meta=meta, asset_xml="", body_xml=lambda **kwargs: bodies)
            measured = materials.measure_asset(asset)
        model = mujoco.MjModel.from_xml_string(
            f"<mujoco><worldbody>{bodies}</worldbody><actuator>{actuator}</actuator></mujoco>"
        )
        d = mujoco.MjData(model)
        for j, name in enumerate(("turn", "lift")):
            loads = []
            for q in np.linspace(*model.jnt_range[j], 13):
                d.qpos[:] = model.qpos0
                d.qpos[j] = q
                mujoco.mj_forward(model, d)
                loads.append(abs(d.qfrc_bias[j]))
            self.assertEqual(measured[name]["G"], max(loads))
            d.qpos[:] = model.qpos0
            mujoco.mj_forward(model, d)
            self.assertEqual(measured[name]["against0"], d.qfrc_bias[j] - d.qfrc_actuator[j])

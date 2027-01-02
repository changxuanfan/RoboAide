"""The same collision surfaces must be available outside of a furnished room."""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from benchmark import objects
from robocare import paths
from robocare.physics.model import build


@pytest.mark.skipif(not Path(paths.OBJECTS).is_dir(), reason="requires the scene pack")
@pytest.mark.parametrize("fixed", [False, True])
@pytest.mark.parametrize(
    "asset,rim,hole,y",
    [
        ("scissors_2", 29, 17, -60),
        ("scissors_3", 35, 22, -67),
    ],
)
def test_both_scissor_handles_travel_with_the_blades(asset, rim, hole, y, fixed):
    scene = dict(world="", assets="", look=dict(assets=[]))
    objects.place(scene, [dict(object=asset, name="spare", fixed=fixed)])
    model, data = build(scene)
    hinges = np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_HINGE)
    assert len(hinges) == 2
    for joint in hinges:
        lower, upper = model.jnt_range[joint]
        data.qpos[model.jnt_qposadr[joint]] = 0.8 * (lower or upper)
    mujoco.mj_forward(model, data)
    assert data.ncon == 0

    # Millimetre probes on the local rim and blade must hit their own moving
    # half. A probe through the actual finger opening must miss both halves.
    for joint in hinges:
        body = model.jnt_bodyid[joint]
        side = 1 if model.jnt_range[joint, 1] > 0 else -1
        rot = data.xmat[body].reshape(3, 3)
        for x_mm, y_mm, solid in [(rim, y, True), (hole, y, False), (0, 40, True)]:
            origin = data.xpos[body] + rot @ (np.array([side * x_mm, y_mm, 40]) * 0.001)
            geom = np.array([-1], np.int32)
            distance = mujoco.mj_ray(model, data, origin, -rot[:, 2], None, 1, -1, geom)
            if solid:
                assert 0 < distance < 0.06 and model.geom_bodyid[geom[0]] == body
                assert model.geom_contype[geom[0]] or model.geom_conaffinity[geom[0]]
            else:
                assert distance < 0

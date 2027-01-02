"""Large connected contact graphs exercise sparse folding and worker joins."""

import mujoco
import numpy as np
import pytest


@pytest.mark.parametrize("helpers", [1, 3, 7])
def test_parallel_elliptic_island_preserves_serial_steps(helpers):
    rng = np.random.default_rng(8729)
    bodies = []
    for index in np.ndindex(5, 5, 5):
        pos = 0.0398 * np.array(index) + rng.uniform(-0.0001, 0.0001, 3)
        pos[2] += 0.01995
        xyz = " ".join(map(str, pos))
        bodies.append(f'<body pos="{xyz}"><freejoint/><geom size=".02" condim="6"/></body>')
    m = mujoco.MjModel.from_xml_string(f"""
        <mujoco>
          <size memory="64M"/>
          <option integrator="discrete" timestep=".001" jacobian="sparse" solver="Newton" cone="elliptic"/>
          <worldbody><geom type="plane" size="0 0 .1"/>{"".join(bodies)}</worldbody>
        </mujoco>""")
    serial, parallel = mujoco.MjData(m), mujoco.MjData(m)
    serial.qvel[:] = rng.normal(0.0, 0.12, m.nv)
    parallel.qvel[:] = serial.qvel
    mujoco.mju_threadpool(parallel, helpers)
    try:
        for k in range(8):
            mujoco.mj_step(m, serial)
            mujoco.mj_step(m, parallel)
            if k == 0:
                assert serial.nisland == 1 and serial.nefc >= 1536
            assert not serial.warning.number.any() and not parallel.warning.number.any()
            for name in ("qpos", "qvel", "qacc", "efc_state", "efc_force", "qfrc_constraint", "solver_niter"):
                np.testing.assert_array_equal(getattr(serial, name), getattr(parallel, name), err_msg=name)
    finally:
        mujoco.mju_threadpool(parallel, 0)

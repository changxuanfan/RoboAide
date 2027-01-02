"""Sparse collision and constraint assembly must preserve contact and friction rows."""

import mujoco
import numpy as np
import pytest


@pytest.mark.skipif(
    mujoco.mj_version() < 4_002_000, reason="MuJoCo 4.1 does not preserve the gap with a margin override"
)
@pytest.mark.parametrize("margin, distance", [(0.02, 0.245), (0.0, 0.225)])
def test_override_preserves_passive_geometry_gap(margin, distance):
    # Extra rigid bodies select RM's sparse broadphase. Only the first
    # two spheres can interact. Geometry 1 owns the whole detection gap.
    far = "".join(f'<body pos="{i} 0 0"><geom size=".1"/></body>' for i in range(1, 300))
    m = mujoco.MjModel.from_xml_string(f"""
        <mujoco><option o_margin="{margin}"><flag override="enable"/></option>
          <worldbody>
            <body><freejoint/><geom size=".1"/></body>
            <body pos="{distance} 0 0"><geom size=".1" gap=".04"/></body>
            {far}
          </worldbody>
        </mujoco>""")
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    assert d.ncon == 1
    assert d.contact[0].dist == pytest.approx(distance - 0.2)
    assert d.contact[0].efc_address == -1


def test_friction_constraints_follow_sleep_and_wake_in_dof_order():
    bodies = "".join(
        f'<body pos="{i} 0 1"><joint type="slide" axis="0 1 0" frictionloss="{0 if i == 3 else 0.05}"/>'
        '<geom size=".1"/></body>'
        for i in range(7)
    )
    m = mujoco.MjModel.from_xml_string(f"""
        <mujoco>
          <option gravity="0 0 0"><flag sleep="enable"/></option>
          <worldbody>{bodies}</worldbody>
        </mujoco>""")
    d = mujoco.MjData(m)
    d.qvel[1::2] = 1
    mujoco.mj_step(m, d, nstep=25)
    assert d.efc_id.tolist() == [1, 5]
    d.qfrc_applied[4] = 1
    mujoco.mj_step(m, d)
    assert d.efc_id.tolist() == [1, 4, 5]
    assert d.qvel[4] > 0


@pytest.mark.parametrize("index, value", [(0, np.inf), (15, -np.inf), (16, np.nan), (30, -1e12), (37, 1e12)])
def test_position_check_reports_first_invalid_joint(index, value):
    bodies = '<body><joint/><geom size=".1"/></body>' * 39
    m = mujoco.MjModel.from_xml_string(f"<mujoco><worldbody>{bodies}</worldbody></mujoco>")
    d = mujoco.MjData(m)
    d.qpos[::2] = mujoco.mjMAXVAL
    d.qpos[1::2] = -mujoco.mjMAXVAL
    mujoco.mj_checkPos(m, d)
    assert not d.warning.number.any()
    d.qpos[index] = value
    d.qpos[-1] = np.nan
    mujoco.mj_checkPos(m, d)
    warning = d.warning[mujoco.mjtWarning.mjWARN_BADQPOS]
    assert (warning.number, warning.lastinfo) == (1, index)
    assert np.isfinite(d.qpos).all()


def test_vertical_rays_respect_exclusions_and_unbounded_planes():
    m = mujoco.MjModel.from_xml_string("""
        <mujoco><worldbody>
          <geom type="plane" size="0 0 .1"/>
          <body name="shelf" pos="0 0 1"><geom type="box" size=".1 .1 .1"/></body>
          <body pos="5 5 1.5"><geom size=".5"/></body>
        </worldbody></mujoco>""")
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    hit = np.empty(1, np.int32)
    for x, exclude, geom, dist in [(0.0, -1, 1, 0.9), (0.0, m.body("shelf").id, 0, 2.0), (5.0, -1, 0, 2.0)]:
        distance = mujoco.mj_ray(m, d, np.array([x, 0.0, 2.0]), np.array([0.0, 0.0, -1.0]), None, 1, exclude, hit)
        assert distance == pytest.approx(dist)
        assert hit[0] == geom


@pytest.mark.parametrize("lane", range(4))
def test_vertical_ray_preserves_first_equal_hit_and_tail(lane):
    # Four groups at different offsets exercise the vector rejection and
    # the scalar tail. Coincident spheres retain the first geometry id.
    far = '<geom pos="5 5 1" size=".1"/>'
    near = '<geom pos="0 0 1" size=".1"/>'
    geoms = far * (8 + lane) + near * 2 + far * (7 - lane)
    m = mujoco.MjModel.from_xml_string(f"<mujoco><worldbody>{geoms}</worldbody></mujoco>")
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    hit = np.empty(1, np.int32)
    for height, direction in [(2.0, -1.0), (0.0, 1.0)]:
        ray = np.array([0.0, 0.0, direction])
        distance = mujoco.mj_ray(m, d, np.array([0.0, 0.0, height]), ray, None, 1, -1, hit)
        assert distance == pytest.approx(0.9)
        assert hit[0] == 8 + lane


@pytest.mark.parametrize("side,dims", [(4, (6,)), (5, (6,)), (5, (4,)), (5, (3, 4, 6))])
def test_discrete_rigid_island_matches_monolithic_solve(side, dims):
    # One connected lattice with sliding contacts. Disabling island
    # decomposition keeps the natural order for the same Newton problem.
    # Mixed layers exercise transitions between contact dimensions and
    # tails shorter than a full SIMD batch in the elliptic line search.
    bodies = "".join(
        f'<body pos="{x * 0.0399} {y * 0.0399} {z * 0.0399}"><freejoint/><geom size=".02" condim="{dims[z % len(dims)]}"/></body>'
        for z in range(side)
        for y in range(side)
        for x in range(side)
    )
    m = mujoco.MjModel.from_xml_string(f"""
        <mujoco>
          <option timestep=".001" integrator="discrete" jacobian="sparse"
                  solver="Newton" cone="elliptic" gravity="0 0 0"/>
          <default><geom friction=".6 .004 .0005"/></default>
          <worldbody>{bodies}</worldbody>
        </mujoco>""")
    island = mujoco.MjData(m)
    reference = mujoco.MjData(m)
    velocity = np.random.default_rng(1).normal(0, 0.08, m.nv)
    island.qvel[:] = reference.qvel[:] = velocity
    mujoco.mj_step(m, island)
    assert island.nisland == 1 and island.nefc >= 768
    m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_ISLAND)
    mujoco.mj_step(m, reference)
    assert not island.warning.number.any() and not reference.warning.number.any()
    np.testing.assert_array_equal(island.contact.geom, reference.contact.geom)
    for name in ("qpos", "qvel", "qacc", "efc_force"):
        np.testing.assert_allclose(getattr(island, name), getattr(reference, name), atol=1e-10, rtol=1e-10)

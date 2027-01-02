"""Regression tests for sleep thresholds, slow motion and room stepping."""

import mujoco
import numpy as np
import pytest

from robocare.physics import speed
from robocare.physics.asset import Asset
from robocare.physics.model import SLEEP_TAG


@pytest.mark.parametrize("axis", [0, 5], ids=["translation", "rotation"])
@pytest.mark.parametrize("velocity", [0.0005, 0.002, 0.007])
def test_slow_free_object_and_distant_fixture(axis, velocity):
    model = mujoco.MjModel.from_xml_string(f"""
        <mujoco>
          <option timestep=".001" integrator="discrete" gravity="0 0 0"/>
          <worldbody>
            <body name="parcel" user="{SLEEP_TAG} .001"><freejoint/><geom size=".05"/></body>
            <body name="remote" pos="2 0 0"><joint/><geom size=".05"/></body>
          </worldbody>
        </mujoco>
    """)
    speed.enable_sleep(model, 0.005)
    data = mujoco.MjData(model)
    data.qvel[axis] = velocity / model.dof_length[axis]
    speed.step(model, data, 50)
    assert not data.tree_awake[1]
    if velocity >= 0.001:
        assert data.tree_awake[0]
        assert data.qvel[axis] * model.dof_length[axis] == pytest.approx(velocity)
        data.qvel[axis] = 0.0
        speed.step(model, data, 20)
    assert not data.ntree_awake
    saved = data.qpos.copy()
    speed.step(model, data, 20)
    np.testing.assert_array_equal(data.qpos, saved)
    data.xfrc_applied[1, 0] = 0.01
    speed.step(model, data)
    np.testing.assert_array_equal(data.tree_awake, [1, 0])


def test_sparse_awake_roots_skip_sleepers_and_articulated_children():
    model = mujoco.MjModel.from_xml_string(f"""
        <mujoco>
          <option timestep=".001" integrator="discrete" gravity="0 0 0"/>
          <worldbody>
            <body pos="-2 0 0"><freejoint/><geom size=".05"/></body>
            <body user="{SLEEP_TAG} .001"><freejoint/><geom size=".05"/>
              <body pos="0 .5 0"><joint/><geom size=".03"/></body>
            </body>
            <body pos="2 0 0"><joint/><geom size=".05"/></body>
            <body pos="3 0 0" user="{SLEEP_TAG} .001"><freejoint/><geom size=".05"/></body>
          </worldbody>
        </mujoco>
    """)
    speed.enable_sleep(model, 0.005)
    data = mujoco.MjData(model)
    speed.step(model, data, 50)
    assert not data.ntree_awake
    data.qvel[model.tree_dofadr[[1, 3]]] = 0.002
    speed.step(model, data, 50)
    np.testing.assert_array_equal(data.tree_awake, [0, 1, 0, 1])
    assert data.nv_awake == 13
    data.qvel[:] = 0
    speed.step(model, data, 50)
    assert not data.ntree_awake


def test_only_declared_free_roots_have_a_tighter_sleep_tolerance():
    asset = Asset.__new__(Asset)
    asset.name, asset._fittings = "sample", {}
    root = dict(
        parent=None,
        mass=0.1,
        density=1000.0,
        material="plastic_hard",
        collision=[],
        T_parent=np.eye(4),
        T_world=np.eye(4),
        prims=[dict(type="sphere", size=[0.03], pos=[0.0, 0.0, 0.0])],
    )
    asset.meta = dict(bodies=dict(body=root))
    ordinary = asset.body_xml(fixed=False, prefix="ordinary")
    assert "user=" not in ordinary
    root["sleep_tolerance"] = 0.001
    careful = asset.body_xml(fixed=False, prefix="careful", pos=(1, 0, 0))
    assert "user=" not in asset.body_xml(fixed=True)
    model = mujoco.MjModel.from_xml_string(f"""
        <mujoco>
          <option timestep=".001" integrator="discrete" gravity="0 0 0"/>
          <worldbody>
            {ordinary}
            {careful}
            <body user="1 .0001" pos="2 0 0"><freejoint/><geom size=".03"/></body>
            <body user="{SLEEP_TAG} .01" pos="3 0 0"><freejoint/><geom size=".03"/></body>
          </worldbody>
        </mujoco>
    """)
    speed.enable_sleep(model, 0.005)
    data = mujoco.MjData(model)
    data.qvel[model.tree_dofadr] = 0.002
    speed.step(model, data, 50)
    np.testing.assert_array_equal(data.tree_awake, [0, 1, 0, 0])
    for bad in [0, -0.1, float("nan"), float("inf")]:
        root["sleep_tolerance"] = bad
        with pytest.raises(ValueError, match="invalid sleep tolerance"):
            asset.body_xml(fixed=False)


@pytest.mark.parametrize("root", ["", '<joint type="slide"/>'], ids=["fixed", "slider"])
def test_swinging_links_remain_active_until_the_chain_stops(root):
    links = '<body pos=".035 0 0"><joint type="ball"/><geom size=".01" mass=".01"/>' * 6 + "</body>" * 6
    model = mujoco.MjModel.from_xml_string(f"""
        <mujoco><option timestep=".001" gravity="0 0 0" integrator="discrete"/>
          <worldbody>
            <body pos="1 0 .5">{root}<geom size=".01" mass=".1"/>{links}</body>
            <body pos="2 0 .1"><joint/><geom size=".01"/></body>
          </worldbody>
        </mujoco>
    """)
    speed.enable_sleep(model, 0.005)
    data = mujoco.MjData(model)
    data.qvel[model.jnt_dofadr[model.jnt_type == mujoco.mjtJoint.mjJNT_BALL] + 2] = 0.03
    assert max(abs(data.qvel) * model.dof_length) < 0.005
    speed.step(model, data, 50)
    assert data.xipos[-2, 1] > 0.00075  # tip moves at about 16 mm/s
    np.testing.assert_array_equal(data.tree_awake, [1, 0])
    data.qvel[:] = 0.0
    speed.step(model, data, 20)
    assert not data.ntree_awake


@pytest.mark.parametrize("geom", ['type="sphere" size=".1"', 'type="cylinder" size=".1 .05" euler="90 0 0"'])
@pytest.mark.parametrize("angle, dim, rolls", [(0.0, 6, False), (1.0, 6, False), (1.0, 4, True), (2.0, 6, True)])
def test_roll_depends_on_slope_and_contact_resistance(geom, angle, dim, rolls):
    from robocare.physics.model import head

    material = f'condim="{dim}" friction=".8 .001 .003"'
    model = mujoco.MjModel.from_xml_string(
        head()
        + f"""
        <worldbody>
          <geom type="plane" size="1 1 .05" euler="0 {angle} 0" {material}/>
          <body><freejoint/><geom {geom} mass=".4" {material}/></body>
        </worldbody></mujoco>
    """
    )
    pitch = np.radians(angle)
    normal = np.array([np.sin(pitch), 0, np.cos(pitch)])
    slope = np.array([normal[2], 0, -normal[0]])

    def run():
        data = mujoco.MjData(model)
        data.qpos[:3] = (0.1 - 1e-7) * normal
        speed.step(model, data, 500)
        return data

    reference = run()
    speed.enable_sleep(model, 0.005)
    play = run()
    if rolls:
        assert play.tree_awake[0] and slope @ reference.qpos[:3] > 0.003
        np.testing.assert_allclose(play.qpos, reference.qpos, atol=1e-10)
    else:
        assert not play.tree_awake[0] and abs(slope @ reference.qpos[:3]) < 0.0002


def test_world_advance_honours_the_marked_speed_and_ticks_behaviours():
    from robocare.behaviors.core import World

    model = mujoco.MjModel.from_xml_string(f"""
        <mujoco><option timestep=".001" integrator="discrete" gravity="0 0 0"/>
          <worldbody><body user="{SLEEP_TAG} .001"><freejoint/><geom size=".05"/></body></worldbody>
        </mujoco>
    """)
    speed.enable_sleep(model, 0.005)
    data = mujoco.MjData(model)
    world = World(model, data, [])
    data.qvel[0] = 0.003
    world.advance(100)
    assert world.k == 100 and data.qpos[0] == pytest.approx(0.0003)
    assert data.tree_awake[0]


@pytest.mark.parametrize("setup", [False, True])
def test_enable_sleep_with_fresh_data_initialises_static_transforms(setup):
    model = mujoco.MjModel.from_xml_string("""
        <mujoco><option timestep=".001" integrator="discrete"/>
          <worldbody><geom type="plane" size="1 1 .05"/>
            <body pos="0 0 .05"><freejoint/><geom size=".05"/></body>
          </worldbody>
        </mujoco>
    """)
    data = mujoco.MjData(model)
    if setup:
        speed.setup(model, data)
    else:
        speed.enable_sleep(model, data=data)
    assert data.time == 0.0
    speed.step(model, data, 200)
    assert data.qpos[2] == pytest.approx(0.05, abs=0.001)
    assert not data.ntree_awake


def test_separate_pivots_on_sliding_sections_allow_ordinary_rest():
    # The folding cane has pivots separated by sliding sections. Applying a
    # hanging chain's limit kept its entire support island awake for seconds.
    model = mujoco.MjModel.from_xml_string("""
        <mujoco><option timestep=".001" gravity="0 0 0" integrator="discrete"/>
          <worldbody>
            <body><freejoint/><geom size=".01"/>
              <body pos="0 0 .04"><joint type="ball"/><geom size=".01"/>
                <body pos="0 0 .04"><joint type="slide"/><geom size=".01"/>
                  <body pos="0 0 .04"><joint type="ball"/><geom size=".01"/></body>
                </body>
              </body>
            </body>
          </worldbody>
        </mujoco>
    """)
    speed.enable_sleep(model, 0.005)
    data = mujoco.MjData(model)
    data.qvel[0] = 0.0005
    speed.step(model, data, 20)
    assert not data.ntree_awake


def test_actuator_watch_expires_with_its_model():
    import gc
    import weakref

    model = mujoco.MjModel.from_xml_string("""
        <mujoco>
          <worldbody><body><joint name="lid"/><geom size=".05"/></body></worldbody>
          <actuator><position name="lid_hold" joint="lid" kp="1"/></actuator>
        </mujoco>
    """)
    speed.setup(model)
    key, ref = id(model), weakref.ref(model)
    assert speed._WATCH[key]["act"].tolist() == [0]
    del model
    gc.collect()
    assert ref() is None and key not in speed._WATCH


def test_control_wake_is_tracked_per_simulation():
    from robocare.physics.model import head

    model = mujoco.MjModel.from_xml_string(
        head()
        + """<worldbody><body>
        <joint name="lid" type="slide" axis="1 0 0"/><geom size=".05" mass="1"/></body></worldbody>
        <actuator><position name="lid_hold" joint="lid" kp="100" kv="10"/></actuator></mujoco>"""
    )
    speed.setup(model)
    first, second = mujoco.MjData(model), mujoco.MjData(model)
    for d in (first, second):
        speed.step(model, d, 50)
    for d in (first, second):
        d.ctrl[0] = 0.1
        speed.step(model, d, 300)
    assert first.qpos[0] > 0.09
    np.testing.assert_allclose(second.qpos, first.qpos)


def test_contact_query_after_same_time_forward():
    from robocare.physics import contacts

    model = mujoco.MjModel.from_xml_string("""<mujoco><worldbody>
        <geom type="plane" size="1 1 .05"/>
        <body pos="0 0 .019999"><freejoint/><geom type="sphere" size=".02" mass=".1"/></body>
        </worldbody></mujoco>""")
    data = mujoco.MjData(model)
    for x in (0.0, 0.25, 0.4):
        data.qpos[0] = x
        mujoco.mj_forward(model, data)
        assert contacts.table(model, data).pos[0, 0] == pytest.approx(x)

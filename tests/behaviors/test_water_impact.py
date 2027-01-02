"""A stream from one room can land in a vessel brought from another."""

import mujoco
import numpy as np
import pytest

from robocare.behaviors.liquid_grid import SpillGrid
from robocare.render.water_fx import at_time, jet_geometry


@pytest.mark.parametrize("offset", [0.0, 0.012])
def test_splash_stays_inside_the_cup_above_a_larger_basin(offset):
    cup = dict(shape="body", name="cup", center=[0.5, 1.0, 0.95], radius=0.03, axis=[0.0, 0.0, 1.0], height=0.02)
    basin = dict(cup, name="sink", radius=0.25, center=[0.5, 1.0, 0.70])
    jet = dict(
        shape="jet",
        name="s02/airpot_pump",
        pattern="laminar",
        top=[0.5 + offset, 1.0, 1.125],
        z=0.9601,
        rate_lps=0.12068,
        radius=0.0042,
        onto="water",
    )
    # A smaller vessel at another height must not constrain the splash.
    nested = dict(basin, name="other", radius=0.014)
    state = {"liquid:shapes": [basin, jet, nested, cup]}
    for t in np.arange(0.0, 1.0, 0.05):
        timed = at_time(state, t)["liquid:shapes"][1]
        assert timed["splash_limit"] == pytest.approx(0.03 - offset)
        vertices, faces, tags = jet_geometry(timed)
        free, free_faces, free_tags = jet_geometry(dict(jet, seconds=t))
        assert faces == free_faces and tags == free_tags
        assert np.linalg.norm(free[:, :2] - [0.5, 1.0], axis=1).max() > 0.03
        assert np.linalg.norm(vertices[:, :2] - [0.5, 1.0], axis=1).max() <= 0.03
        np.testing.assert_array_equal(vertices[:, 2], free[:, 2])
    assert "splash_limit" not in jet
    for shape in [dict(jet, z=1.0), dict(jet, top=[0.9, 1.0, 1.125]), dict(jet, onto="solid")]:
        stamped = at_time({"liquid:shapes": [cup, shape]}, 0.25)["liquid:shapes"][1]
        assert stamped == dict(shape, seconds=0.25)


@pytest.mark.parametrize("walls", [("lvA_5", "lvA_12"), ("w0", "w15")])
@pytest.mark.parametrize("yaw", [0, 37, 90])
def test_lidded_cup_centred_on_walls_not_handle(walls, yaw):
    import mujoco

    from benchmark.s01.bindings import cup_opening

    model = mujoco.MjModel.from_xml_string(f"""
        <mujoco>
          <worldbody>
            <body name="cup" pos="2 1 .9" euler="0 0 {yaw}">
              <geom name="cup_{walls[0]}" type="box" size=".003 .03 .06" pos="-.03 0 .06"/>
              <geom name="cup_{walls[1]}" type="box" size=".003 .03 .06" pos=".03 0 .06"/>
              <geom name="cup_lvA_2" type="box" size=".005 .005 .02" pos=".064 0 .05"/>
            </body>
          </worldbody>
        </mujoco>""")
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    frame = cup_opening(model, data, "cup")
    np.testing.assert_allclose(frame["pos"], [0.0, 0.0, 0.12], atol=1.0e-8)


def test_only_cup_centre_adjustment_can_reuse_the_static_pack():
    from robocare.render.lumen_assets import _same_liquid_bindings

    body = dict(
        shape="body",
        name="lidded_cup",
        target="lidded_cup_water",
        kind="water",
        center=[0.0, 0.0, 0.10],
        axis=[0.0, 0.0001, 1.0],
        height=0.05,
    )
    new = dict(body, center=[0.013, 0.0, 0.10], axis=[0.0, 0.0, 1.0])
    assert _same_liquid_bindings([body], [new])
    for change in (
        dict(center=[0.02, 0.0, 0.10]),
        dict(center=[0.0, 0.0, 0.11]),
        dict(height=0.04),
        dict(axis=[0.0, 0.05, 1.0]),
        dict(kind="tea"),
        dict(name="bottle"),
    ):
        assert not _same_liquid_bindings([body], [dict(new, **change)])


def test_mist_tracks_nozzle_and_capture_time_without_mutating_motion():
    from robocare.render.lumen_scene import fluid_layers
    from robocare.render.water_fx import with_mist

    key = "visible:s06/humidifier_mist"
    state = {key: True, "liquid:shapes": []}
    frame = dict(bpos=np.array([[0.2, 1.0, 0.8]]), bmat=np.eye(3).reshape(1, 9), bhide=np.array([False]))

    def sample(t):
        new = with_mist(state, t, frame, [(key, 0)])
        assert not new[key] and state[key] and not state["liquid:shapes"]
        layers = fluid_layers(new["liquid:shapes"], [], {}, {})
        assert set(layers) == {"Steam"}
        verts, normals, _, triangles = layers["Steam"][0]
        assert np.isfinite(verts).all() and np.isfinite(normals).all()
        assert triangles.max() < len(verts)
        return verts

    v = sample(1.0)
    np.testing.assert_array_equal(v, sample(1.0))
    assert not np.array_equal(v, sample(1.1))
    frame["bmat"][0] = np.diag([-1.0, -1.0, 1.0]).ravel()
    rotated = sample(1.0)
    assert np.mean(v[:, 1]) > -100 > np.mean(rotated[:, 1])
    assert with_mist(state, 1.0, frame, []) is state
    frame["bhide"][0] = True
    assert with_mist(state, 1.0, frame, [(key, 0)]) is state


@pytest.mark.parametrize(
    "name,blocks",
    [
        ("p_foot", False),
        ("ma_foot", False),
        ("mb_hand", False),
        ("mc_foot", False),
        ("robot/base_link", False),
        ("robot_blocks", True),
        ("mat_rack", True),
    ],
)
def test_people_and_robots_never_leave_a_dry_island(name, blocks):
    """The raster is taken once, so whoever stands there then must not keep the water out after they move."""
    model = mujoco.MjModel.from_xml_string(
        f"""<mujoco><worldbody><geom name="floor" type="plane" size="2 2 .1"/>
        <body name="{name}" pos="0 0 .05"><geom type="box" size=".05 .05 .05"/></body></worldbody></mujoco>"""
    )
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    grid = SpillGrid(model, data, 0.0, 0.0, 0.0)
    middle = grid.mat[grid.ny // 2, grid.nx // 2]
    assert (middle == 0) == blocks

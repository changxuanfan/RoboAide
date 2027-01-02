"""Verify all seven moving leaves outside the bathroom in the local asset pack."""

from pathlib import Path

import mujoco as mj
import numpy as np
import pytest

from robocare import paths
from robocare.physics import collision_pack, selfcollide
from robocare.physics.asset import Asset
from robocare.render.gltf import Chunk
from tools.check_visual_assets import arrays


@pytest.fixture(scope="module", params=["s02w", "s03f", "s05s", "s06e"])
def window(request):
    name = f"window_casement_{request.param}"
    root = Path(paths.OBJECTS) / name
    if not (root / "mesh.glb").exists():
        pytest.skip("Requires the casement asset pack")
    a = Asset(name)
    body = a.body_xml(prefix="win")
    contacts = selfcollide.contact_xml(a, "win", fixed=True, body_xml=body)
    model = mj.MjModel.from_xml_string(
        '<mujoco><option timestep="0.001" integrator="implicitfast"/>'
        f"<asset>{a.asset_xml}</asset><worldbody>{body}</worldbody>"
        f"<contact>{contacts}</contact></mujoco>"
    )
    leaves = [key for key in a.meta["bodies"] if key.startswith("sash")]
    assert len(leaves) == (1 if request.param == "s03f" else 2)
    return root, model, leaves


def test_profile_and_glazing(window):
    root, _, leaves = window
    src = Chunk(root / "mesh.glb")
    hulls, _ = collision_pack.read(root / "collision.npz")
    fixed = ["frame"] if root.name.endswith("s02w") else []
    for name in leaves + fixed:
        mesh = next(m for m in src.doc["meshes"] if m["name"] == name)
        (glass,) = [
            arrays(src, p)[0]
            for p in mesh["primitives"]
            if src.doc["materials"][p["material"]].get("alphaMode") == "BLEND"
        ]
        assert np.ptp(glass[:, 2]) == pytest.approx(0.008, abs=1e-6)
        solids = [p.verts for p in hulls if p.name.startswith(name + "_")]
        (pane,) = [v for v in solids if np.ptp(v[:, 0]) > 0.60 and np.ptp(v[:, 2]) > 0.9]
        np.testing.assert_allclose(
            [glass.min(0), glass.max(0)], [f(pane[:, [0, 2, 1]] * [1, 1, -1], 0) for f in (np.min, np.max)], atol=1e-5
        )
        if name != "frame":
            parts = [arrays(src, p)[0] for p in mesh["primitives"]]
            xyz = np.vstack([v for v in parts if np.ptp(v[:, 1]) > np.ptp(glass[:, 1]) + 0.01])
            assert np.ptp(xyz[:, 2]) == pytest.approx(0.026, abs=1e-6)
            rails = [v for v in solids if np.ptp(v[:, 2]) > np.ptp(glass[:, 1]) + 0.01]
            assert len(rails) == 2
            for rail in rails:
                assert np.ptp(rail[:, 1]) == pytest.approx(0.026, abs=1e-6)


@pytest.mark.parametrize("mode", ["locked", "restricted", "free"])
def test_mechanical_travel(window, mode):
    _, m, leaves = window
    for leaf in leaves:
        d = mj.MjData(m)
        handle = "win_handle" + leaf[-1]
        d.joint(handle).qpos[0] = np.pi / 2 * (mode == "locked")
        d.joint("win_restrictor" + leaf[-1]).qpos[0] = np.pi / 2 * (mode != "restricted")
        joint = d.joint("win_" + leaf)
        radius = np.linalg.norm((m.joint(handle).pos - m.joint("win_" + leaf).pos)[:2])
        for step in range(45):
            joint.qfrc_applied[0] = min(2.0, step * 0.5)
            mj.mj_step(m, d, nstep=100)
        gap = radius * np.sin(joint.qpos[0])
        if mode == "locked":
            assert abs(gap) < 0.004
        elif mode == "restricted":
            assert 0.09 < gap < 0.11
        else:
            assert 89 < np.rad2deg(joint.qpos[0]) < 91


def test_both_leading_edges_clear_the_fixed_profiles(window):
    _, m, leaves = window
    d = mj.MjData(m)
    # Include the jambs, sill, head, fixed light and keeper. Hinge pins
    # are within the revolving joint and do not define the opening.
    fixed = [i for i in range(m.ngeom) if m.geom(i).name.startswith("win_frame_c") and max(m.geom(i).size) > 0.03]
    assert fixed
    for leaf in leaves:
        moving = [i for i in range(m.ngeom) if m.geom(i).name.startswith(f"win_{leaf}_c")]
        assert moving
        for angle in np.linspace(0, np.pi / 2, 91):
            d.joint("win_" + leaf).qpos[0] = angle
            mj.mj_fwdKinematics(m, d)
            gap = min(mj.mj_geomDistance(m, d, i, j, 0.002, None) for i in fixed for j in moving)
            assert gap >= -1e-6, (leaf, angle, gap)

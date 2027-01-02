"""The bathroom screen and both complete window mechanisms, without a robot."""

from pathlib import Path

import mujoco as mj
import numpy as np
import pytest

from benchmark.s04 import shell_standin
from robocare import paths
from robocare.physics import collision_pack, selfcollide
from robocare.physics.asset import Asset
from robocare.render.gltf import Chunk
from tools.check_visual_assets import arrays

WINDOW = "window_casement_s04w"
pytestmark = pytest.mark.skipif(not (Path(paths.OBJECTS) / WINDOW / "mesh.glb").exists(), reason="Requires S04 assets")


@pytest.fixture(scope="module")
def bathroom():
    window = Asset(WINDOW)
    win, _ = shell_standin.home_items()
    assert win["pier"] == window.meta["opening"]["pier_m"]
    body = window.body_xml(pos=(0, sum(win["y"]) / 2, win["sill"]), yaw=-90, prefix="win")
    contacts = selfcollide.contact_xml(window, "win", fixed=True, body_xml=body)
    world, materials, _ = shell_standin.build()
    return mj.MjModel.from_xml_string(
        '<mujoco><option timestep="0.001" integrator="implicitfast"/>'
        f"<asset>{materials}{window.asset_xml}</asset><worldbody>{world}{body}</worldbody>"
        f"<contact>{contacts}</contact></mujoco>"
    )


@pytest.mark.parametrize("leaf", [0, 1])
def test_stop_lock_and_full_travel(bathroom, leaf):
    m = bathroom
    for locked, restricted, lower, upper in [(True, False, -0.1, 2), (False, True, 10, 12), (False, False, 89, 91)]:
        d = mj.MjData(m)
        d.joint(f"win_handle{leaf}").qpos[0] = np.pi / 2 * locked
        d.joint(f"win_restrictor{leaf}").qpos[0] = np.pi / 2 * (not restricted)
        joint = d.joint(f"win_sash{leaf}")
        for i in range(2500):
            joint.qfrc_applied[0] = min(2.0, i / 100)
            mj.mj_step(m, d)
            for pair in d.contact.geom:
                assert not any(
                    m.geom(g).name.startswith(("shell_glass", "shell_fg_", "shell_window_pier")) for g in pair
                )
        angle = np.rad2deg(joint.qpos[0])
        assert lower <= angle <= upper, (leaf, locked, restricted, angle)


def test_frame_has_two_sills_and_no_spanning_faces():
    src = Chunk(Path(paths.OBJECTS) / WINDOW / "mesh.glb")
    frame = next(mesh for mesh in src.doc["meshes"] if mesh["name"] == "frame")
    lips = []
    for part in frame["primitives"]:
        xyz, *_, triangles = arrays(src, part)
        used = xyz[triangles.reshape(-1)]
        assert len(np.unique(triangles)) == len(xyz)
        assert (np.ptp(xyz[triangles.reshape(-1, 3), 0], axis=1) < 0.75).all()
        lips.extend(used[(used[:, 2] < -0.02) & (used[:, 1] < 0.14), 0])
    assert min(lips) < -0.8 and max(lips) > 0.8


def test_open_sash_depth_without_projecting_hardware():
    src = Chunk(Path(paths.OBJECTS) / WINDOW / "mesh.glb")
    for leaf in ("sash0", "sash1"):
        mesh = next(mesh for mesh in src.doc["meshes"] if mesh["name"] == leaf)
        # The stile spans the full height. Exclude the hinges, cams and handle.
        parts = [arrays(src, part)[0] for part in mesh["primitives"]]
        rails = np.vstack([xyz for xyz in parts if np.ptp(xyz[:, 1]) > 0.43])
        assert np.ptp(rails[:, 2]) == pytest.approx(0.026, abs=1e-5)


def test_glazing_visual_and_collision_depth():
    folder = Path(paths.OBJECTS) / WINDOW
    src = Chunk(folder / "mesh.glb")
    pieces, _ = collision_pack.read(folder / "collision.npz")
    for leaf in ("sash0", "sash1"):
        mesh = next(mesh for mesh in src.doc["meshes"] if mesh["name"] == leaf)
        (pane,) = [
            arrays(src, p)[0]
            for p in mesh["primitives"]
            if src.doc["materials"][p["material"]].get("alphaMode") == "BLEND"
        ]
        # The pane is the only collision hull spanning both clear dimensions.
        (hull,) = [
            p.verts
            for p in pieces
            if p.name.startswith(leaf + "_") and np.ptp(p.verts[:, 0]) > 0.49 and np.ptp(p.verts[:, 2]) > 0.37
        ]
        assert np.ptp(pane[:, 2]) == pytest.approx(0.008, abs=1e-5)
        np.testing.assert_allclose(
            np.sort([pane[:, 2].min(), pane[:, 2].max()]), [-hull[:, 1].max(), -hull[:, 1].min()], atol=1e-5
        )


def test_sashes_clear_fixed_frame_throughout_swing(bathroom):
    # Check distances explicitly, including parent-child pairs that normal
    # collision filtering omits. Both sashes should seat without overlap.
    m, d = bathroom, mj.MjData(bathroom)
    # The four hinge pins sit inside the pivot joint by design. They are
    # not part of the head, sill or jambs that border the opening.
    pins = {m.geom(f"win_frame_c{i}").id for i in (7, 8, 10, 11)}
    frame = [g for g in range(m.ngeom) if g not in pins and m.geom(g).name.startswith("win_frame_c")]
    for leaf in (0, 1):
        sash = [g for g in range(m.ngeom) if m.geom(g).name.startswith(f"win_sash{leaf}_c")]
        assert frame and sash
        for angle in np.linspace(0, np.pi / 2, 91):
            d.joint(f"win_sash{leaf}").qpos[0] = angle
            mj.mj_fwdKinematics(m, d)
            gap = min(mj.mj_geomDistance(m, d, i, j, 0.002, None) for i in frame for j in sash)
            assert gap >= -1e-6, (leaf, angle, gap)

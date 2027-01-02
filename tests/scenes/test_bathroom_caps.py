"""Resting press-fit lids must not pull themselves off before use."""

import json
import re
from pathlib import Path

import mujoco
import pytest

from benchmark.s04 import room
from robocare import paths
from robocare.behaviors.core import World
from robocare.physics.asset import Asset
from robocare.physics.model import head


def test_bathroom_openings_seat_lids_at_the_active_weld_pose():
    records = json.loads(room.SETTLED.read_text())
    for opening in room.openings():
        joints = records[opening]
        for lid, base in (("0_cap", "0_bottle"), ("2_left_cap", "2_base"), ("2_right_cap", "2_base")):
            assert joints[f"f_mc_shelf2_e_{lid}_free"][-1] == joints[f"f_mc_shelf2_e_{base}_free"][-1]


@pytest.mark.skipif(not Path(paths.OBJECTS).is_dir(), reason="Requires the installed scene pack")
@pytest.mark.parametrize(
    "name, lid, threshold",
    [
        ("face_cream_3", "cap", 6.0),
        ("contact_lens_case_2", "right_cap", 4.0),
        ("contact_lens_case_2", "left_cap", 4.0),
    ],
)
def test_bathroom_lid_releases_only_above_the_rated_pull(name, lid, threshold):
    asset = Asset(name)
    prefix = name + "_"
    # Fixture holds the container fixed. Its lids keep their free joints.
    bodies = re.sub(r"<freejoint [^>]*?/>", "", asset.body_xml(fixed=False), count=1)
    welds = asset.meta["equality"].replace("{P}", prefix)
    model = mujoco.MjModel.from_xml_string(
        head(dict(sleep=True, sleep_tolerance=0.005))
        + f"""
        <asset>{asset.asset_xml}</asset>
        <worldbody>{bodies}</worldbody>
        <equality>{welds}</equality></mujoco>
    """
    )
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    assert not data.ncon
    frames = {prefix + k: dict(v, body=prefix + v["body"]) for k, v in asset.meta["frames"].items()}
    bindings = json.loads(json.dumps(asset.meta["bindings"]).replace("{P}", prefix))
    world = World(model, data, bindings, frames)
    body = model.body(prefix + lid).id
    weld = list(model.eq_obj2id).index(body)
    plug = next(p for p in world.behaviors.values() if p._bind["weld"] == model.equality(weld).name)
    world.advance(800)
    assert data.eq_active[weld] and plug.s["detach_count"] == 0

    # Compensate gravity to test the force through the attachment itself.
    weight = -model.body_mass[body] * model.opt.gravity[2]
    data.xfrc_applied[body, 2] = weight + 0.99 * threshold
    world.advance(100)
    assert data.eq_active[weld]
    data.xfrc_applied[body, 2] = weight + 1.01 * threshold
    world.advance(19)
    assert data.eq_active[weld]
    world.advance()
    assert not data.eq_active[weld] and plug.s["detach_count"] == 1

    # Return to the seat without a relative velocity. Re-engagement must
    # survive gravity after the gripper stops supporting the cap.
    data.xfrc_applied[body, 2] = weight
    world.advance(4)
    joint = model.body_jntadr[body]
    start = model.jnt_qposadr[joint]
    data.joint(joint).qpos[:] = model.qpos0[start : start + 7]
    data.joint(joint).qvel[:] = 0.0
    world.advance(320)
    assert data.eq_active[weld] and plug.s["attach_count"] == 1
    data.xfrc_applied[body, 2] = 0.0
    world.advance(600)
    assert plug.s["seated"] and plug.s["attached"] and plug.s["detach_count"] == 1

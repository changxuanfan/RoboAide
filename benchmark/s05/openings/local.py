import mujoco as mj
import numpy as np

from .openings import START

HAT = "p3_straw_hat_body"
STARTS = {25: {HAT: (3.193, 1.826, 0.595)}, 28: {"craft_abacus_frame": (3.20, 1.885, 0.558)}, **START}


def prepare(b, setup):
    """Pre-settle placement in the real room. Position arguments refer to inertial centres."""
    k = int(setup["service"][-2:])
    m, d = b.model, b.data
    for name, xyz in STARTS.get(k, {}).items():
        i = m.body(name).id
        j = int(m.body_jntadr[i])
        if j < 0 or m.jnt_type[j] != mj.mjtJoint.mjJNT_FREE:
            raise ValueError(name)
        d.joint(j).qpos[:3] += np.array(xyz) - d.xipos[i]
        d.joint(j).qvel[:] = 0
    if k == 5:
        # Move the freestanding table and the complete game together before warmup.
        # Its original exit points toward +X behind the player. Turn the table to
        # face the aisle. The approach is now on the front (west) side.
        old = d.xpos[m.body("craft_table_table").id, :2].copy()
        center = np.array([2.56, 1.94])
        for j in range(m.njnt):
            if m.jnt_type[j] != mj.mjtJoint.mjJNT_FREE:
                continue
            name = m.body(m.jnt_bodyid[j]).name
            q = d.joint(j).qpos
            if name == "craft_stool_stool":
                q[:3] = (2.169, 1.94, 0.002)
            elif name.startswith("bingo_") or name == "craft_table_table":
                q[:2] = center - (q[:2] - old)
                mj.mju_mulQuat(q[3:], np.array([0., 0., 0., 1.]), q[3:].copy())
            else:
                continue
            d.joint(j).qvel[:] = 0.
        # One of the existing 75 balls is already waiting. Leave the original
        # seven played balls on the board and every other ball in the cage.
        base = int(m.body("bingo_cage_base").jntadr[0])
        waiting = int(m.body("bingo_b_29_ball").jntadr[0])
        d.joint(waiting).qpos[:3] = d.joint(base).qpos[:3] + np.array([-.262, 0., .099])
        d.joint(waiting).qvel[:] = 0.
    if k in (23, 24):
        # Shift the freestanding table and everything on it as a unit. Clear
        # one corner by moving the board together with its seven played balls.
        board_load = {f"bingo_b_{n:02d}_ball" for n in (7, 12, 23, 38, 41, 59, 66)}
        for j in np.flatnonzero(m.jnt_type == int(mj.mjtJoint.mjJNT_FREE)):
            n = m.body(m.jnt_bodyid[j]).name
            if n == "craft_table_table" or n.startswith("bingo_"):
                board = n == "bingo_board_board" or n in board_load
                d.joint(int(j)).qpos[0] += .070 - (.076 if board else 0.)
                d.joint(int(j)).qvel[:] = 0.
    if k == 11:
        # A free stool in full view, in front of the child rather than behind.
        j = int(m.body("craft_stool_stool").jntadr[0])
        d.joint(j).qpos[:3] = (2.39, 1.92, 0.002)
        d.joint(j).qvel[:] = 0.
    if k == 28:
        # Red in h21 beside blue in h22; the green and yellow stay in different rows.
        red = m.body("craft_peg_red_peg").id
        board = m.body("craft_pegboard_board").id
        p = d.xpos[board] + d.xmat[board].reshape(3, 3) @ np.array([-.05, .015, .0055])
        d.joint(int(m.body_jntadr[red])).qpos[:3] = p
    if k in (2, 18):
        d.joint(int(m.body("seat_poems_book_spine").jntadr[0])).qpos[:3] = (3.23, 1.88, 0.556)
    mj.mj_forward(m, d)

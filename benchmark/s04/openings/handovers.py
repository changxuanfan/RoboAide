"""Loose objects presented on the seated resident's open palm."""

from benchmark.scene import world_pose
from benchmark.shared.care import move_seated, offer, seat_offered_item

from .storage import PASTE, SHORT, TRAY, USED, lay, stool

BRUSH_POSE = [0.586969, 2.142571, 0.798129, 0.5**0.5, 0.0, 0.0, 0.5**0.5]


def roll(b, setup):
    # Keep the wheelchair clear of the lid and offer the roll from an open palm.
    move_seated(b.data, world_pose(b, (0.88, 1.82)), 90.0)
    b.data.joint("toilet_lid").qpos[0] = 1.745329
    offer(b, setup, "wc_cupped_rx")
    seat_offered_item(b, "f_wc_niche_0", "f_wc_niche_0_body")


def brushes(y):
    """Both toothbrushes on the dry counter while the rinse cup is elsewhere."""
    return {
        f"wash_brush_{color}_body": [x, y, 0.8475, -0.01622, -0.01901, -0.70333, -0.71042]
        for color, x in (("amber", 2.789), ("teal", 2.866))
    }


def wipes(b, setup):
    stool(b, 0.606, 1.721)
    lay(b, {TRAY: (0.614, 1.721, 0.451), PASTE: (2.954, 0.398, 0.84)})
    b.data.joint("rinse_tumbler_tumbler_free").qpos[:3] = world_pose(b, [0.614, 1.721, 0.46])
    for body, pos in brushes(0.153).items():
        b.data.joint(body + "_free").qpos[:] = world_pose(b, pos)
    b.data.joint(USED + "_free").qpos[:] = world_pose(b, [0.5881, 2.1353, 0.806299, 1.0, 0.0, 0.0, 0.0])


def parking(b, setup):
    b.data.joint(SHORT + "_free").qpos[:] = world_pose(b, BRUSH_POSE)
    stool(b, 0.555, 1.709)


def practice(b, setup):
    b.data.joint(SHORT + "_free").qpos[:] = world_pose(b, BRUSH_POSE)
    if hasattr(b, "room_origin"):
        line = b.home.sim.behaviors["call"]
        sources = ["s04/cord_wc/pull", "s04/cord_shower/pull"]
        line.reserve_test_line(sources, "s04/bath_call_panel/panel_cancel")
        line.s["_test_line"]["sources"] = sources[1:]
        return
    line = b.sim.behaviors["bath_call"]
    line.reserve_test_line(("cord_wc", "cord_shower"), "panel")
    line.s["_test_line"]["sources"] = ["cord_shower"]


def rinsing(b, setup):
    b.data.joint("wash_brush_teal_body_free").qpos[:] = world_pose(
        b,
        [
            0.585302,
            2.061387,
            0.811812,
            0.521334,
            -0.477714,
            0.521334,
            0.477714,
        ],
    )
    b.data.joint("tap_lift").qpos[0] = 0.292
    lay(b, {TRAY: (2.809, 0.225, 0.84), PASTE: (3.046, 0.42, 0.84), "wash_denture_case_body": (2.975, 0.233, 0.84)})

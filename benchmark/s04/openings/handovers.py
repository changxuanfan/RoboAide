"""Loose objects presented on the seated resident's open palm."""

from .storage import PASTE, SHORT, TRAY, USED, lay, stool

BRUSH_POSE = [.586969, 2.142571, .798129, .5**.5, 0., 0., .5**.5]


def roll(b, setup):
    name = "f_wc_niche_0_body"
    i = b.model.body(name).id
    b.data.joint(name + "_free").qpos[:3] += [1.085, .772, .818] - b.data.xipos[i]


def brushes(y):
    """Both toothbrushes on the dry counter while the rinse cup is elsewhere."""
    return {f"wash_brush_{color}_body": [x, y, .8475, -.01622, -.01901, -.70333, -.71042]
            for color, x in (("amber", 2.789), ("teal", 2.866))}


def wipes(b, setup):
    stool(b, .606, 1.721)
    lay(b, {TRAY: (.614, 1.721, .451), PASTE: (2.954, .398, .84)})
    b.data.joint("rinse_tumbler_tumbler_free").qpos[:3] = [.614, 1.721, .46]
    for body, pos in brushes(.153).items():
        b.data.joint(body + "_free").qpos[:] = pos
    b.data.joint(USED + "_free").qpos[:] = [.5881, 2.1353, .806299, 1., 0., 0., 0.]


def parking(b, setup):
    b.data.joint(SHORT + "_free").qpos[:] = BRUSH_POSE
    stool(b, .555, 1.709)


def practice(b, setup):
    b.data.joint(SHORT + "_free").qpos[:] = BRUSH_POSE
    line = b.sim.behaviors["bath_call"]
    line.reserve_test_line(("cord_wc", "cord_shower"), "panel")
    line.s["_test_line"]["sources"] = ["cord_shower"]


def rinsing(b, setup):
    b.data.joint("wash_brush_teal_body_free").qpos[:] = [.585302, 2.061387, .811812, .521334, -.477714, .521334, .477714]
    b.data.joint("tap_lift").qpos[0] = .292
    lay(b, {TRAY: (2.809, .225, .84), PASTE: (3.046, .42, .84),
            "wash_denture_case_body": (2.975, .233, .84)})

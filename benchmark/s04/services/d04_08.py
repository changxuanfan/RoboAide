"""Return the used brush and paste and leave a usable denture-case landing."""

import mujoco
import numpy as np

from benchmark.services.measure import local, upright

from .care import guarded
from .checks import Monitor, device
from .geometry import Bearing, bodies, bounds, collider_bounds

SCENE_STATE = "wheelchair"
SETUP = {"settle_s": 1.5}
TEAL = "wash_brush_teal_body"
AMBER = "wash_brush_amber_body"
CUP = "rinse_tumbler_tumbler"
PASTE = "wash_toothpaste_body"
TRAY = "daily_rinse_dish_body"


def prepare(b, setup):
    m, d = b.model, b.data
    d.joint(TRAY + "_free").qpos[:2] = [2.805, .388]
    d.joint(PASTE + "_free").qpos[:3] = [3.04, .365, .8403]
    q = d.joint(TEAL + "_free").qpos
    q[:3] = [2.785, .205, .860]
    q[3:] = [.5**.5, 0., .5**.5, 0.]
    d.joint("tap_lift").qpos[0] = .292
    mujoco.mj_forward(m, d)
    q[2] += .84035 - bounds(b, collider_bounds(b, TEAL))[0][2]


class Tidy(Monitor):
    def __init__(self, b, setup):
        super().__init__(b, setup)
        top = bodies(b.model, "vanity_top")
        self.protected = [b.model.body(n).id for n in (AMBER, "reading_glasses_frame_01_obj_00", CUP)]
        self.state["origin"] = b.data.xpos[self.protected].tolist()
        self.state["orientation"] = b.data.xquat[self.protected].tolist()
        # Other movable geometry can obstruct the landing even with the tray clear.
        m = b.model
        roots = m.body_rootid[m.geom_bodyid]
        joints = m.body_jntadr[roots]
        self.obstacles = np.flatnonzero(
            ((m.geom_contype != 0) | (m.geom_conaffinity != 0))
            & (joints >= 0) & (m.jnt_type[joints] == mujoco.mjtJoint.mjJNT_FREE)
            & ~np.isin(roots, [m.body(n).id for n in (PASTE, TRAY)]))
        self.obstacle_boxes = m.geom_aabb[self.obstacles]
        self.items = (Bearing(b, TEAL, CUP), Bearing(b, AMBER, CUP),
                      Bearing(b, CUP, top, contents=(TEAL, AMBER)),
                      Bearing(b, PASTE, TRAY), Bearing(b, TRAY, top, contents=(PASTE,)))

        self.shape = collider_bounds(b, TRAY, PASTE)
        if not device(b, "vanity_basin")["tap_open"]:
            raise ValueError("The brushing opening requires a running tap")

    def check(self, b):
        w = device(b, "vanity_basin")
        d = b.data
        # Allow rearrangement within the drawer and normal motion of the drawer itself.
        dx, dy, dz = d.body("wash_denture_case_body").xipos - d.body("vanity_drawer_top").xipos
        self.veto(abs(dx) > .19 or abs(dy) > .23 or abs(dz) > .09)
        # Protect usable poses, allowing a brush against their surfaces.
        delta = d.xpos[self.protected] - self.state["origin"]
        dots = (d.xquat[self.protected] * self.state["orientation"]).sum(axis=1)
        self.veto(np.max(np.linalg.norm(delta[:2], axis=1)) > .005 or np.min(abs(dots[:2])) < .999
                  or w["above_mark"] or bool(b.sim.fields["liquid"].floor_patches()))
        if w["tap_open"] or w["sealed"] or w["flow_lps"] > 0 or w["volume_l"] >= .001:
            return False
        brush = local(b, CUP, d.body(TEAL).xpos)
        tube = local(b, TRAY, d.body(PASTE).xpos)
        if not (np.linalg.norm(brush[:2]) < .026 and .0003 < brush[2] < .018
                and abs(tube[0]) < .032 and abs(tube[1]) < .052 and .003 < tube[2] < .010
                and upright(b, TEAL) > .8 and upright(b, PASTE) > .95
                and upright(b, TRAY) > .99 and upright(b, CUP) > .99):
            return False
        lo, hi = bounds(b, self.shape)
        # The measured open case needs a 142 x 136 mm approach on the right deck.
        if any(b.robot.holds(n) for n in ("wash_brush_teal", "wash_toothpaste", "rinse_tumbler", "daily_rinse_dish")):
            return False
        # Project any other intervening movable colliders using conservative boxes.
        obstacles = [] if hi[1] <= .369 else [(lo[0], hi[0])]
        ids = self.obstacles
        basis = d.geom_xmat[ids].reshape(-1, 3, 3)
        center = d.geom_xpos[ids] + np.einsum("bij,bj->bi", basis, self.obstacle_boxes[:, :3])
        ext = np.einsum("bij,bj->bi", abs(basis), self.obstacle_boxes[:, 3:])
        lower, upper = center - ext, center + ext
        for i in np.flatnonzero((upper[:, 2] > .842) & (lower[:, 2] < .920)
                               & (lower[:, 1] < .506) & (upper[:, 1] > .369)
                               & (upper[:, 0] > 2.670) & (lower[:, 0] < 3.135)):
            obstacles.append((lower[i, 0], upper[i, 0]))
        cursor, width = 2.670, 0.
        for a, z in sorted(obstacles):
            width = max(width, a - cursor)
            cursor = max(cursor, z)
        width = max(width, 3.135 - cursor)
        self.readings["front_width_m"] = float(width)
        if not (lo[0] >= 2.670 and hi[0] <= 3.135 and lo[1] >= .150 and hi[1] <= .505 and width >= .142):
            return False
        return all(part.supported(b) for part in self.items)


@guarded
def begin(backend, setup):
    return Tidy(backend, setup)

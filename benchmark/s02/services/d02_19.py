"""A parked cart, all original cargo and a fixed swept wheelchair clearance."""

import numpy as np

from ._d02_controls import Released, contact_set, joint, protected_contacts
from ._d02_table import local_position
from .kitchen import History, service
from .meals import CARGO, CHAIR, TIN_LID, TINS, TROLLEY
from .trolley import HALF_DECK, CartTrip

SCENE_STATE = "old_person_table"
OPTIONS = {}
SETUP = {"settle_s": 0.72}
INITIAL = {}
EPISODES = 1
prepare, _ = service(19)


def bounds(b, geoms):
    shape = b.model.geom_aabb[geoms]
    rotation = b.data.geom_xmat[geoms].reshape(-1, 3, 3)
    center = b.data.geom_xpos[geoms] + np.einsum("nij,nj->ni", rotation, shape[:, :3])
    half = np.einsum("nij,nj->ni", abs(rotation), shape[:, 3:])
    return center - half, center + half


def route(b, chair, solid):
    # The chair is not moved. Use its opening wheels and collision extents to
    # check the passage after backing clear of the table, not a cart threshold.
    axle = (b.data.body("wheelchair_wheel_l").xipos + b.data.body("wheelchair_wheel_r").xipos) / 2
    gs = np.flatnonzero(chair[b.model.geom_bodyid] & solid)
    lo, hi = bounds(b, gs)
    rear = axle[1] - lo[:, 1].min()
    front = hi[:, 1].max() - axle[1]
    half = max(axle[0] - lo[:, 0].min(), hi[:, 0].max() - axle[0])
    x = axle[0]
    # Fixed reverse bend. The axle arcs around (cx,cy); after the quarter
    # turn it lies at (cx,cy-radius) pointing west. For each corner (a,b)
    # relative to this center, the horizontal coordinates are
    # (a*cos(t)-b*sin(t), a*sin(t)+b*cos(t)), with 0 <= t <= pi/2.
    # Clipping the two coefficients at zero and taking their hypotenuse
    # bounds each coordinate for ALL angles, not just a few samples.
    radius = 0.143
    cy = 1.285
    cx = x + radius
    y = cy - radius
    xp = np.maximum(hi[:, 0] - cx, 0.0)
    xm = np.maximum(cx - lo[:, 0], 0.0)
    yp = np.maximum(hi[:, 1] - axle[1], 0.0)
    ym = np.maximum(axle[1] - lo[:, 1], 0.0)
    return np.array(
        [
            [x - half, cy - rear, x + half, 1.31 + front],
            [
                cx - np.hypot(xm, yp).max(),
                cy - np.hypot(xm, ym).max(),
                cx + np.hypot(xp, ym).max(),
                cy + np.hypot(xp, yp).max(),
            ],
            [1.60 - front, y - half, cx + rear, y + half],
        ]
    )


class Delivery(Released, CartTrip, History):
    controls = {19: ("trolley_", "oven_", "north_sink_door_", *CARGO, TIN_LID)}

    def baseline(self, b):
        self.chair = protected_contacts(b, ("wheelchair_",))
        solids = (b.model.geom_contype != 0) | (b.model.geom_conaffinity != 0)
        self.remaining = np.flatnonzero(solids & ~(self.chair | self.patient)[b.model.geom_bodyid])
        self.corridor = route(b, self.chair, solids)
        self.food = [b.model.body(k).id for k in CARGO]
        return dict(
            cart=self.x(b, TROLLEY)[:2].tolist(),
            rot=b.data.body(TROLLEY).xquat.tolist(),
            chair=b.data.body(CHAIR).xquat.tolist(),
            tiers=[local_position(b, k, TROLLEY)[2] for k in CARGO],
        )

    def clearance(self, b):
        lo, hi = bounds(b, self.remaining)
        # Signed separating gap per prism. Touching or intruding geometry fails.
        result = []
        for x0, y0, x1, y1 in self.corridor:
            distance = np.maximum.reduce((lo[:, 0] - x1, x0 - hi[:, 0], lo[:, 1] - y1, y0 - hi[:, 1]))
            distance = np.where((hi[:, 2] > 0.012) & (lo[:, 2] < 1.45), distance, np.inf)
            k = int(np.argmin(distance))
            result.append((float(distance[k]), int(self.remaining[k])))
        return result

    def supported(self, b, item, surfaces):
        if item == TIN_LID and TINS[0] in surfaces:
            cap, tin = b.data.body(TIN_LID), b.data.body(TINS[0])
            relative = tin.xmat.reshape(3, 3).T @ (cap.xpos - tin.xpos)
            return (
                b.data.eq_active[b.model.equality("tea_tin_s2_lid_01_obj_00_fit").id]
                and np.linalg.norm(relative - [0.004134, -0.000155, 0.1405]) < 0.003
                and abs(cap.xquat @ tin.xquat) > 0.999
            )
        return super().supported(b, item, surfaces)

    def check(self, b):
        s = self.state["opening"]
        cart = b.data.body(TROLLEY)
        ok, bad = super().check(b)
        offset = cart.xipos[:2] - s["cart"]
        load = (b.data.xipos[self.food] - cart.xpos) @ cart.xmat.reshape(3, 3)
        bad |= (
            contact_set(b, self.chair, self.robot_links)
            or not self.supported(b, TIN_LID, [TINS[0]])
            or abs(b.data.body(CHAIR).xquat @ s["chair"]) < 0.99995
            or any(joint(b, "wheelchair_shoe_" + side) < 0.009 for side in "lr")
            or np.any(abs(load[:, :2]) > HALF_DECK)
            or np.any(abs(load[:, 2] - s["tiers"]) > 0.03)
        )
        ok = (
            ok
            and -0.35 <= offset[0] <= -0.26
            and abs(offset[1]) < 0.04
            and abs(cart.xquat @ s["rot"]) > 0.999
            and np.linalg.norm(b.data.cvel[b.model.body(TROLLEY).id]) < 0.015
            and all(gap >= 0.012 for gap, _ in self.clearance(b))
        )
        return bool(ok), bool(bad)


def begin(backend, setup):
    return Delivery(19, backend, setup)

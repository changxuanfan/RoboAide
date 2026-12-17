"""One named object, one right palm. Authorization does not permit pushing the person."""

import mujoco
import numpy as np

from roboaide.physics import contacts

from ._d02_controls import Released, contact_set, protected_contacts
from .kitchen import History, vertical
from .meals import BOWL, DUMPLING, GARLIC, PRESS, SPARE

PLACE_SPOON = "spoon_nv_b01_body"
WRIST = "p_wrist.R"
FINGER = "p_finger3-1.R"
TARGET = {10: "spoon_body", 11: DUMPLING, 22: GARLIC}


def exchange_phase(phase, giving, palm, robot, touching, at_destination):
    """A causal sequence of signed reactions. A missing handover cannot be repaired later."""
    if phase == "lost":
        return phase
    if giving:
        if phase == "opening":
            if palm > 0.05:
                return "lost"
            return "carry" if touching and robot > 0.8 else phase
        if phase == "carry":
            if not touching:
                return "lost"
            if palm > 0.05 and robot > 0.05:
                return "overlap"
        if phase == "overlap" and not touching:
            return "delivered" if palm > 0.8 else "lost"
        if phase == "delivered" and palm < 0.05:
            return "lost"
        return phase
    if phase == "opening":
        if touching and palm > 0.05 and robot > 0.05:
            return "overlap"
        return "lost" if palm < 0.5 else phase
    if phase == "overlap":
        if palm < 0.5 and (not touching or robot < 0.5):
            return "lost"
        if palm < 0.05 and touching and robot > 0.8:
            return "carry"
    if phase == "carry" and not touching:
        return "delivered" if at_destination else "lost"
    return phase


class Exchange(Released, History):
    controls = {
        10: (TARGET[10], PLACE_SPOON, "mat_n_body"),
        11: (DUMPLING, BOWL, SPARE),
        22: (GARLIC, "garlic_press_steel_", "west_drawer_a2", "west_drawer_b1"),
    }

    def baseline(self, b):
        self.item = TARGET[self.n]
        self.weight = float(b.model.body(self.item).mass[0]) * -b.model.opt.gravity[2]
        self.robots = tuple(b.model.body(i).name for i in b.robot_bodies)
        self.robot_mask = protected_contacts(b, (self.item,))
        self.protected = {10: (PLACE_SPOON, "mat_n_body"), 11: (SPARE,), 22: ()}[self.n]
        self.guard = protected_contacts(b, self.protected)
        self.wrist_table = protected_contacts(b, (WRIST, "table_table"))
        if self.n == 22:
            self.presses = protected_contacts(b, ("garlic_press_",))
        self.item_id = b.model.body(self.item).id
        self.state.update(phase="opening", lost=False)
        return dict(
            finger=self.x(b, FINGER).tolist(),
            palm=self.palm_load(b),
            wrist=self.x(b, WRIST).tolist(),
            fixed={k: self.x(b, k).tolist() for k in self.protected},
        )

    def palm_load(self, b):
        return vertical(b, self.item, self.palm) / self.weight

    def hand_surface_load(self, b):
        # Sum unsigned reactions: opposite pulls must not cancel at the wrist and edge.
        table = contacts.table(b.model, b.data)
        load = 0.0
        for i in table.rows_between(self.robot_mask, self.wrist_table):
            if table.active[i]:
                load += abs(table.frame[i, 2::3] @ table.force(i)[:3])
        return load / self.weight

    def sample(self, b):
        if "opening" in self.state:
            s = self.state
            hand = self.palm_load(b)
            robot = vertical(b, self.item, self.robots) / self.weight
            grasp = contact_set(b, self.robot_mask, self.robot_links)
            if hand > 0.05:
                twist = np.zeros(6)
                mujoco.mj_objectVelocity(b.model, b.data, mujoco.mjtObj.mjOBJ_BODY, self.item_id, twist, 0)
                if np.linalg.norm(twist[3:]) > 0.16 or hand > 3.0 or self.hand_surface_load(b) > 0.25:
                    s["lost"] = True
            dest = BOWL if self.n == 11 else "board_west_body"
            landed = (
                self.n != 10 and not grasp and s["phase"] == "carry" and self.supported(b, self.item, [dest])
            )
            s["phase"] = exchange_phase(s["phase"], self.n == 10, hand, robot, grasp, landed)
            s["lost"] |= s["phase"] == "lost"
            if self.n != 10 and s["phase"] == "delivered" and contact_set(b, self.robot_mask, self.patient):
                s["lost"] = True
        super().sample(b)

    def check(self, b):
        ok, bad = self.endpoint(b)
        return ok and self.state["phase"] == "delivered", bad

    def endpoint(self, b):
        s = self.state
        start = s["opening"]
        bad = s["lost"] or np.linalg.norm(self.x(b, WRIST) - start["wrist"]) > 0.012
        bad |= np.linalg.norm(self.x(b, FINGER) - start["finger"]) > 0.015
        bad |= contact_set(b, self.guard, self.robot_links)
        bad |= any(np.linalg.norm(self.x(b, k) - x) > 0.005 for k, x in start["fixed"].items())
        h = self.palm_load(b)
        if self.n == 10:
            wrist = self.x(b, WRIST)
            shaft = b.data.body(self.item).xmat.reshape(3, 3)[:, 0]
            arm = self.x(b, FINGER) - wrist
            clear = self.hand_surface_load(b) < 0.05
            ok = (
                0.95 <= h <= 1.05
                and clear
                and abs(shaft @ arm) < 0.38 * np.linalg.norm(arm)
                and np.linalg.norm(self.x(b, self.item) - wrist) < 0.10
                and self.supported(b, PLACE_SPOON, ["mat_n_body"])
            )
        elif self.n == 11:
            x, y, _ = self.x(b, BOWL)
            ok = (
                3.5 < x < 3.85
                and 2.41 < y < 2.84
                and self.supported(b, self.item, [BOWL])
                and self.supported(b, BOWL, ["table_table"])
                and b.data.body(BOWL).xmat[8] > 0.96
                and abs(h) < 0.05
            )
        else:
            # This steel press is one rigid mesh, not an articulated crushing model.
            # Keep the bulb away from the whole tool, including its jaw end.
            bad |= contact_set(b, self.robot_mask, self.presses)
            bad |= np.linalg.norm(self.x(b, PRESS) - self.x(b, GARLIC)) < 0.145
            ok, unsafe = super().check(b)
            ok &= np.linalg.norm(self.x(b, PRESS)[:2] - self.x(b, "board_west_body")[:2]) < 0.35
            ok &= abs(h) < 0.05
            bad |= unsafe
        if self.n != 10:
            bad |= start["palm"] < 0.95
        return bool(ok), bool(bad)


def arrange(n, b, setup):
    import mujoco

    from .kitchen import place, prepare

    mujoco.mj_forward(b.model, b.data)
    if n == 10:
        # The extended-hand room has no default diner setting. Use the same model
        # of placemat and resident spoon as the ordinary dining room.
        place(b, "mat_n_body", (3.771, 2.552, 0.770))
        place(b, PLACE_SPOON, (3.819, 2.564, 0.793))
        place(b, TARGET[10], (4.167, 2.69, 0.769))
    elif n == 11:
        place(b, DUMPLING, (3.990, 2.451, 0.833))
        place(b, BOWL, (3.673, 2.665, 0.796))
        place(b, SPARE, (3.88, 2.667, 0.805))
    else:
        prepare(n, b, setup)
    mujoco.mj_forward(b.model, b.data)

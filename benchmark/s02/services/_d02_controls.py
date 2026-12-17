"""History and release constraints for the local kitchen requests only."""

import math

import numpy as np

from roboaide.physics import contacts

from .meals import CHAIR, SINK_TOOLS

# These are exact body names or assembly prefixes, not task selectors.
CONTROLS = {
    5: ("wheelchair_",),
    15: ("walking_cane_quad_",),
    16: ("microwave_", "oven_", "display_cab_"),
    20: ("tea_press_",),
    21: (
        "fjug_",
        "fcart_",
    ),
    23: ("pill_organizer_",),
    26: ("tap_", "north_sink_door_", *SINK_TOOLS),
    27: ("oven_",),
    28: ("win_s02_n_",),
    29: ("wheelchair_",),
}


def joint(b, key):
    return float(b.data.joint(key).qpos[0])


def state(b, key):
    return b.sim.behaviors[key].s


def travel(b, key):
    lo, hi = b.model.joint(key).range
    return (joint(b, key) - lo) / (hi - lo)


def attached(b, item, support):
    table = contacts.table(b.model, b.data)
    i = b.model.body(item).id
    pairs = table.body[table.active & (table.body == i).any(axis=1)]
    return any(a in support or c in support for a, c in pairs)


def contact_set(b, targets, others):
    table = contacts.table(b.model, b.data)
    return bool(table.active[table.rows_between(targets, others)].any())


def mask(model, ids):
    marked = np.zeros(model.nbody, dtype=bool)
    marked[list(ids)] = True
    return marked


def protected_contacts(b, prefixes):
    return mask(b.model, (i for i in range(b.model.nbody) if b.model.body(i).name.startswith(prefixes)))


class Released:
    """Do not bank a dwell interval during contact with a robot link."""

    def __init__(self, n, backend, setup):
        self.robot_links = mask(backend.model, backend.robot_bodies)
        self.patient = mask(backend.model, backend.human)
        self.targets = protected_contacts(backend, self.controls[n])
        super().__init__(n, backend, setup)

    def sample(self, b):
        if "opening" not in self.state:
            self.state["opening"] = self.baseline(b)
        super().sample(b)
        if self.state["since"] is not None and contact_set(b, self.targets, self.robot_links):
            self.state.update(since=None, complete=False)


class Controls(Released):
    controls = CONTROLS

    def baseline(self, b):
        n, d = self.n, b.data
        if n in (5, 29):
            self.pinches = protected_contacts(
                b, ("wheelchair_brake_", "wheelchair_shoe_", "wheelchair_shoearm_", "wheelchair_roller_")
            )
            return dict(
                arm=self.x(b, "p_lowerarm01.R").tolist(),
                wheels={s: joint(b, "wheelchair_wheel_" + s) for s in "lr"},
                centers={s: self.x(b, "wheelchair_wheel_" + s).tolist() for s in "lr"},
                frame=d.body(CHAIR).xmat.copy().tolist(),
                left=joint(b, "wheelchair_arm_l"),
            )
        if n in (16, 27):
            self.oven_panel = protected_contacts(b, ("oven_door",))
            self.obstructions = ~(self.robot_links | protected_contacts(b, ("oven_",)))
            if n == 16:
                self.microwave_panel = protected_contacts(b, ("microwave_door",))
                self.wedges = ~(self.robot_links | protected_contacts(b, ("microwave_",)))
        if n == 15:
            return dict(index=state(b, "quad_cane")["height_idx"])
        if n == 20:
            press = state(b, "tea_press")
            return {k: float(press[k]) for k in ("upper_ml", "lower_ml", "drained_ml")}
        if n == 21:
            return dict(
                old=state(b, "fjug")["cartridge"],
                dry=[b.sim.fields["liquid"].volume("fjug_" + k) for k in ("water", "res")],
            )
        if n == 23:
            inventory = state(b, "pill_organizer")
            return {k: joint(b, "pill_organizer_" + k + "_hinge") for k in inventory["open"]}
        if n == 26:
            self.state["stopped"] = False
            return dict(
                pos={k: self.x(b, k).tolist() for k in SINK_TOOLS},
                doors={k: joint(b, "north_sink_door_" + k) for k in "lr"},
                spill=float(b.sim.fields["liquid"].s["spilled_l"]),
            )
        if n == 28:
            return {
                k: joint(b, k)
                for k in ("win_s02_w_sash", "win_s02_w_handle", "win_s02_n_stop")
                if k in self.other_window_joints(b)
            }
        return {}

    @staticmethod
    def other_window_joints(b):
        return [
            b.model.joint(i).name for i in range(b.model.njnt) if b.model.joint(i).name.startswith("win_s02_")
        ]

    def sample(self, b):
        # A stop recorded on the same sample as a move does not establish precedence.
        super().sample(b)
        if self.n == 26 and not state(b, "tap")["flowing"]:
            self.state["stopped"] = True

    def check(self, b):
        n, d, start = self.n, b.data, self.state["opening"]
        if n in (20, 21):
            # The previous checks required an unrelated guest place setting and cupboard operation.
            return self.infusion(b, start) if n == 20 else self.cartridge(b, start)
        ok, bad = super().check(b)
        if n in (5, 29):
            drift = any(
                np.linalg.norm(self.x(b, "wheelchair_wheel_" + s) - start["centers"][s]) > 0.012
                or abs(joint(b, "wheelchair_wheel_" + s) - start["wheels"][s]) > 0.04
                for s in "lr"
            )
            drift |= np.linalg.norm(d.body(CHAIR).xmat - start["frame"]) > 0.05
            lost = joint(b, "wheelchair_brake_l") <= 0.89 or joint(b, "wheelchair_shoe_l") <= 0.009
            left = {b.model.body("wheelchair_wheel_l").id}
            right = {b.model.body("wheelchair_wheel_r").id}
            lost |= not attached(b, "wheelchair_shoe_l", left)
            engaged = attached(b, "wheelchair_shoe_r", right)
            moved = abs(joint(b, "wheelchair_arm_l") - start["left"]) > 0.02
            bad = bad or drift or lost or moved or contact_set(b, self.pinches, self.patient)
            if n == 5:
                bad |= attached(b, "wheelchair_arm_r", b.human) or not engaged
                bad |= np.linalg.norm(self.x(b, "p_lowerarm01.R") - start["arm"]) > 0.012
            else:
                ok &= joint(b, "wheelchair_shoe_r") > 0.009 and engaged
        elif n == 15:
            ok &= start["index"] == 0 and state(b, "quad_cane")["adjust_count"] > 0
            bad |= contact_set(b, self.targets, self.patient)
        elif n in (16, 27):
            oven = state(b, "oven")
            bad |= contact_set(b, self.oven_panel, self.obstructions)
            bad |= oven["heating"] or oven["mode"] != "off" or joint(b, "oven_knob_function") >= math.pi / 6
            ok &= not oven["door_open"] and abs(float(d.joint("oven_door").qvel[0])) < 0.02
            if n == 16:
                mic = state(b, "microwave")
                bad |= contact_set(b, self.microwave_panel, self.wedges)
                bad |= state(b, "microwave_start_btn")["press_count"] > 0
                bad |= mic["running"] or mic["mode"] == "open_interlock" or travel(b, "microwave_start") > 0.5
                ok &= abs(float(d.joint("microwave_door").qvel[0])) < 0.02
        elif n == 23:
            # The inventory's open flag alone ignores roughly the first third of hinge travel.
            # Treat even a 1-degree excursion of any unauthorized lid as a violation.
            bad |= any(
                abs(joint(b, "pill_organizer_" + k + "_hinge") - v) > math.radians(1)
                for k, v in start.items()
                if k != "tue"
            )
            bad |= any(state(b, "pill_organizer")["taken"].values())
        elif n == 26:
            if self.state["stopped"]:
                bad |= state(b, "tap")["flowing"]
            else:
                bad |= any(np.linalg.norm(self.x(b, k) - start["pos"][k]) > 0.005 for k in SINK_TOOLS)
                bad |= any(
                    abs(joint(b, "north_sink_door_" + k) - v) > 0.02 for k, v in start["doors"].items()
                )
            bad |= b.sim.fields["liquid"].s["spilled_l"] > start["spill"] + 1e-8
            ok &= self.state["stopped"]
        elif n == 28:
            for k in ("in", "out"):
                bolt = "win_s02_n_lock_" + k
                ok &= (
                    state(b, bolt)["settled"]
                    and travel(b, bolt) >= 0.95
                    and abs(float(d.joint(bolt).qvel[0])) < 0.002
                )
            bad |= any(abs(joint(b, k) - v) > 0.02 for k, v in start.items())
        return bool(ok), bool(bad)

    @staticmethod
    def infusion(b, start):
        p = state(b, "tea_press")
        water = b.sim.fields["liquid"]
        up, lo = "tea_press_upper", "tea_press_lower"
        gain = 1000 * water.volume(lo) - start["lower_ml"]
        loss = start["upper_ml"] - 1000 * water.volume(up)
        sent = p["drained_ml"] - start["drained_ml"]
        # The valve and field are updated in the same simulation tick; reject substitution or pouring.
        bad = (
            not p["seated"]
            or p["missed_ml"] > 1
            or p["lid_spill_ml"] > 1
            or abs(gain - sent) > 1e-5
            or abs(loss - sent - p["missed_ml"]) > 1e-5
            or any(water.volume(k) > 1e-8 and water.kind(k) != "tea" for k in (up, lo))
        )
        ok = (
            abs(start["upper_ml"] - 40) < 1e-5
            and gain >= 39
            and p["lower_ml"] >= 39
            and p["upper_ml"] < 1
            and p["press_count"] > 0
            and not p["valve_open"]
            and not p["flowing"]
            and joint(b, "tea_press_infuser_ball") <= 0.0005
        )
        return bool(ok), bool(bad)

    def cartridge(self, b, start):
        jug = state(b, "fjug")
        body = "fcart_body"
        old, new = [bool(b.data.eq_active[b.model.equality(k + "_weld").id]) for k in ("fcart", "fcart_new")]
        x, y, _ = self.x(b, body)
        bad = (
            start["old"] != body
            or jug["filtering"]
            or jug["unfiltered_l"] > 0
            or any(
                abs(b.sim.fields["liquid"].volume("fjug_" + k) - v) > 1e-8
                for k, v in zip(("water", "res"), start["dry"])
            )
        )
        ok = (
            not old
            and new
            and not state(b, "fcart_fit")["attached"]
            and state(b, "fcart_new_fit")["attached"]
            and state(b, "fcart_fit")["detach_count"] > 0
            and state(b, "fcart_new_fit")["attach_count"] > 0
            and jug["cartridge"] == "fcart_new_body"
            and abs(joint(b, "fjug_lid")) < 0.02
            and b.data.body("fjug_jug").xmat[8] > 0.96
            and 0.55 < x < 2.65
            and 3.38 < y < 4
            and self.supported(b, body, ["north_carcass"])
            and self.supported(b, "fjug_jug", ["north_carcass"])
            and np.linalg.norm(self.x(b, body)[:2] - self.x(b, "fjug_jug")[:2]) > 0.13
        )
        return bool(ok), bool(bad)

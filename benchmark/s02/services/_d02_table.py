"""Released local table, cold-storage and counter outcomes; no HOME imports."""

import numpy as np

from roboaide.physics import contacts

from . import meals as a
from ._d02_controls import Released, contact_set, joint, protected_contacts, state

GUEST_CUPS = a.CUPS[:2]
GUEST_SPOONS = a.SPOONS[1:3]
SETTING = tuple(name + "_old_person_body" for name in ("mat", "bowl", "spoon", "glass", "napkin"))
PRESET = (GUEST_CUPS[0], GUEST_SPOONS[1])
# The table is fixed. Local +x is the seated diner's right, reversed from a robot at the far end.
CONTROLS = {
    2: ("hawthorn_jam_", "jar_cap_hawthorn_jam", a.ROLL, "bowl_old_person_body"),
    4: (a.ROLL, a.TREAT, a.PLATES[0], "bowl_old_person_body"),
    6: ("fridge_", a.DUMPLING, a.RICE),
    9: ("kettle_", a.CITRUS, a.HONEY, a.PLATES[0], *GUEST_CUPS, GUEST_SPOONS[0]),
    12: (a.RED, a.CRACKER, a.SUN, a.CAKE, *a.PLATES[:2]),
    13: (a.TROLLEY, *a.CARGO, a.TIN_LID, a.ROLL, a.BOWL, GUEST_SPOONS[0]),
    14: ("egg_slicer_wire_", "boiled_egg_peeled_", *a.PLATES[:2], *GUEST_SPOONS, "fridge_"),
    17: ("dishwasher_", *a.DW, *a.SINK_TOOLS, a.SPARE, a.SECOND),
    18: ("fridge_", a.HONEY, a.MILK, a.OATS, a.BOWL, GUEST_SPOONS[0]),
    24: (*GUEST_CUPS, *GUEST_SPOONS, *SETTING),
    25: ("fridge_", a.DUMPLING, a.RICE, a.BOWL),
    30: ("fridge_", a.DUMPLING, a.RICE, a.MILK),
}


def local_position(b, name, base):
    obj = b.data.body(base)
    return obj.xmat.reshape(3, 3).T @ (b.data.body(name).xipos - obj.xpos)


def on_tray(b, name, start):
    u = local_position(b, name, "fridge_drawer_1")
    # Test travel relative to the moving drawer, not the opening world frame.
    return abs(u[2] - start[2]) < 0.045 and np.linalg.norm(u[:2] - start[:2]) < 0.095


def any_load(b, support):
    m = b.model
    t = contacts.table(m, b.data)
    i = m.body(support).id
    for k in np.flatnonzero(t.active & (t.body == i).any(axis=1)):
        left, right = t.body[k]
        if left == i:
            other = right
        else:
            other = left
        if b.data.xipos[other, 2] > b.data.xipos[i, 2] - 0.003:
            return True
    return False


class Table(Released):
    controls = CONTROLS

    def sample(self, b):
        # A controlled placement lower than its source is not proved by an endpoint.
        # Keep this local veto even though the independent global monitor still applies.
        if self.n in (6, 13, 14, 18, 30):
            s = self.state
            if "landing" not in s:
                tracked = {
                    6: (a.RICE, a.DUMPLING),
                    13: (a.BOWL, a.SPOONS[1]),
                    14: a.SLICES,
                    18: (a.OATS,),
                    30: (a.RICE, a.DUMPLING),
                }
                self.transit = np.array([b.model.body(k).id for k in tracked[self.n]])
                s["landing"] = dict(
                    last=b.data.xipos[self.transit].tolist(),
                    vz=[0.0] * len(self.transit),
                    free=[0] * len(self.transit),
                    max_free=0,
                    peak_step=0.0,
                    peak_sink=0.0,
                )
                if self.n in (6, 30):
                    self.eggs = np.array([b.model.body(k).id for k in ("egg_3_body", "egg_4_body")])
                    s["egg_up"] = b.data.xmat[self.eggs, 6:9].tolist()
                    s["max_egg_deg"] = 0.0
            else:
                record = s["landing"]
                dt = b.model.opt.timestep
                pos = b.data.xipos[self.transit]
                delta = pos - record["last"]
                vz = delta[:, 2] / dt
                # Do not confuse a gently lowered object with forty consecutive ms
                # of ballistic descent. Also reject trajectory discontinuities.
                ballistic = (vz < -0.02) & ((vz - record["vz"]) / dt < -7.0)
                streak = np.where(ballistic, np.asarray(record["free"]) + 1, 0)
                record.update(
                    last=pos.tolist(),
                    vz=vz.tolist(),
                    free=streak.tolist(),
                    max_free=max(record["max_free"], int(streak.max())),
                    peak_step=max(record["peak_step"], float(np.linalg.norm(delta, axis=1).max())),
                    peak_sink=max(record["peak_sink"], float(-vz.min())),
                )
                if (
                    record["max_free"] * dt >= 0.04
                    or record["peak_step"] > 0.005
                    or record["peak_sink"] > 0.75
                ):
                    s["unsafe"] = True
                if self.n in (6, 30):
                    cosine = np.sum(b.data.xmat[self.eggs, 6:9] * s["egg_up"], axis=1)
                    s["max_egg_deg"] = max(
                        s["max_egg_deg"], float(np.degrees(np.arccos(np.clip(cosine.min(), -1, 1))))
                    )
                    if s["max_egg_deg"] > 20:
                        s["unsafe"] = True
        super().sample(b)

    def baseline(self, b):
        n = self.n
        # A load recovered from the floor must not qualify. Use true body contact
        # positions so the shell's walls do not count as floor.
        self.shell = protected_contacts(b, ("s02_shell",))
        self.payloads = protected_contacts(b, tuple(k for k in self.controls[n] if not k.endswith("_")))
        if n in (6, 14, 18, 25, 30):
            self.products = protected_contacts(
                b, (a.RICE, a.DUMPLING, a.MILK, "scallion_pancake_om_001_body")
            )
            self.fridge = protected_contacts(b, ("fridge_",))
        if n in (6, 25):
            names = (a.DUMPLING, a.RICE) if n == 6 else (a.RICE,)
            return {q: local_position(b, q, "fridge_drawer_1").tolist() for q in names}
        if n in (9, 14, 18, 24):
            fixed = (*PRESET, *SETTING) if n == 24 else ("spoon_old_person_body",)
            self.unchanged = protected_contacts(b, fixed)
            x = {k: [self.x(b, k).tolist(), b.data.body(k).xquat.tolist()] for k in fixed}
            if n == 9:
                x["vol"] = float(state(b, "kettle")["volume_l"])
            return x
        if n == 13:
            return {q: local_position(b, q, a.TROLLEY).tolist() for q in a.CARGO if q not in a.TINS}
        if n == 17:
            self.wet = protected_contacts(b, a.SINK_TOOLS)
            self.clean = protected_contacts(b, (*a.DW, a.SECOND, a.SPARE))
        return {}

    def preserved(self, b):
        if contact_set(b, self.unchanged, self.robot_links):
            return False
        for name, pair in self.state["opening"].items():
            if name == "vol":
                continue
            x, q = pair
            # Guard both tipping and lifting. A sign change of the quaternion is not rotation.
            if np.linalg.norm(self.x(b, name) - x) > 0.005 or abs(np.dot(b.data.body(name).xquat, q)) < 0.999:
                return False
        return True

    def check(self, b):
        n, d, opening = self.n, b.data, self.state["opening"]
        ok, bad = super().check(b)
        table = contacts.table(b.model, d)
        rows = table.rows_between(self.payloads, self.shell)
        bad |= bool(np.any(table.active[rows] & (table.pos[rows, 2] < 0.015)))
        if n in (6, 14, 18, 25, 30):
            # An abnormal collision of a package with a front is a veto, never support.
            for row in table.rows_between(self.products, self.fridge):
                if table.active[row] and (table.dist[row] < -0.003 or table.normal(row) > 80.0):
                    bad = True

        def upright(k):
            return d.body(k).xmat[8] > 0.96

        def far(k):
            x, y, _ = self.x(b, k)
            return 3.61 < x < 4.14 and 3.00 < y < 3.29 and self.supported(b, k, ["mat_n_body"])

        def work(k):
            x, y, _ = self.x(b, k)
            return 0.1 < x < 0.58 and 1.65 < y < 2.57 and self.supported(b, k, ["west_carcass"])

        if n in (9, 14, 18, 24):
            bad |= not self.preserved(b)
        if n == 2:
            # A breakfast place setting was not requested.
            jar = state(b, "hawthorn_jam_jar")
            bad |= d.body(a.JAM).xmat[8] < 0.80
            ok = (
                state(b, "hawthorn_jam_jar_seal")["loosened"]
                and jar["engaged"]
                and d.body(a.JAM).xmat[8] > 0.97
                and self.supported(b, a.JAM, ["west_carcass"])
                and self.supported(b, a.ROLL, ["bowl_old_person_body"])
            )
        elif n == 4:
            # The staged plate, not any of the same-shaped pieces on the shelf.
            ok = (
                far(a.PLATES[0])
                and upright(a.PLATES[0])
                and self.supported(b, a.ROLL, [a.PLATES[0]])
                and self.supported(b, a.TREAT, ["bowl_old_person_body"])
            )
            ok &= np.linalg.norm(self.x(b, a.TREAT)[:2] - self.x(b, "bowl_old_person_body")[:2]) < 0.047
            ok &= np.linalg.norm(self.x(b, a.ROLL)[:2] - self.x(b, a.PLATES[0])[:2]) < 0.062
        elif n in (6, 25):
            bad |= any(not on_tray(b, k, p) for k, p in opening.items())
            if n == 25:
                x, y, _ = self.x(b, a.BOWL)
                ok = (
                    all(abs(joint(b, "fridge_drawer_" + k)) < 0.02 for k in "13")
                    and state(b, "fridge")["freezer_sealed"]
                    and self.supported(b, a.RICE, ["fridge_drawer_1"])
                    and self.supported(b, a.DUMPLING, [a.BOWL])
                    and self.supported(b, a.BOWL, ["peninsula_carcass"])
                    and 1.75 < x < 2.64
                    and 1.86 < y < 3.30
                    and upright(a.BOWL)
                )
        elif n == 9:
            kettle = state(b, "kettle")
            bad |= kettle["heating"] or abs(kettle["volume_l"] - opening["vol"]) > 0.001
            ok = (
                not kettle["closed"]
                and kettle["on_base"]
                and work(a.PLATES[0])
                and self.supported(b, a.CITRUS, [a.PLATES[0]])
                and work(a.HONEY)
                and upright(a.HONEY)
                and sum(work(k) for k in GUEST_CUPS) == 1
                and any(work(k) and upright(k) for k in GUEST_CUPS)
                and work(GUEST_SPOONS[0])
            )
            # Keep the installed fill-strip requirement despite replacing the old two-cup goal.
            theta = -joint(b, "kettle_joint_sm_kitchenware_kettle_n01_lid_joint_00")
            ok &= 0.102756 * (1 - np.cos(theta)) - 0.003252 * np.sin(theta) >= 0.025
        elif n == 12:
            l, r = a.PLATES[:2]
            ok &= self.x(b, l)[0] < self.x(b, r)[0] and all(far(p) and upright(p) for p in (l, r))
            ok &= all(
                self.supported(b, item, [plate])
                for item, plate in [(a.RED, l), (a.CRACKER, l), (a.SUN, r), (a.CAKE, r)]
            )
        elif n == 13:
            bad |= np.linalg.norm(self.x(b, a.TROLLEY)[:2] - self.state["cart_start"]) > 0.02
            bad |= any(abs(local_position(b, k, a.TROLLEY)[2] - p[2]) > 0.04 for k, p in opening.items())
            # The factory fit carries the cap through a weld, not a normal contact.
            # Check both the constraint and the actual cap pose on every tick.
            eq = b.model.equality("tea_tin_s2_lid_01_obj_00_fit").id
            base, cap = d.body(a.TINS[0]), d.body(a.TIN_LID)
            rel = base.xmat.reshape(3, 3).T @ (cap.xpos - base.xpos)
            bad |= (
                not d.eq_active[eq]
                or np.linalg.norm(rel - [0.004134, -0.000155, 0.1405]) > 0.003
                or abs(np.dot(base.xquat, cap.xquat)) < 0.999
            )
            spoon = GUEST_SPOONS[0]
            ok = (
                self.supported(b, a.BOWL, [a.TROLLEY])
                and self.supported(b, a.ROLL, [a.BOWL])
                and self.supported(b, spoon, [a.TROLLEY])
                and all(local_position(b, k, a.TROLLEY)[2] > 0.72 for k in (spoon, a.BOWL))
                and all(work(k) and upright(k) for k in a.TINS)
                and all(self.supported(b, k, [a.TROLLEY]) for k in opening)
            )
        elif n == 14:
            bad |= state(b, "egg_slicer")["cut_count"] > 1
            ok &= all(far(x) for x in GUEST_SPOONS) and state(b, "fridge")["fridge_sealed"]
            ok &= all(
                sum(np.linalg.norm(self.x(b, k)[:2] - self.x(b, p)[:2]) < 0.16 for k in GUEST_SPOONS) == 1
                for p in a.PLATES[:2]
            )
        elif n == 17:
            bad |= contact_set(b, self.clean, self.wet)
        elif n == 18:
            ok &= far(GUEST_SPOONS[0]) and not any_load(b, a.BOWL)
            bad |= any(d.body(k).xmat[8] < 0.70 for k in [a.MILK, a.OATS, a.HONEY])
        elif n == 24:
            ok &= self.settings(b, far)
        return bool(ok), bool(bad)

    def settings(self, b, far):
        # Left cup and right spoon were already placed; complete the missing complements.
        for cup, spoon, sign in zip(GUEST_CUPS, GUEST_SPOONS, (-1, 1)):
            if not (far(cup) and far(spoon) and b.data.body(cup).xmat[8] > 0.96):
                return False
            c, s = self.x(b, cup)[:2], self.x(b, spoon)[:2]
            if min((c[0] - 3.875) * sign, (s[0] - 3.875) * sign) <= 0.035:
                return False
            if np.linalg.norm(c - s) > 0.16 or any_load(b, cup):
                return False
            # Actual spoon runs along local X. Keep its entire centerline outside the cup rim.
            axis = b.data.body(spoon).xmat.reshape(3, 3)[:2, 0]
            nearest = s + axis * np.clip((c - s) @ axis / max(axis @ axis, 1e-10), -0.083, 0.083)
            if np.linalg.norm(nearest - c) < 0.062:
                return False
        return True

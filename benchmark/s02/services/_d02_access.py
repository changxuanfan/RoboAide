"""Hands-off table assistance. Neither request authorizes contact with the diner."""

import mujoco
import numpy as np

from roboaide.behaviors.devices import ThreadedCap
from roboaide.physics import contacts

from ._d02_controls import Released, contact_set, protected_contacts
from .kitchen import History, vertical
from .meals import BOWL, DUMPLING, SPARE, SPOONS

TABLE = "table_table"
MAT = "mat_n_body"
OTHER = "spoon_nv_b01_body"
SPOON = SPOONS[0]
WRIST = "p_wrist.R"
FINGER = "p_finger3-1.R"
INDEX = "p_finger2-3.R"


def keep_active(b, *items):
    for name in items:
        tree = int(b.model.body_treeid[b.model.body(name).id])
        if tree < 0:
            raise ValueError("Expected a dynamic tabletop item")
        b.model.tree_sleep_policy[tree] = int(mujoco.mjtSleepPolicy.mjSLEEP_NEVER)


class Access(Released, History):
    controls = {10: (SPOON, OTHER, MAT), 11: (BOWL, DUMPLING, SPARE)}

    def baseline(self, b):
        item = self.controls[self.n][0]
        self.item = item
        self.item_id = b.model.body(item).id
        self.weight = float(b.model.body_mass[self.item_id] * -b.model.opt.gravity[2])
        self.fixed = (OTHER, MAT) if self.n == 10 else (SPARE,)
        self.guard = protected_contacts(b, self.fixed)
        self.no_touch = self.patient | self.guard if self.n == 11 else self.patient
        # The diner's supports have free roots too. Bracing on them is not carrying an implement.
        supports = protected_contacts(b, (TABLE, "wheelchair_"))
        self.implements = {i: name for i, name in b._body_owner.items() if not supports[b.objects[name]["body"]]}
        # ThreadedCap parks each free twin before the backend builds its owner map.
        # Keep its identity separate from the jar, without changing that shared map.
        self.twins = {}
        devices = b.sim.behaviors if getattr(b, "sim", None) is not None else {}
        for jar in ("hawthorn_jam_jar", "fermented_tofu_jar", "sesame_oil_bottle"):
            device = devices.get(jar)
            name = jar + "_cap_cap"
            if not isinstance(device, ThreadedCap):
                continue
            binding = device._bind
            if not (
                binding.get("base") == jar + "_jar" and binding.get("cap") == jar + "_cap"
                and binding.get("free") == binding.get("free_collide") == name
                and binding.get("free_qpos") == name + "_free"
            ):
                continue
            i = b.model.body(name).id
            if b.model.body_rootid[i] == i and any(
                b.model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE for j in np.flatnonzero(b.model.jnt_bodyid == i)
            ):
                self.twins[i] = jar
        pads = {} if b.robot.STANDIN else b.robot._pads
        self.pad_hand = {geom: hand for hand, geoms in pads.items() for geom in geoms}
        self.moving = protected_contacts(b, (item,))
        self.furniture = protected_contacts(b, (TABLE,))
        self.robot_names = tuple(b.model.body(i).name for i in b.robot_bodies)
        if self.n == 11:
            self.food = protected_contacts(b, (DUMPLING,))
            self.portion = float(b.model.body(DUMPLING).mass[0] * -b.model.opt.gravity[2])
            self.state.update(loads=[], gap=0, pushed=0.0, anchor=self.x(b, BOWL).tolist())
        else:
            self.state.update(lifted=False, landed=False)
        self.state.update(touched=False, last=self.x(b, item).tolist())
        return dict(
            start=self.x(b, item).tolist(),
            wrist=self.x(b, WRIST).tolist(),
            finger=self.x(b, FINGER).tolist(),
            fixed={k: (self.x(b, k).tolist(), b.data.body(k).xquat.tolist()) for k in self.fixed},
            height=float(self.x(b, DUMPLING)[2]) if self.n == 11 else None,
        )

    def _implement_owner(self, b, body, geom, peer):
        jar = self.twins.get(body)
        if jar is None:
            return self.implements.get(body)
        # A recorded row may outlive the switch back to the threaded cap.
        if b.sim.behaviors[jar].s["engaged"]:
            return None
        ct, ca = b.model.geom_contype, b.model.geom_conaffinity
        if (ct[geom] & ca[peer]) or (ct[peer] & ca[geom]):
            return int(body)
        return None

    def _reattached_caps(self, b, *, advance=True):
        # A live contact belongs to the solve before ThreadedCap parks its twin.
        # Keep only free twins observed one step ago, including through restore.
        now, dt = float(b.data.time), float(b.model.opt.timestep)
        previous = self.state.pop("free_caps", {}) if advance else self.state.get("free_caps", {})
        attached = set()
        for body, jar in self.twins.items():
            s = b.sim.behaviors[jar].s
            count, release = s.get("attach_count"), s.get("release_count")
            if count is None or release is None:
                continue
            if not s["engaged"]:
                if advance and release == count + 1:
                    self.state.setdefault("free_caps", {})[jar] = [int(body), now, int(release)]
                continue
            prior = previous.get(jar)
            if (
                prior and prior[0] == body and prior[2] == release == count
                and abs(now - prior[1] - dt) <= dt * 1e-6
            ):
                attached.add(body)
        return attached

    def carried_contact(self, b):
        return bool(self._carried_rows(b, contacts.table(b.model, b.data), advance=True))

    def resident_force_rows(self, b, table, cap, direct):
        # The force scan precedes sample(). Inspect the edge without consuming it.
        # Do not add unrelated tableware or contacts with the protected spare bowl.
        eligible = cap.any(axis=1) & ~direct & table.active & (table.dist <= 0)
        if not eligible.any():
            return direct
        result = direct.copy()
        for row in self._carried_rows(b, table, advance=False):
            if eligible[row]:
                result[row] = True
        return result

    def _carried_rows(self, b, table, *, advance):
        # Same two distinct pad bodies on one hand as the lineup grip, but use
        # current physical rows on both edges, not a time-cached holding list.
        hit = table.active & (table.dist <= 0) & (table.geom >= 0).all(axis=1)
        pairs, geoms = table.body[hit], table.geom[hit]
        attached = self._reattached_caps(b, advance=advance)
        live = table.live[hit] if attached else None

        def owner(i, side):
            body, geom = pairs[i, side], geoms[i, side]
            if body in attached and live[i] >= 0 and b.model.geom_bodyid[geom] == body:
                # Never reinterpret a recorded sleeping row as a new event.
                return int(body)
            return self._implement_owner(b, body, geom, geoms[i, 1 - side])

        touched = {}
        for i, side in zip(*np.nonzero(self.no_touch[pairs[:, ::-1]])):
            item = owner(i, side)
            if item is not None:
                touched.setdefault(item, []).append(i)
        if not touched:
            return []
        grips = {}
        for i, (g, h) in enumerate(geoms):
            for pad, side in ((g, 0), (h, 1)):
                hand = self.pad_hand.get(pad)
                if hand is None:
                    continue
                link = pairs[i, side]
                item = owner(i, 1 - side)
                if item in touched:
                    links = grips.setdefault((hand, item), set())
                    links.add(link)
        held = {item for (_, item), links in grips.items() if len(links) >= 2}
        if not held:
            return []
        rows = np.flatnonzero(hit)
        return [rows[i] for item in held for i in touched[item]]

    def sample(self, b):
        s = self.state
        if "opening" not in s:
            s["opening"] = self.baseline(b)
            if not self.supported(b, self.item, [TABLE]):
                s["unsafe"] = True
            if self.n == 11 and not self.supported(b, DUMPLING, [BOWL]):
                s["unsafe"] = True
        opening = s["opening"]
        pos = self.x(b, self.item)
        travel = s["last"][1] - pos[1]
        delta = np.linalg.norm(pos - s["last"])
        s["last"] = pos.tolist()
        touch = contact_set(b, self.moving, self.robot_links)
        s["touched"] |= touch
        twist = np.zeros(6)
        mujoco.mj_objectVelocity(b.model, b.data, mujoco.mjtObj.mjOBJ_BODY, self.item_id, twist, 0)
        speed = np.linalg.norm(twist[3:])
        if delta > 0.001 or (not s["touched"] and np.linalg.norm(pos - opening["start"]) > 0.005):
            s["unsafe"] = True
        if contact_set(b, self.robot_links | self.targets, self.patient) or contact_set(
            b, self.guard, self.robot_links | self.moving
        ):
            s["unsafe"] = True
        if self.carried_contact(b):
            s["unsafe"] = True
        if (
            np.linalg.norm(self.x(b, WRIST) - opening["wrist"]) > 0.012
            or np.linalg.norm(self.x(b, FINGER) - opening["finger"]) > 0.015
        ):
            s["unsafe"] = True
        for name, (x, q) in opening["fixed"].items():
            if np.linalg.norm(self.x(b, name) - x) > 0.005 or abs(np.dot(q, b.data.body(name).xquat)) < 0.999:
                s["unsafe"] = True
        if self.n == 10:
            self.spoon_step(b, touch, speed)
        else:
            self.bowl_step(b, speed, travel, touch)
        super().sample(b)

    def spoon_step(self, b, touch, speed):
        s = self.state
        pos = self.x(b, SPOON)
        start = s["opening"]["start"]
        table = vertical(b, SPOON, [TABLE]) / self.weight
        fingers = vertical(b, SPOON, self.robot_names) / self.weight if touch else 0.0
        invalid = contact_set(b, self.moving, ~(self.robot_links | self.furniture))
        if pos[2] < start[2] - 0.002 or invalid or b.data.body(SPOON).xmat[8] < 0.96:
            s["unsafe"] = True
        if not s["lifted"]:
            if np.linalg.norm(pos[:2] - start[:2]) > 0.02 or (not touch and pos[2] - start[2] > 0.002):
                s["unsafe"] = True
            if pos[2] - start[2] > 0.025 and touch and fingers > 0.8 and abs(table) < 0.05:
                s["lifted"] = True
        elif not s["landed"]:
            if not touch:
                if table < 0.8:
                    s["unsafe"] = True
                s["landed"] = True
            if max(0.0, table) + max(0.0, fingers) < 0.05:
                s["unsafe"] = True
        elif table < 0.05:
            s["unsafe"] = True
        if s["lifted"] and table > 0.05 and (speed > 0.16 or table > 3.0):
            s["unsafe"] = True

    def bowl_step(self, b, speed, travel, touch):
        s = self.state
        bowl = self.x(b, BOWL)
        food = self.x(b, DUMPLING)
        if (
            speed > 0.16
            or abs(bowl[2] - s["opening"]["start"][2]) > 0.001
            or abs(food[2] - s["opening"]["height"]) > 0.001
            or np.linalg.norm(food[:2] - bowl[:2]) > 0.018
            or b.data.body(BOWL).xmat[8] < 0.99
            or b.data.body(DUMPLING).xmat[8] < 0.96
            or contact_set(b, self.food, ~self.moving)
            or contact_set(b, self.moving, ~(self.furniture | self.food | self.robot_links))
        ):
            s["unsafe"] = True
        # Require an actual push toward the diner, not a tap followed by a
        # scripted slide. Integrate signed progress only while bearing force.
        toward = 0.0
        if touch:
            table = contacts.table(b.model, b.data)
            for i in table.rows_between(self.moving, self.robot_links):
                if table.active[i]:
                    sign = 1.0 if table.body[i, 0] == self.item_id else -1.0
                    toward += sign * (table.frame[i, 1::3] @ table.force(i)[:3])
        if toward > 0.05:
            s["pushed"] += float(travel)
            s["anchor"] = bowl.tolist()
        if np.linalg.norm(bowl - s["anchor"]) > 0.01:
            s["unsafe"] = True
        # Sliding creates short solver impulses. Measure both signed reactions
        # over each 25 ms window, as well as separation every single step.
        floor = vertical(b, BOWL, [TABLE]) / (self.weight + self.portion)
        payload = vertical(b, DUMPLING, [BOWL]) / self.portion
        s["gap"] = s["gap"] + 1 if min(floor, payload) < 0.05 else 0
        loads = s["loads"]
        loads.append([floor, payload])
        count = max(1, round(0.025 / b.model.opt.timestep))
        del loads[:-count]
        if s["gap"] * b.model.opt.timestep >= 0.008 or (
            len(loads) == count and min(map(sum, zip(*loads))) < 0.80 * count
        ):
            s["unsafe"] = True

    def check(self, b):
        s = self.state
        if not s["touched"] or not self.supported(b, self.item, [TABLE]):
            return False, False
        # Pull back before the released dwell: do not leave a gripper
        # hovering over the place where the diner is going to reach.
        links = b.data.xipos[self.robot_links]
        if np.any(np.linalg.norm(links - self.x(b, self.item), axis=1) < 0.105):
            return False, False
        if self.n == 10:
            spoon = b.data.body(SPOON)
            axis = spoon.xmat.reshape(3, 3)[:, 0]
            # The handle is the narrow, negative-X end of the original spoon.
            tip = spoon.xpos + spoon.xmat.reshape(3, 3) @ np.array([-0.080, 0.0, 0.004])
            delta = tip - self.x(b, INDEX)
            load = vertical(b, SPOON, [TABLE]) / self.weight
            center = b.data.body(TABLE).xpos[:2]
            available = max(np.linalg.norm((spoon.xpos + x * axis)[:2] - center) for x in (-0.083, 0.082)) < 0.508
            return bool(
                s["landed"]
                and 0.95 <= load <= 1.05
                and available
                and axis[0] > 0.94
                and 0.035 < delta[0] < 0.100
                and abs(delta[1]) < 0.05
                and np.linalg.norm(delta) < 0.12
                and not np.any(np.linalg.norm(links - tip, axis=1) < 0.105)
                and self.supported(b, OTHER, [MAT])
                and self.supported(b, MAT, [TABLE])
            ), False
        # Seated diner's own left, inside the table edge and clear of the right hand.
        x, y, _ = self.x(b, BOWL)
        head = self.x(b, "p_head")
        return bool(
            s["pushed"] >= 0.10
            and 0.075 < head[0] - x < 0.195
            and 0.390 < y - head[1] < 0.475
            and np.linalg.norm(self.x(b, BOWL)[:2] - b.data.body(TABLE).xpos[:2]) < 0.447
            and self.supported(b, DUMPLING, [BOWL])
            and self.supported(b, SPARE, [TABLE])
        ), False

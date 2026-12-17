"""Save the egg and finish the snack settings after a change of plan."""

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from roboaide.physics import contacts

from . import meals as a
from ._d02_controls import contact_set, joint, protected_contacts, state
from ._d02_table import GUEST_SPOONS, SETTING, Table, local_position
from .kitchen import History, place, vertical

SCENE_STATE = "old_person_table"
OPTIONS = {}
SETUP = {"settle_s": 0.72}
INITIAL = {}
EPISODES = 1
FRAME = "egg_slicer_wire_frame"
BASE = "egg_slicer_wire_base"
BOWL = "bowl_side_body"
MAT = "mat_n_body"
PEN = "peninsula_carcass"
EGG = "boiled_egg_peeled"
LEFT, RIGHT = "fridge_door_l", "fridge_door_r"
BUN, PAN = "filled_bun_om_001_body", "scallion_pancake_om_001_body"
SNACKS = ((a.ROLL, a.PLATES[0]), (a.CAKE, a.PLATES[1]))
FIXED = (*SETTING, "chopstick_g1_stick", "chopstick_g2_stick", MAT, *a.PLATES[:2], a.ROLL, a.CAKE, BOWL, *a.SLICES)
# Only the corresponding horizontal shelf can bear each loose item.
BINS = {
    (LEFT, "_prim2"): ("cucumber_om_001_body", "mushroom_om_001_body", "plain_bun_om_001_body", BUN),
    (LEFT, "_prim6"): ("egg_nv_b01_body", "egg_body", "egg_2_body"),
    (RIGHT, "_c3j_3"): (PAN, a.MILK),
    (RIGHT, "_c3j_7"): ("egg_3_body", "egg_4_body"),
}
COLD = tuple(k for items in BINS.values() for k in items)


def prepare(b, setup):
    m, d = b.model, b.data
    mujoco.mj_forward(m, d)
    for joint_name, value in a.OPEN[14].items():
        d.joint(joint_name).qpos[0] = value
    a.move_contents(b, 14)
    mujoco.mj_forward(m, d)
    # Seat the two loose foods and carton upright in their own lower door bins.
    for leaf, key, pos, quat in (
        (RIGHT, PAN, (0.202831, 0.554998, 1.0494), (0.709316, -0.076727, -0.034751, 0.69984)),
        (RIGHT, a.MILK, (0.303, 0.500, 1.049), (1.0, 0.0, 0.0, 0.0)),
        (LEFT, BUN, (-0.134083, 0.50109, 1.0603), (0.594961, -0.31329, 0.552985, 0.492014)),
    ):
        door = d.body(leaf)
        rot = Rotation.from_quat(door.xquat, scalar_first=True)
        q = d.joint(m.body_jntadr[m.body(key).id]).qpos
        q[:3] = door.xpos + rot.apply(pos)
        q[3:] = (rot * Rotation.from_quat(quat, scalar_first=True)).as_quat(scalar_first=True)
    for spoon in GUEST_SPOONS:
        d.joint(m.body_jntadr[m.body(spoon).id]).qpos[3:] = Rotation.from_euler("z", -90, degrees=True).as_quat(
            scalar_first=True
        )
    mujoco.mj_forward(m, d)
    for name, pt in a.PORTIONS.items():
        place(b, name, pt)
    place(b, a.ROLL, (3.688, 3.155, 0.825))
    place(b, a.CAKE, (4.05, 3.14, 0.817))
    place(b, GUEST_SPOONS[0], (4.177, 2.863, 0.780))
    place(b, GUEST_SPOONS[1], (4.286, 2.866, 0.780))
    mujoco.mj_forward(m, d)


def sealed(b):
    return state(b, "fridge")["sealed"] and all(abs(joint(b, k)) < 0.02 for k in a.COLD)


def folded(b):
    device = state(b, "egg_slicer")
    return (
        device["blade_down"]
        and abs(joint(b, FRAME)) < 0.02
        and device["empty_press_count"] == device["press_count"] == 1
    )


def beside(b, spoon, plate):
    # The bowl points along the utensil's local +X, the handle toward the guest (+Y).
    x, y = b.data.body(spoon).xipos[:2]
    px, py = b.data.body(plate).xipos[:2]
    return (
        min(px, 3.875) < x < max(px, 3.875) and np.hypot(x - px, y - py) < 0.16 and b.data.body(spoon).xmat[3] < -0.96
    )


class Snack(History):
    """Independent endpoint; Table keeps its release, protected-place and pinch vetoes."""

    def check(self, b):
        ready = sealed(b) and folded(b) and self.supported(b, BASE, [PEN])
        ready &= all(self.supported(b, food, [plate]) and self.supported(b, plate, [MAT]) for food, plate in SNACKS)
        ready &= all(any(beside(b, spoon, plate) for spoon in GUEST_SPOONS) for _, plate in SNACKS)
        return bool(ready and all(v["phase"] == "placed" for v in self.state["spoons"].values())), False


def edges(table, body):
    for r in np.flatnonzero(table.active & (table.body == body).any(axis=1)):
        side = int(table.body[r, 0] == body)
        force = table.force(r)
        load = (1 - 2 * side) * (table.frame[r, 2::3] @ force[:3])
        yield table.body[r, side], table.geom[r, side], load, force[0], table.live[r] >= 0


def supported_transfer(b, table, item, pads, source, destination, allowed):
    """Source, opposed carry and destination. A later landing cannot repair a gap."""
    i = item["body"]
    v = np.zeros(6)
    d = b.data
    mujoco.mj_objectVelocity(b.model, d, mujoco.mjtObj.mjOBJ_BODY, i, v, 0)
    pos = d.xipos[i]
    speed = np.linalg.norm(v[3:])
    offset = np.linalg.norm(pos - item["start"])
    jump = np.linalg.norm(pos - item["last"])
    item["last"] = pos.tolist()
    dof = item["dof"]
    if np.any(d.xfrc_applied[i]) or np.any(d.qfrc_applied[dof : dof + 6]):
        return "assisted spoon"
    if jump > 0.005 or d.xmat[i, 6:9] @ item["up"] < np.cos(np.deg2rad(20)):
        return "spoon tipped or jumped"
    src = hand = mat = 0.0
    touching = False
    groups = {"left": set(), "right": set()}
    for actor, geom, force, normal, live in edges(table, i):
        w = force / item["weight"]
        if geom == source:
            src += w
        elif geom == destination:
            mat += w
        elif actor in pads and live:
            touching = True
            hand += w
            if normal > 0:
                side, digit = pads[actor]
                groups[side].add(digit)
        else:
            return "unlisted support"
    if not np.isfinite([src, hand, mat, speed, offset, jump]).all():
        return "nonfinite transfer"
    if not allowed and (touching or offset > 0.005 or src < 0.8):
        return "spoons before cleanup"
    if max(src, 0.0) + max(hand, 0.0) + max(mat, 0.0) < 0.05:
        return "support gap"
    opposed = hand >= 0.8 and any("thumb" in digits and len(digits) >= 2 for digits in groups.values())
    if item["phase"] == "source":
        if opposed and src < 0.05:
            item.update(phase="carry")
        elif offset > 0.005 or mat >= 0.8:
            return "moved without grip"
    if item["phase"] == "carry":
        if not touching:
            if mat < 0.8 or speed > 0.05 or item["lift"] < 20:
                return "unsupported or fast departure"
            item.update(phase="placed", landing=pos.tolist())
        elif opposed and src < 0.05 and mat < 0.05 and pos[2] - item["start"][2] > 0.005:
            item["lift"] += 1
        elif src < 0.05 and mat < 0.8 and not opposed and (mat < 0.05 or mat + hand < 0.8):
            return "weak carry"
    if item["phase"] == "placed":
        if mat < 0.8 or np.linalg.norm(pos - item["landing"]) > 0.005:
            return "lost after placement"
        item["clear"] = item["clear"] + 1 if not touching and speed <= 0.05 else 0
    return None


class Request(Table, Snack):
    controls = {**Table.controls, 14: (*Table.controls[14], *FIXED, *COLD)}

    def baseline(self, b):
        super().baseline(b)
        self.unchanged = protected_contacts(b, (*FIXED, *COLD))
        return {k: [self.x(b, k).tolist(), b.data.body(k).xquat.tolist()] for k in FIXED}

    def start(self, b):
        m, d = b.model, b.data
        self.pads = {}
        for i in b.robot_bodies:
            link = m.body(i).name.rsplit("/", 1)[-1]
            for side in ("left", "right"):
                for digit, indices in (("thumb", (1, 2)), ("index", (0, 1)), ("middle", (0, 1))):
                    if link in {f"{side}_hand_{digit}_{v}_link" for v in indices}:
                        self.pads[i] = (side, digit)
        self.source = m.geom("table_table_c0").id
        self.destination = m.geom("mat_n_body_c0").id
        self.bonds = [m.equality(EGG + "_bond_" + k.split("_")[-1]).id for k in a.SLICES if k != EGG + "_core"]
        self.mass = {
            k: float(-m.body(k).mass[0] * m.opt.gravity[2])
            for k in (*COLD, *GUEST_SPOONS, *a.SLICES, *a.PLATES[:2], a.ROLL, a.CAKE, BOWL)
        }
        self.floors = {k: (leaf, m.geom(leaf + suffix).id) for (leaf, suffix), items in BINS.items() for k in items}
        self.state.update(
            time0=float(d.time),
            tick=-1,
            spoons={},
            closed=False,
            down=False,
            fault=None,
            storage={
                k: [local_position(b, k, leaf).tolist(), d.body(k).xmat[6:9].tolist()]
                for k, (leaf, _) in self.floors.items()
            },
            home=self.x(b, BASE).tolist(),
        )
        for key in GUEST_SPOONS:
            i = m.body(key).id
            x = d.xipos[i].tolist()
            self.state["spoons"][key] = dict(
                body=i,
                dof=int(m.body_dofadr[i]),
                phase="source",
                weight=self.mass[key],
                start=x,
                last=x,
                up=d.xmat[i, 6:9].tolist(),
                lift=0,
                clear=0,
            )

    def preserve(self, b, table):
        s, d = self.state, b.data
        for key, (leaf, floor) in self.floors.items():
            start, up = s["storage"][key]
            if np.linalg.norm(local_position(b, key, leaf) - start) > 0.005 or d.body(key).xmat[6:9] @ up < np.cos(
                np.deg2rad(20)
            ):
                return "moved in door bin"
            load = 0.0
            for actor, geom, z, _, _ in edges(table, b.model.body(key).id):
                if actor != b.model.body(leaf).id:
                    return "door cargo interference"
                if geom == floor:
                    load += z
            if not load >= 0.8 * self.mass[key]:
                return "lost shelf support"
        egg = state(b, EGG)
        if (
            egg["broken"]
            or egg["break_count"]
            or not egg["bonded"]
            or egg["piece_count"] != 1
            or not d.eq_active[self.bonds].all()
        ):
            return "egg damaged"
        # The unbroken egg has one weight; only its outer shell need touch the bowl.
        egg_weight = sum(self.mass[k] for k in a.SLICES)
        if not sum(vertical(b, k, [BOWL]) for k in a.SLICES) >= 0.93 * egg_weight or not vertical(
            b, BOWL, [PEN]
        ) >= 0.93 * (egg_weight + self.mass[BOWL]):
            return "egg or bowl unsupported"
        for food, plate in SNACKS:
            if not self.supported(b, food, [plate]) or not vertical(b, plate, [MAT]) >= 0.93 * (
                self.mass[plate] + self.mass[food]
            ):
                return "snack or plate unsupported"
        if not self.supported(b, MAT, ["table_table"]):
            return "mat unsupported"
        if np.linalg.norm(self.x(b, BASE) - s["home"]) > 0.005 or not self.supported(b, BASE, [PEN]):
            return "slicer moved"
        device = state(b, "egg_slicer")
        if device["loaded"] or device["cut_count"] or device["press_count"] > 1 or device["empty_press_count"] > 1:
            return "wrong press"
        if s["tick"] == 0 and (
            joint(b, FRAME) < 1.5 or min(joint(b, leaf) for leaf in a.COLD) < 0.4 or device["press_count"]
        ):
            return "invalid opening"
        if not s["closed"] and (joint(b, FRAME) < 1.59 or device["press_count"]):
            return "slicer before doors"
        if s["down"] and not (folded(b) and sealed(b)):
            return "reopened"
        if s["closed"] and not sealed(b) and joint(b, FRAME) < 1.59:
            return "opened during cleanup"
        if contact_set(b, self.targets, self.patient):
            return "resident contact"
        for item in s["spoons"].values():
            fault = supported_transfer(b, table, item, self.pads, self.source, self.destination, s["down"])
            if fault:
                return fault
        s["closed"] = bool(sealed(b))
        s["down"] = bool(folded(b) and s["closed"])
        return None

    def sample(self, b):
        s = self.state
        if "tick" not in s:
            self.start(b)
        tick = round((b.data.time - s["time0"]) * 1000)
        if tick == s["tick"] == 0:
            return
        skipped = tick != s["tick"] + 1 or abs(b.model.opt.timestep - 0.001) > 1e-10
        s["tick"] = tick
        fault = "missing sample" if skipped else self.preserve(b, contacts.table(b.model, b.data))
        if fault:
            s["unsafe"] = True
            s["fault"] = s["fault"] or [tick, fault]
        super().sample(b)
        if any(item["clear"] < 350 for item in s["spoons"].values()):
            s["complete"] = False


def begin(backend, setup):
    return Request(14, backend, setup)

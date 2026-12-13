"""clear-breakfast: scene rows' bindings and the live physical evidence the task's "@s02." observations read:
- the person is the old person (the S01 resident) in his wheelchair at the round table, opening "breakfast" (published household opening
  wc_table_rx: right forearm on the table, palm up);
- right-hand reach is the household's handover.within_reach (centre of mass within 0.40 m of his right grasp site);
- the medicine is the home's medicine pack (pack_med_a, a closed box):
  @s02.medicine_blister_seated reads whether the pack is closed and upright;
- the fridge door seal is the fridge-freezer behaviour's fridge_sealed; the chilled compartment is the fridge cavity box.
"""
import math

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from roboaide.physics import contacts

SINK_ITEMS = ("porridge_bowl", "side_dish", "plate", "chopsticks", "chopstick_2")
BUNS = ("bun_1", "bun_2")
RIGHT_HAND_ITEMS = ("medicine", "water_cup")
BREAKFAST_ITEMS = (*SINK_ITEMS, *BUNS, *RIGHT_HAND_ITEMS, "food_box", "food_box_lid")
WATER_ORIGIN = "s02_breakfast_original_fraction"
OBSERVATIONS = (
    *(f"@s02.{name}_in_sink" for name in SINK_ITEMS),
    *(f"@s02.{name}_in_food_box" for name in BUNS),
    "@s02.lid_seat_gap_m", "@s02.lid_alignment_rad", "@s02.lid_seated",
    "@s02.door_angle_rad", "@s02.door_seal_gap_m", "@s02.door_sealed", "@s02.door_released",
    "@s02.box_in_chilled", "@s02.lid_in_chilled",
    *(f"@s02.{name}_right_reachable" for name in RIGHT_HAND_ITEMS),
    *(f"@s02.{name}_table_supported" for name in RIGHT_HAND_ITEMS),
    "@s02.breakfast_dropped", "@s02.original_water_l", "@s02.medicine_blister_seated",
)
LID_TOL_M, LID_TOL_RAD = 0.006, math.radians(8.0)
# regions in a body's frame (pos in the body frame, box lo / hi about it, axes of the body); a container's region can
# instead come from its asset: cavity=(object, wall, headroom) is the asset's bounds inset by the wall on the sides,
# from the floor of the bounds up to the rim plus the headroom
REGIONS = {
    "sink": dict(body="north_carcass", frame=("run_north_sink", "sink_basin"), lo=[-0.24, -0.18, -0.005], hi=[0.24, 0.18, 0.20]),
    "food_box": dict(body="food_box_box", pos=[0.0, 0.0, 0.0], cavity=("food_box_glass", 0.004, 0.005)),
    "chilled": dict(body="fridge_housing", pos=[0.0, 0.30, 1.63], lo=[-0.38, -0.27, -0.50], hi=[0.38, 0.27, 0.56]),
}
_SIGNS = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])


def rows(model):
    """Behaviour rows of the breakfast opening: the water cup (LiquidContainer, 0.15 L of water) and the leftovers box lid
    (PressFitPlug on the box rim; its weld starts inactive: the lid lies beside the box). Returns (rows, frames)."""
    def has(b):
        return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, b) >= 0
    B, F = [], {}
    if has("water_cup_cup"):
        F["water_cup_opening"] = dict(body="water_cup_cup", pos=[0.0, 0.0, 0.119])
        B.append(dict(name="water_cup", type="LiquidContainer", bind=dict(opening="water_cup_opening", lid="water_cup_cup_lid"),
                      params=dict(capacity_l=0.2, radius=0.03, height=0.08, volume_l=0.15, temp_c=22.0)))
    if has("food_box_box") and has("food_box_lid_lid"):
        F["food_box_rim"] = dict(body="food_box_box", pos=[0.0, 0.0, 0.07])
        F["food_box_lid_seat"] = dict(body="food_box_lid_lid", pos=[0.0, 0.0, 0.0])
        B.append(dict(name="food_box_lid_fit", type="PressFitPlug",
                      bind=dict(force="food_box_lid_weld", lid="food_box_lid_seat", seat="food_box_rim", weld="food_box_lid_weld",
                                capture="food_box_lid_weld"), params=dict(release_force=6.0, tol=LID_TOL_M)))
    return B, F


def _object_json(obj):
    import json
    import os

    from roboaide import paths
    return json.load(open(os.path.join(paths.object_dir(obj), "object.json")))


def _region_box(spec):
    if "lo" not in spec:
        obj, wall, headroom = spec["cavity"]
        lo, hi = (np.asarray(v, float) for v in _object_json(obj)["bounds"])
        spec["lo"] = [lo[0] + wall, lo[1] + wall, lo[2]]
        spec["hi"] = [hi[0] - wall, hi[1] - wall, hi[2] + headroom]
    return np.asarray(spec["lo"]), np.asarray(spec["hi"])


def _region_pose(b, spec):
    d = b.data
    body = d.body(spec["body"])
    R = body.xmat.reshape(3, 3)
    pos = spec.get("pos")
    if pos is None:
        obj, fr = spec["frame"]
        pos = _object_json(obj)["frames"][fr]["pos"]
        spec["pos"] = pos
    return body.xpos + R @ np.asarray(pos), R


def _box_points(b, item):
    m, d = b.model, b.data
    for g in b.objects[item]["geoms"]:
        rot = d.geom_xmat[g].reshape(3, 3)
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            mesh = int(m.geom_dataid[g])
            a, n = int(m.mesh_vertadr[mesh]), int(m.mesh_vertnum[mesh])
            local = m.mesh_vert[a:a + n]
        else:
            aabb = m.geom_aabb[g]
            local = aabb[:3] + _SIGNS * aabb[3:]
        yield d.geom_xpos[g] + local @ rot.T


def inside(b, item, region, margin=0.001):
    spec = REGIONS[region]
    p, R = _region_pose(b, spec)
    lo, hi = _region_box(spec)
    lo, hi = lo - margin, hi + margin
    for pts in _box_points(b, item):
        loc = (pts - p) @ R
        if not ((loc >= lo).all() and (loc <= hi).all()):
            return False
    return True


def support_loads(b, item):
    m, d = b.model, b.data
    T = contacts.table(m, d)                   # sleeping items keep the contacts they fell asleep on
    out = {}
    for i in range(T.n):
        if not T.active[i] or T.body[i, 0] < 0 or T.body[i, 1] < 0:
            continue
        a, o = (b.owner(int(x)) for x in T.body[i])
        if a == o or item not in (a, o):
            continue
        f = T.force(i)
        fz = float(T.frame[i].reshape(3, 3)[:, 2] @ f[:3])
        if o == item and fz > 0:
            out[a] = out.get(a, 0.0) + fz
        if a == item and fz < 0:
            out[o] = out.get(o, 0.0) - fz
    return out


def supports(b, item):
    return {n for n, v in support_loads(b, item).items() if v > 0}


def contained_and_supported(b, item, region, container, stackable=()):
    pending, seen = [item], set()
    while pending:
        cur = pending.pop()
        if cur in seen:
            continue
        seen.add(cur)
        if not inside(b, cur, region):
            continue
        sup = supports(b, cur)
        if container in sup:
            return True
        pending.extend(sup.intersection(stackable) - seen)
    return False


def _frame(b, body, pos):
    bd = b.data.body(body)
    R = bd.xmat.reshape(3, 3)
    return bd.xpos + R @ np.asarray(pos), R


class Evidence:
    """Reads the @s02. observations of clear-breakfast on the live state."""

    def __init__(self, backend):
        self.b = backend

    def read(self, key):
        b, m, d = self.b, self.b.model, self.b.data
        if key in SINK_ITEMS:
            return contained_and_supported(b, key, "sink", "north", SINK_ITEMS)
        if key in BUNS:
            return contained_and_supported(b, key, "food_box", "food_box", BUNS)
        if key.endswith("_table_supported"):
            return "table" in supports(b, key.removesuffix("_table_supported"))
        if key.endswith("_right_reachable"):
            from roboaide.resident import handover
            h = getattr(b.resident, "h", None) or getattr(b.resident, "human", None)
            item = key.removesuffix("_right_reachable")
            if h is None or b.robot.holds(item):
                return False
            return bool(handover.within_reach(m, d, h, "R", b.objects[item]["body"], r=0.4)["ok"])
        if key == "breakfast_dropped":
            return b.breakfast.state.get("breakfast_dropped") if b.breakfast is not None else None
        if key == "medicine_blister_seated":           # the pack is closed and stands upright (see the module note)
            R = d.body(b.objects["medicine"]["body"]).xmat.reshape(3, 3)
            return bool(R[2, 2] >= math.cos(math.radians(20.0)))
        if key == "original_water_l":
            liquid = b.sim.fields["liquid"]
            _, attrs = liquid.contents("water_cup")
            return liquid.volume("water_cup") * attrs.get(WATER_ORIGIN, 0.0)
        if key == "box_in_chilled":
            return contained_and_supported(b, "food_box", "chilled", "fridge")
        if key == "lid_in_chilled":
            return inside(b, "food_box_lid", "chilled")
        if key.startswith("door_"):
            j = d.joint("fridge_door_r")
            ang = float(j.qpos[0])
            if key == "door_angle_rad":
                return ang
            if key == "door_seal_gap_m":
                return abs(ang) * 0.86                    # arc at the door's free edge (0.86 m door)
            if key == "door_sealed":
                return bool(b.obs("fridge.fridge_sealed"))
            if key == "door_released":
                door_geoms = set(np.flatnonzero(np.isin(m.geom_bodyid, [m.body("fridge_door_l").id, m.body("fridge_door_r").id])))
                robot = set(b.robot.geoms())
                moving = max(abs(float(d.joint(n).qvel[0])) for n in ("fridge_door_l", "fridge_door_r")) > 0.05
                T = contacts.table(m, d)
                touching = any(T.active[i] and ((g1 in door_geoms and g2 in robot) or (g2 in door_geoms and g1 in robot))
                               for i, (g1, g2) in enumerate(T.geom.tolist()))
                return not moving and not touching
        if key.startswith("lid_"):
            lp, lr = _frame(b, "food_box_lid_lid", [0, 0, 0])
            bp, br = _frame(b, "food_box_box", [0, 0, 0.07])
            gap = float(np.linalg.norm(lp - bp))
            if key == "lid_seat_gap_m":
                return gap
            ang = float(Rotation.from_matrix(br.T @ lr).magnitude())
            if key == "lid_alignment_rad":
                return ang
            return bool(gap <= LID_TOL_M and ang <= LID_TOL_RAD and "food_box" in supports(b, "food_box_lid"))
        raise KeyError(key)


class History:
    """Impacts between grader samples (a drop: an item hits the floor, or lands hard on a support it was not lowered onto) and the
    tag on the starting water."""

    def __init__(self, backend):
        self.b = backend
        self.objects = {n: backend.objects[n] for n in BREAKFAST_ITEMS if n in backend.objects}
        self.items = tuple(self.objects)
        m = backend.model
        self.ids = np.full(m.ngeom + 1, -1, dtype=np.int32)
        for k, o in enumerate(self.objects.values()):
            self.ids[np.asarray(o["geoms"], dtype=int)] = k
        self.floor = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "s02_shell_floor")
        self.state = {}

    def begin(self):
        self.state = dict(breakfast_dropped=False, drops=[])
        liquid = self.b.sim.fields["liquid"]
        mix, attrs = liquid.contents("water_cup")
        liquid.set_contents("water_cup", mix, {**attrs, WATER_ORIGIN: 1.0})

    def incoming(self):
        d = self.b.data
        return {n: float(d.qvel[o["dadr"] + 2]) for n, o in self.objects.items()}

    def impacts(self, incoming):
        b, st = self.b, self.state
        T = contacts.table(b.model, b.data)
        geom = T.geom
        ids = self.ids[geom]
        ok = T.active & ~(T.dist > 0) & (ids[:, 0] != ids[:, 1])
        # numpy prefilter: a side can count only when it is an item and the other side is the floor, or the item comes in faster than
        # 1 m/s against a surface facing up or down; the exact test below runs on those rows alone, in the same order
        inc = np.array([incoming[n] for n in self.items] + [0.0])          # [-1] (not an item) never counts as incoming
        maybe = (ids >= 0) & ((geom[:, ::-1] == self.floor) | ((inc[ids] < -1.0) & (np.abs(T.frame[:, 2]) >= 0.5)[:, None]))
        for i in np.flatnonzero(ok & maybe.any(1)):
            for k, item_id in enumerate(ids[i]):
                if item_id < 0:
                    continue
                item = self.items[item_id]
                other_g = int(geom[i, 1 - k])
                other = int(b.model.geom_bodyid[other_g])
                floor = other_g == self.floor
                into = abs(T.frame[i, 2]) >= 0.5 and other not in b.robot_bodies
                if floor or (incoming[item] < -1.0 and into and not b.robot.holds(item)):
                    st["breakfast_dropped"] = True
                    if not any(r["object"] == item for r in st["drops"]):
                        st["drops"].append(dict(object=item, time_s=b.t, floor=bool(floor), incoming_z_m_s=incoming[item]))

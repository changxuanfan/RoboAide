"""S04 flex hand towel, air damping and optional breakaway hook."""
import os

import mujoco
import numpy as np

from roboaide import paths
from roboaide.physics import soft_surface

DATA = paths.room_data("s04")
SOFT_FILE = os.path.join(DATA, "soft.json")
NAME = "towel_flex"
HANG_EQ = "towel_flex_hang"
HANG_LOCAL = (0.042, 0.0, 0.026)     # the hook's hanging frame (object.json frames.hang): where the loop rests in the crook of the tip
LOOP_DROP = 0.04                     # the loop strip: the towel's top edge hangs 4 cm under it, clear of the arm (it is not skewered on it)
LIFT_N, OFF_N, BREAK_N, HOLD_S = 0.3, 1.0, 5.0, 0.05    # a loop comes off when lifted (the hook pulls it down), drawn off over the
                                                        # tip (pulled outward along the arm) or yanked; a 0.12 kg towel loads it ~0.1 N


def definition(key="towel_hand_flex"):
    return soft_surface.load(SOFT_FILE, key)


def _grid(spec):
    g = float(spec["grid_m"])
    nx, ny = (int(round(float(s) / g)) + 1 for s in spec["size_m"])
    return nx, ny


def loop_vertex(spec):
    """Index of the loop vertex (middle of the top edge). flexcomp grid order: index = ix * ny + iy, iy along the length; with
    euler 90 0 0 the length runs up, so the top edge is iy = ny - 1."""
    nx, ny = _grid(spec)
    return (nx // 2) * ny + ny - 1


def hook_point(scene, hook):
    """World position of the hang point of the hook instance `hook` (its layout row: bounding-box placement, yaw)."""
    from scipy.spatial.transform import Rotation

    from benchmark.s04 import room
    row = next(r for r in room.layout()["rows"] if r.get("name") == hook)
    a = scene["used"][row["object"]] if row["object"] in scene["used"] else None
    from roboaide.physics.asset import Asset
    a = a or Asset(row["object"])
    lo, hi = (np.asarray(v, float) for v in a.bounds)
    Rz = Rotation.from_euler("z", row.get("yaw", 0.0), degrees=True).as_matrix()
    pos = np.array([row["xy"][0], row["xy"][1], row.get("z", 0.0)])
    if not row.get("raw"):                       # bounding-box placement; raw rows give the asset's origin (the hook's rose on the wall)
        pos = pos - Rz @ np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
    return pos + Rz @ np.asarray(HANG_LOCAL), Rz, row


def install(scene, spec_open):
    """Add the flex towel of an opening (spec_open = {hook, definition}) to a built scene (room.build's dict), in place."""
    spec = definition(spec_open.get("definition", "towel_hand_flex"))
    if spec_open.get("start"):                  # fallback start: lying flat at a point, no hook, no loop constraint
        x, y, z = spec_open["start"]
        scene["world"] += soft_surface.flex_xml(spec, pos=(x, y, z), euler=(0, 0, float(spec_open.get("yaw", 0.0))), name=NAME)
        scene.setdefault("flex", {})[NAME] = dict(hook=None, spec=spec, loop=None, hang_point=[x, y, z])
        return scene
    hook = spec_open.get("hook", "robe_hook_b")
    p, Rz, row = hook_point(scene, hook)
    nx, ny = _grid(spec)
    g = float(spec["grid_m"])
    half_len = (ny - 1) * g / 2 + LOOP_DROP
    # plane parallel to the wall the hook is on: the hook arm points along Rz x; the towel's width runs along Rz y
    yaw = float(row.get("yaw", 0.0))
    centre = p - np.array([0.0, 0.0, half_len])
    xml = soft_surface.flex_xml(spec, pos=tuple(centre), euler=(90, 0, round(yaw - 90.0, 3)), name=NAME)
    if spec.get("rgba"):
        xml = xml.replace(">", f' rgba="{" ".join(str(v) for v in spec["rgba"])}">', 1)
    scene["world"] += xml
    hook_body = f"{hook}_hook"
    scene["equality"] += (f'<connect name="{HANG_EQ}" body1="{hook_body}" body2="{NAME}_{loop_vertex(spec)}" '
                          f'anchor="{HANG_LOCAL[0]} {HANG_LOCAL[1]} {HANG_LOCAL[2]}" solref="-3000 -60"/>')   # direct stiffness: the loop
    # vertex carries the whole towel through this one constraint (a 0.02 s time constant on a 2 g vertex let it sag 18 cm)
    scene.setdefault("flex", {})[NAME] = dict(hook=hook, spec=spec, loop=loop_vertex(spec), hang_point=[float(v) for v in p])
    return scene


def air_damping(model, spec):
    """Per-vertex air damping (flexcomp damping acts on strain rate only) written into the vertex dofs after compiling."""
    c = float(spec.get("air_damping_Ns_m") or 0.0)
    f = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_FLEX, NAME)
    if f < 0 or c <= 0:
        return
    a, n = int(model.flex_vertadr[f]), int(model.flex_vertnum[f])
    for b in model.flex_vertbodyid[a:a + n]:
        j = int(model.body_jntadr[b])
        for k in range(int(model.body_jntnum[b])):
            model.dof_damping[model.jnt_dofadr[j + k]] = c


class FlexTowel:
    def __init__(self, model, data):
        self.m, self.d = model, data
        self.eq = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, HANG_EQ)
        self.loop_body = int(model.eq_obj2id[self.eq]) if self.eq >= 0 else -1
        self._over = 0.0

    @classmethod
    def bind(cls, model, data):
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_FLEX, NAME) < 0:
            return None
        return cls(model, data)

    # ---------------------------------------------------------------- hook
    def hang_force(self):
        """Force of the hang constraint on the loop vertex (world frame, N)."""
        m, d = self.m, self.d
        if self.eq < 0 or not d.eq_active[self.eq]:
            return np.zeros(3)
        f = np.zeros(d.nefc)
        rows = np.where((d.efc_type[:d.nefc] == int(mujoco.mjtConstraint.mjCNSTR_EQUALITY)) & (d.efc_id[:d.nefc] == self.eq))[0]
        if not len(rows):
            return np.zeros(3)
        f[rows] = d.efc_force[rows]
        res = np.zeros(m.nv)
        mujoco.mj_mulJacTVec(m, d, res, f)
        j = int(m.jnt_dofadr[m.body_jntadr[self.loop_body]])
        return res[j:j + 3].copy()

    def step(self, dt):
        """Release the loop after a sustained pull, lift or overload."""
        if self.eq < 0 or not self.d.eq_active[self.eq]:
            return
        f = self.hang_force()
        hook = int(self.m.eq_obj1id[self.eq])
        out = float(-f @ self.d.xmat[hook].reshape(3, 3)[:, 0])     # the hook holds the loop back (-arm) when it is drawn outward
        if -f[2] > LIFT_N or out > OFF_N or float(f @ f) > BREAK_N ** 2:
            self._over += dt
            if self._over >= HOLD_S:
                self.d.eq_active[self.eq] = 0
                self._over = 0.0
        else:
            self._over = 0.0

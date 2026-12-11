"""The flex hand towel of S04's cloth task ("hang the towel on the heated rail"; real flex only in the two
cloth tasks). It exists only in an opening whose spec names it (openings.json: flex_towel = {hook, definition}); every other opening
has no flex body, so it costs nothing there.

TASK NOTE: the towel_rail opening starts the towel flat on the vanity top east of the
basin (flex_towel = {start, yaw, definition}; no hook, no loop constraint) and the task is "hang the towel on the heated rail".
The hook start (flex_towel = {hook}) is kept in code but never draped in the room. Feasibility
(a scripted two-corner pinch of one short edge, lifted, carried over the rail's top bar to 35 mm behind it, lowered by DEPTH and
released; DEPTH = how far the pinch is lowered below the top bar before release). WORKING DRAPE-DEPTH BAND for the accepted vanity
start (2.79 0.42 0.865, yaw 90), measured on the settled room:
DEPTH 0.20 / 0.25 / 0.30 / 0.40 / 0.45 m -> on_rail (top bar 5, coverage 1.0, 66/66 vertex trees asleep); 0.50 / 0.55 / 0.60 /
0.70 m -> off the rail (coverage 0, at rest). Band: 0.20-0.45 m below the top bar (0.20 m was the shallowest depth tried); the
opening's success check is @s04.towel_on_rail and @s04.towel_at_rest. A lower release lets the free part pull it back off.
Settings: S03's wet-garment flex (S01 garment_jersey, grid 0.07, 6x air damping) at towel size, 6 mm vertex radius (22 mm bars).

Loader and gating (reusable by S03's wet garment):
  - definition: benchmark/s04/data/soft.json (S01's calibrated terry cloth at hand-towel size), read with soft_surface.load and
    written with soft_surface.flex_xml (a 13 x 25 grid flexcomp, dof full, unnamed vertex joints);
  - install(scene, spec): called by room.compile_occupied before compiling when the opening has flex_towel; it appends the flexcomp
    to the world (hanging flat and vertical from the hook's hang point, the plane parallel to the wall) and a `connect` equality
    (towel_flex_hang) from the hook body to the loop vertex (middle of the top edge);
  - FlexTowel.bind(model, data): None when the model has no towel; otherwise the run-time part: the hook releases the loop when the
    constraint has to pull it down (lifted, > LIFT_N for HOLD_S) or is yanked (> BREAK_N), as the Hanging behaviour does for rigid
    hung items, and the readable states below.

Readable states (S04Backend.obs):
  @s04.towel_on_hook      bool   the loop hangs on the hook (the constraint is active)
  @s04.towel_on_rail      bool   the towel hangs on the heated rail: the rail's bars carry >= HUNG_SHARE (0.8) of its weight (normal
                                 contact forces, vertical part), no robot or resident geom touches it and no vertex is below FLOOR_Z,
                                 all three without a break for >= HUNG_HOLD_S (1 s; read every 20 ms). Any bar counts, the low ones too, as long as no
                                 vertex comes near the floor. While every vertex tree sleeps (no contact rows) the last awake reading
                                 holds: nothing can change it without waking the towel.
  @s04.towel_rail_share   float share of the towel's weight the bars carry (last awake reading, 0..)
  @s04.towel_rail_coverage float share of the towel's vertices within the length of the bar that carries most (0..1; 1 = nothing
                                 hangs past its ends); reported only, not part of the check
  @s04.towel_rail_bar     int    index of the bar that carries most (0 = lowest), -1 when not on the rail
  @s04.towel_at_rest      bool   every vertex slower than 0.02 m/s
"""
import os

import mujoco
import numpy as np

from roboaide.physics import soft_surface

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
SOFT_FILE = os.path.join(DATA, "soft.json")
NAME = "towel_flex"
HANG_EQ = "towel_flex_hang"
HANG_LOCAL = (0.042, 0.0, 0.026)     # the hook's hanging frame (object.json frames.hang): where the loop rests in the crook of the tip
LOOP_DROP = 0.04                     # the loop strip: the towel's top edge hangs 4 cm under it, clear of the arm (it is not skewered on it)
LIFT_N, OFF_N, BREAK_N, HOLD_S = 0.3, 1.0, 5.0, 0.05    # a loop comes off when lifted (the hook pulls it down), drawn off over the
                                                        # tip (pulled outward along the arm) or yanked; a 0.12 kg towel loads it ~0.1 N
RAIL_BODY = "towel_rail_rail"
RAIL_BARS = range(2, 8)              # rail prims: 0-1 the uprights, 2-7 the bars from the lowest
FLOOR_Z = 0.05                       # no vertex below this (m above the floor) for the towel to count as hung
HUNG_SHARE, HUNG_HOLD_S = 0.8, 1.0   # hung: the bars carry >= 80 % of the weight, without a break for 1 s (the vertex
                                     # geometry rule missed a stable "tent" over the bar and passed a towel still held on it)
SAMPLE_S = 0.02                      # the support is read every 20 ms (10 steps); the hold timer runs every step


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
        self.flex = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_FLEX, NAME)
        a, n = int(model.flex_vertadr[self.flex]), int(model.flex_vertnum[self.flex])
        self.bodies = np.array(model.flex_vertbodyid[a:a + n], int)
        self.dofs = np.array([model.jnt_dofadr[model.body_jntadr[b]] + k for b in self.bodies for k in range(3)], int)
        self.eq = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, HANG_EQ)
        self.loop_body = int(model.eq_obj2id[self.eq]) if self.eq >= 0 else -1
        self._over = 0.0
        rail = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, RAIL_BODY)
        self.bars = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{RAIL_BODY}_prim{i}") for i in RAIL_BARS] if rail >= 0 else []
        self.bars = [g for g in self.bars if g >= 0]
        self.trees = np.array(sorted({int(model.body_treeid[b]) for b in self.bodies}), int)
        self.weight = float(model.body_mass[self.bodies].sum() * abs(model.opt.gravity[2]))
        self._f6 = np.zeros(6)
        self._hung_s, self._since = 0.0, 1.0
        self._last = dict(ok=False, share=0.0, bar=-1, coverage=0.0, touched=False, low=False)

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

    def step(self, dt=None, actor_geoms=None):
        """Every physics step: the hook's release (when the towel hangs on it) and the hung-on-the-rail timer. actor_geoms: boolean mask
        over the model's geoms of the robot (with what it holds) and the people; their contact with the towel means it is still held."""
        dt = dt or self.m.opt.timestep
        self._since += dt
        if self._since >= SAMPLE_S - 1e-9:          # one reading every SAMPLE_S (~0.2 ms per reading with ~20 bar contacts)
            self._since = 0.0
            r = self.support(actor_geoms)
            if r is not None:
                self._last = r
        self._hung_s = self._hung_s + dt if self._last["ok"] else 0.0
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

    # ---------------------------------------------------------------- states
    def vertices(self):
        return self.d.xpos[self.bodies].copy()

    def at_rest(self, speed=0.02):
        v = self.d.qvel[self.dofs].reshape(-1, 3)
        return bool(np.linalg.norm(v, axis=1).max() < speed)

    def support(self, actor_geoms=None):
        """One reading of the support rule: the vertical force the rail's bars push the towel up with (sum over the bars, from the
        contact rows), whether a robot / person geom touches it, whether a vertex is near the floor. None while a vertex tree of the
        towel sleeps (a sleeping tree has no contact rows; the last awake reading stands)."""
        m, d = self.m, self.d
        if (d.tree_asleep[self.trees] >= 0).any():
            return None
        P = self.vertices()
        low = bool(P[:, 2].min() < FLOOR_Z)
        load = np.zeros(len(self.bars))
        touched = False
        n = d.ncon
        fl = d.contact.flex[:n]
        rows = np.flatnonzero((fl[:, 0] == self.flex) | (fl[:, 1] == self.flex))
        if len(rows):
            first = fl[rows, 0] == self.flex
            other = np.where(first, d.contact.geom[rows, 1], d.contact.geom[rows, 0])
            ok = other >= 0
            rows, first, other = rows[ok], first[ok], other[ok]
            if actor_geoms is not None and len(other):
                touched = bool(actor_geoms[other].any())
            on_bar = np.isin(other, self.bars)
            for i, fst, g in zip(rows[on_bar], first[on_bar], other[on_bar]):
                mujoco.mj_contactForce(m, d, int(i), self._f6)
                fz = float(d.contact.frame[i, 2::3] @ self._f6[:3])     # world z of the force on the second side (frame rows: normal, t1, t2)
                load[self.bars.index(int(g))] += -fz if fst else fz
        share = float(load.sum() / self.weight) if self.weight > 0 else 0.0
        k = int(np.argmax(load)) if len(load) else -1
        cov = 0.0
        if k >= 0 and load[k] > 0:
            g = self.bars[k]
            a = d.geom_xmat[g].reshape(3, 3)[:, 2]
            cov = float(np.mean(np.abs((P - d.geom_xpos[g]) @ a) <= float(m.geom_size[g][1])))
        ok = share >= HUNG_SHARE and not touched and not low
        return dict(ok=bool(ok), share=round(share, 3), bar=k if ok else -1, coverage=round(cov, 3), touched=touched, low=low)

    def on_rail(self):
        """The hung state (see @s04.towel_on_rail) and the last support reading."""
        return dict(self._last, on=bool(self._hung_s >= HUNG_HOLD_S), held_s=round(self._hung_s, 3))

    def observables(self):
        r = self.on_rail()
        return {"@s04.towel_on_hook": bool(self.eq >= 0 and self.d.eq_active[self.eq]),
                "@s04.towel_on_rail": bool(r["on"]), "@s04.towel_rail_share": float(r["share"]),
                "@s04.towel_rail_coverage": float(r["coverage"]) if r["on"] else 0.0,
                "@s04.towel_rail_bar": int(r["bar"]) if r["on"] else -1, "@s04.towel_at_rest": self.at_rest()}


OBS_KEYS = ("@s04.towel_on_hook", "@s04.towel_on_rail", "@s04.towel_rail_share", "@s04.towel_rail_coverage", "@s04.towel_rail_bar",
            "@s04.towel_at_rest")

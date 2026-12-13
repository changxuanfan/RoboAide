"""Impact-event restitution on top of the project's over-damped soft contact.

    from roboaide.physics import restitution
    restitution.install(model, data)        # once per room (the harness backend does it for every room); idempotent
    restitution.ENABLED = False             # module switch: off = nothing read or written, the step is bit for bit the base step
    restitution.uninstall(model, data)

Why: MuJoCo's soft contact with the project's damping ratio 1.5 never bounces, and a lower damping ratio gives a dt-dependent bounce on
every contact, resting and grasping ones included. So the contact stays as it is and restitution is added as
a velocity correction per impact event, only when something hits faster than V_MIN.

Life of an event (per group of free-floating trees that touch in it):
  open      pre-step2 hook (after mj_step1, qvel = v_k): a contact whose normal row approaches faster than V_MIN (efc_vel of the normal
            row = J(q_k) v_k, computed by the engine anyway) with e(pair) > 0 opens an event, or joins the open event of its trees:
            E_pre = KE + PE of the trees, the struck point (geom pair, point in the body frame, its own v_in, contact frame, mu).
  compress  the engine's soft contact (unchanged) stops the approach in 1-4 steps.
  close     post-step hook (register_post_hook in step.py), when the v_in-weighted mean normal velocity of the struck points is at
            least -V_EPS (or after T_OPEN): rows = the current contacts of the STRUCK BODY PAIRS only (the two bodies of a struck point)
            that really touch (dist <= includemargin + DIST_TOUCH, and not a predicted contact whose depth the true distance does not confirm), target
            e v_in when it matches a struck point, else 0 (no penetration). A struck pair without such a contact gets no row and no
            impulse (it separated, or never touched); contacts with any other body are not rows (rows that included
            every contact of the group, bodies outside it as fixed walls, margin and predicted contacts, and "virtual" rows for struck
            points whose contact was gone, gave a resting bottle 0.53 J 15 steps after the toy box that struck it had left).
            Projected Gauss-Seidel: lambda_n >= 0, vn' >= target, complementarity; tangential zero slip, |lambda_t| <= mu lambda_n.
            Energy bound (Stronge's energetic coefficient), the smaller of: (a) sum over the struck pairs with a row of e^2 x their
            measured approach energy: the kinetic energy a plastic impact at the pair's struck rows would take out, 1/2 v_in^T A^+ v_in
            (A = J_n M^-1 J_n^T over those rows; one row: 1/2 v_in^2 / A_nn), at most the pair's kinetic energy when it joined, and (b) e_max^2 x the energy the trees of those rows lost since they joined the event;
            above it the impulse is scaled down in closed form, so an event never adds net energy. Only the dofs of the trees in the
            rows change: qvel += s M^-1 J^T lambda.
  release   the struck contacts that got a normal impulse are released while they separate at a bounce speed (pre-step vn > max(V_SEP,
            RELEASE_VFRAC x the rebound speed they were given)): their solimp is set to the minimum impedance in the pre-step2 hook, per
            contact, until any contact of the pair separates slower, approaches, disappears, or T_RELEASE passes, or its moving trees
            touch anything else (a contact that is not itself released: a wedge), then for good.
Slow and resting contacts never open an event: the module then reads efc_vel (one array, its minimum) per step and writes nothing,
so resting objects, slow placement and sleep are bit for bit as without the module (measured: 0 events for placement at 0.1 / 0.2 m/s).

Who takes part: only free-floating trees (a free joint at the root). Excluded (never in an event, and e = 0 for their contacts): the
robot ("robot/" prefix, free-floating hands "g_"), people (the resident "p_", household members by their registered prefix
(contact_body.PREFIX_CONTACT) or as a tree of more than EXCLUDE_BODIES bodies whose root is "<prefix>root" or that weighs more than
EXCLUDE_MASS), mocap bodies, parked stand-ins (free-joint damping >= 1e6). Free trees heavier
than SUPPORT_MASS (furniture on casters), bodies on non-free trees (drawers, doors) and the world are rigid supports: they get no
impulse from this module (the engine's own contact still acts on them).

Per-pair coefficient e (E_OBJECT below, from the restitution table):
  each geom has a material; the side of a participating free tree counts with its material's object value E_OBJECT; a support
  (world, non-free tree, free tree heavier than SUPPORT_MASS) counts with e_support(): 1 (does not limit) for hard materials, its own
  value for soft and absorbing materials (rug, mattress, cushion, cardboard: "the lower of the two for soft supports");
  e(pair) = min of the two sides. Two light free objects: the lower of their two values (conservative; the table gives each material
  onto a hard floor). The table's caps are the conservative values: rubber 0.75, hard plastic 0.4, glass 0.4, ceramic 0.3,
  wood/steel 0.45, books/cardboard 0.15, soft goods 0.
Material of each geom, at install time, from the model build (geom_materials below):
  1. the object descriptions the room was built from: every collision mesh is named <asset>_<piece> (asset.py body_xml), and
     assets/objects/<asset>/object.json gives the piece's material (body "material", "geom_material" per piece, "prims" material);
     collision shells and primitives through the body they belong to;
  2. otherwise the geom's friction (mu, torsional; rolling as tie-break) matched against materials.MATERIALS;
     when several materials share the friction (ceramic, glass, aluminium,
     powder-coated steel are all 0.30 / 0.003) the lowest e is taken; the contact class (solref time constant 0.01 / 0.02 = soft /
     cushion) decides between soft and hard materials; unknown friction: soft class -> fabric, else materials.DEFAULT (plastic_hard).
  An explicit {geom id or name: material} (install(..., geom_material=...)) wins over both.

Checkpoints: open events and released contacts are registered with step.register_state, so a restored room replays identically.
Cost: idle a few microseconds per step; event steps up to a few ms (Python PGS)."""
import copy
import json
import math
import os
import sys
import weakref

import mujoco
import numpy as np

from ..names import resolve
from . import materials, step

ENABLED = True              # module switch (default on once installed); off: the hooks return at once, nothing is written
V_MIN = 0.3                 # m/s: a contact approaching faster opens an event (Bullet 0.2, PhysX bounceThreshold; measured: 0.1/0.2 m/s
                            # placements gave 0 events and bit-identical runs)
V_EPS = 0.05                # m/s: the event closes when the v_in-weighted mean normal velocity of its struck points is >= -V_EPS
V_SEP = 0.01                # m/s: a released contact separating faster than this gets the minimum impedance (at least; see RELEASE_VFRAC)
RELEASE_VFRAC = 0.5         # ... and faster than this fraction of the rebound speed it was given (s x e v_in); once any
                            # contact of its geom pair separates slower, the release ends for good: a wedged or rocking contact that
                            # separates at 1 cm/s is not a bounce (first-aid box between shower bar and wall, s04 r38: released wall
                            # contacts let the 2.5 kN bar push it in, +0.40 J when the impedance came back)
T_OPEN = 0.03               # s: an event closes at the latest after this (counted in stats["timeout"])
T_RELEASE = 0.03            # s: a contact stays released at most this long
R_MATCH = 0.02              # m: a contact matches a struck point of the same geom pair within this distance (body frame)
PGS_ITERS = 40
PGS_TOL = 1e-10
PGS_RTOL = 1e-6           # PGS stops when no impulse changes by more than this fraction of the largest
MINIMP = 1e-4               # minimum impedance written into solimp[0:2] of released contacts (MuJoCo's lower bound)
SUPPORT_MASS = 5.0          # kg: free trees heavier than this (furniture on casters, appliances) are rigid supports: their e is the
                            # support value and they get no impulse (a 20 kg bedside table struck by a mug: its contacts with the floor
                            # and with everything standing on it would all become rows; measured S01: 3.5 ms per event step)
EXCLUDE_MASS = 30.0         # kg: free trees heavier than this AND with more than EXCLUDE_BODIES bodies are people (resident: 60 bodies,
EXCLUDE_BODIES = 30         # 70 kg) and are excluded; heavy furniture (S02 table, S03 sofa frame, wheelchair) stays a rigid support
EXCLUDE_PREFIXES = ("robot/", "robot_", "g_", "p_")
LOG = False                 # keep a per-event record in Room.log (tests); off in episodes
ENERGY_GUARD = True         # an open event's trees may never hold more energy (KE + PE) than when the event opened: every
                            # step while an event is open, and after its impulse, a group whose energy rose above E_pre (the engine's
                            # predicted contacts can push a body out of a deep penetration with kN forces: S01 drops, rain boot in the
                            # desk drawer front, 0.8 -> 90 J in two steps) gets its velocities scaled back to the E_pre level
GUARD_PARTNERS = False      # the guard also counts (and scales) every dynamic tree touching the event's trees (heavy furniture, drawers,
                            # doors; never the robot or people), joined with its energy before the step in which the contact appears.
                            # On, it covers S02 drops whose energy landed in the high chair / sideboard (52 kg carcass +12.8 J);
                            # Off, the module touches nothing outside its impact group (the energy it injected into partners
                            # came through rows that treated them as fixed walls and through released deep contacts; neither exists now)
GUARD_TOL_J = 0.02          # J: absolute slack of the guard (semi-implicit Euler energy drift over an event is far below this)
GUARD_TOL_REL = 0.01        # ... plus this fraction of the group's kinetic energy when the event opened
DIST_TOUCH = 0.0            # m: a row is only made from a contact at most this far beyond its active distance
                            # (dist <= includemargin + DIST_TOUCH: touching); contacts 19-58 mm apart were rows (toys_6x on the wipes lid,
                            # glass, basin_spray r283)
PRED_CHECK = 0.0005         # m: a contact deeper than this is checked against the true distance (mj_geomDistance) before it becomes a row
PRED_TOL = 0.001            # m: ... and is a predicted contact (false depth, MuJoCo's speculative contacts: -25..-69 mm at a real gap)
                            # when it claims more than this beyond the true penetration: no row
RELEASE_MAX_DEPTH = 0.002   # m: a contact deeper than this is never released (minimum impedance on a deep penetration let the body sink
                            # further and the engine's recovery then threw it out); its key is dropped

# Object restitution coefficient per material onto a hard household floor / table, normal impact (the restitution table; the cap is
# the conservative value used). Sources: ITF tennis-ball specification (rebound 53-58 in from 100 in, e 0.73-0.76) and FIBA basketball
# rebound (e 0.82-0.88) for rubber; engineering tables (Engineering ToolBox) for hard plastic, steel and hardwood; glass-on-wood and
# glazed ceramic on wood 0.3-0.6; postharvest drop studies (apple e 0.3-0.5) for fruit; books and cardboard 0.1-0.3 (flexible covers,
# air cushion); paper, fabric, foam, leather 0-0.1 (soft goods). Materials the table does not list are marked "n/t".
E_OBJECT = {
    "rubber": 0.75,                 # rubber ball, cap 0.75 (literature 0.75-0.90)
    "rubber_wheel": 0.5,            # n/t: solid rubber / PU wheel, as silicone (elastomer, softer than a ball)
    "silicone": 0.5,                # elastomer 0.5-0.7, cap 0.5
    "shoe_sole": 0.3,               # n/t: rubber/EVA sole under a fabric upper; below silicone
    "antislip_pad": 0.0,            # pillow underside: the pillow is a soft good
    "cover_spring_surface": 0.0,    # fabric cover over springs: soft
    "fabric": 0.0, "fabric_knit": 0.0, "foam": 0.0, "mattress": 0.0, "leather": 0.0, "skin": 0.0,     # soft goods 0-0.1 -> 0
    "paper": 0.0,                   # paper, tissue: soft goods
    "plastic_soft": 0.0,            # bags, film: soft goods
    "food_dry": 0.0,                # n/t: bread, biscuits: soft
    "eggshell": 0.0,                # breaks
    "paper_coated": 0.15,           # books 0.1-0.3, cap 0.15
    "cardboard": 0.15,              # cardboard 0.1-0.3, cap 0.15
    "plastic_hard": 0.4,            # hard plastic 0.4-0.7 (spheres), hollow parts 0.2-0.4; cap 0.4
    "glide": 0.4,                   # nylon / Teflon: hard plastic
    "ceramic": 0.3,                 # glazed ceramic 0.3-0.5, cap 0.3
    "tile_antislip": 0.3,           # n/t: ceramic tile, as ceramic
    "stone": 0.3,                   # n/t: polished stone, brittle, as ceramic
    "glass": 0.4,                   # thick glass 0.4-0.6, cap 0.4
    "stainless": 0.45, "painted_steel": 0.45, "bed_deck": 0.45,      # steel on wood 0.5-0.6, cap 0.45
    "aluminium": 0.4,               # 0.4-0.55, cap 0.4
    "wood_finished": 0.45, "wood_finished_hard": 0.45, "wood_raw": 0.45,   # hardwood on hardwood ~0.5, cap 0.45
    "laminate": 0.45, "laminate_floor": 0.45, "painted_wall": 0.45,        # n/t: wood-based board, as wood
    "fruit_skin": 0.3,              # apple 0.3-0.5 on steel, cap 0.3
    "wax": 0.3,                     # n/t: paraffin, brittle-plastic, as ceramic
}
# Soft or absorbing supports limit e to their own value (a ball on a rug, a cup onto a sofa cushion or an empty carton): the materials
# with absorbs=True (materials.MATERIALS); all other support materials are hard and do not limit (the object's value onto a hard
# floor / table applies).
SOFT_SUPPORT = frozenset(k for k, v in materials.MATERIALS.items() if v.get("absorbs"))
# A geom whose contact time constant is at least this reads as a soft or cushion material (material_of_friction): just under the
# stiffer of the two soft classes, from the classes themselves (0.95 x the soft class's 10 ms)
SOFT_SOLREF = 0.95 * min(float(materials.CONTACT[c]["solref"].split()[0]) for c in ("soft", "cushion"))

_FREE = int(mujoco.mjtJoint.mjJNT_FREE)
_ELL = int(mujoco.mjtConstraint.mjCNSTR_CONTACT_ELLIPTIC)
_FRL = int(mujoco.mjtConstraint.mjCNSTR_CONTACT_FRICTIONLESS)


def e_object(mat):
    return float(E_OBJECT.get(mat, E_OBJECT[materials.DEFAULT]))


def e_support(mat):
    return e_object(mat) if mat in SOFT_SUPPORT else 1.0


# ------------------------------------------------------------------------------------------------ material of every geom
_MESH_INDEX = {}


def _mesh_index():
    """{mesh name: (material, asset, body key)} and {(asset, body key, prim index): material} from every object description
    (assets/objects/*/object.json), read once per process (about 0.1 s)."""
    if _MESH_INDEX:
        return _MESH_INDEX["mesh"], _MESH_INDEX["prim"], _MESH_INDEX["body"]
    from roboaide import paths
    mesh, prim, body = {}, {}, {}
    try:
        names = sorted(os.listdir(paths.OBJECTS))
    except OSError:
        names = []
    for name in names:
        f = os.path.join(paths.OBJECTS, name, "object.json")
        try:
            with open(f, encoding="utf-8") as fh:
                meta = json.load(fh)
        except (OSError, ValueError):
            continue
        for an in (name,):
            for k, b in (meta.get("bodies") or {}).items():
                mat = b.get("material") or materials.DEFAULT
                gm = b.get("geom_material") or {}
                body[(an, k)] = mat
                for c in b.get("collision") or ():
                    mesh[f"{an}_{c}"] = (gm.get(c, mat), an, k)
                for i in range(len((b.get("collision_shell") or {}).get("triangles", ()))):
                    mesh[f"{an}_{k}_shell{i}"] = (mat, an, k)
                for i, g in enumerate(b.get("prims") or ()):
                    prim[(an, k, i)] = g.get("material", mat)
    _MESH_INDEX.update(mesh=mesh, prim=prim, body=body)
    return mesh, prim, body


def _strip_room(name):
    """'s05/cup_body' -> 'cup_body' (whole-home models carry the room prefix)."""
    return name.split("/", 1)[1] if "/" in name and name[:1] == "s" and name.split("/", 1)[0][1:].isdigit() else name


def _friction_candidates():
    out = []
    for k, v in materials.MATERIALS.items():
        mus = {round(float(v["mu"]), 6)}
        try:
            mus.add(round(float(materials.friction(k)[0]), 6))              # the "mu" rule switch (table_rules.py), when on
        except Exception:
            pass
        out.append((k, mus, float(v["tors"]), float(v["roll"])))
    return out


def material_of_friction(fr, solref0, cands=None):
    """Material from a geom's friction triplet and contact time constant (see the module docstring, route 2)."""
    cands = cands or _friction_candidates()
    mu, tors, roll = round(float(fr[0]), 6), float(fr[1]), float(fr[2])
    soft = solref0 >= SOFT_SOLREF
    hit = [c for c in cands if mu in c[1] and abs(c[2] - tors) < 1e-7]
    if hit:
        exact = [c for c in hit if abs(c[3] - roll) < 1e-7]
        hit = exact or hit
        cls = [c for c in hit if (materials.contact_of(c[0]) in ("soft", "cushion")) == soft]
        hit = cls or hit
        return min(hit, key=lambda c: (e_object(c[0]), c[0]))[0]
    return "fabric" if soft else materials.DEFAULT


def geom_materials(model, geom_material=None):
    """[material name per geom] and {route: count} (see the module docstring)."""
    m = model
    mesh, prim, body_idx = _mesh_index()
    mats = [None] * m.ngeom
    src = dict(explicit=0, description=0, friction=0)
    gname = [_strip_room(m.geom(g).name) for g in range(m.ngeom)]
    if geom_material:
        for key, mat in geom_material.items():
            g = key if isinstance(key, (int, np.integer)) else resolve(m, "geom", key)
            if 0 <= g < m.ngeom:
                mats[g] = mat
                src["explicit"] += 1
    # route 1: collision meshes named <asset>_<piece>; remember each body's (asset, key) and the instance prefix
    MESH = int(mujoco.mjtGeom.mjGEOM_MESH)
    body_ak, tree_prefix = {}, {}
    for g in range(m.ngeom):
        if m.geom_type[g] != MESH or m.geom_dataid[g] < 0:
            continue
        hit = mesh.get(_strip_room(m.mesh(int(m.geom_dataid[g])).name))
        if hit is None:
            continue
        b = int(m.geom_bodyid[g])
        body_ak[b] = (hit[1], hit[2])
        bn = _strip_room(m.body(b).name)
        if bn.endswith("_" + hit[2]):
            tree_prefix[int(m.body_rootid[b])] = (hit[1], bn[:-len(hit[2])])
        if mats[g] is None:
            mats[g] = hit[0]
            src["description"] += 1
    # primitives (<prefix><body key>_prim<i>) through the body's asset, or the tree's asset and instance prefix
    for g in range(m.ngeom):
        if mats[g] is not None or "_prim" not in gname[g]:
            continue
        b = int(m.geom_bodyid[g])
        ak = body_ak.get(b)
        if ak is None and int(m.body_rootid[b]) in tree_prefix:
            an, P = tree_prefix[int(m.body_rootid[b])]
            bn = _strip_room(m.body(b).name)
            if bn.startswith(P):
                ak = (an, bn[len(P):])
        if ak is None:
            continue
        try:
            i = int(gname[g].rsplit("_prim", 1)[1])
        except ValueError:
            continue
        mat = prim.get((ak[0], ak[1], i))
        if mat is not None:
            mats[g] = mat
            src["description"] += 1
    cands = _friction_candidates()
    for g in range(m.ngeom):
        if mats[g] is None:
            mats[g] = material_of_friction(m.geom_friction[g], float(m.geom_solref[g, 0]), cands)
            src["friction"] += 1
    return mats, src


# ------------------------------------------------------------------------------------------------ the per-room part
class Room:
    def __init__(self, model, data, geom_material=None):
        m = model
        self.mref, self.dref = weakref.ref(model), weakref.ref(data)
        self.ngeom = int(m.ngeom)
        self.materials, self.mat_src = geom_materials(m, geom_material)
        # participating trees: free-floating, not robot / people / mocap / parked
        ok = np.zeros(max(m.ntree, 1), bool)
        excl = np.zeros(max(m.ntree, 1), bool)
        self.tree_root = np.full(max(m.ntree, 1), -1, np.int64)
        self.excluded_names = []
        cb = sys.modules.get("roboaide.resident.contact_body")         # household members registered so far (resident/household.py)
        prefixes = EXCLUDE_PREFIXES + tuple(str(p) for p in (getattr(cb, "PREFIX_CONTACT", None) or {}) if p)
        for j in np.flatnonzero(m.jnt_type == _FREE):
            b = int(m.jnt_bodyid[j])
            t = int(m.body_treeid[b])
            if m.body_parentid[b] != 0 or t < 0:
                continue
            self.tree_root[t] = b
            name = _strip_room(m.body(b).name)
            nb = int(m.tree_bodynum[t])
            mass = float(m.body_subtreemass[b])
            if (name.startswith(prefixes) or (nb > EXCLUDE_BODIES and (mass > EXCLUDE_MASS or name.endswith("root")))
                    or float(m.dof_damping[m.jnt_dofadr[j]]) >= 1e6):
                excl[t] = True
                self.excluded_names.append(name)
            elif mass <= SUPPORT_MASS:
                ok[t] = True                                         # heavier free trees are rigid supports (see SUPPORT_MASS)
        for b in range(1, m.nbody):                                  # robots attached without a free root, mocap stand-ins
            t = int(m.body_treeid[b])
            if t >= 0 and not ok[t] and _strip_room(m.body(b).name).startswith(prefixes):
                excl[t] = True
        self.tree_ok = ok
        # partners of the energy guard: never the robot or people, and never a tree driven by an actuator (a powered bed, a motorised
        # mechanism: its motor does work the guard cannot see)
        self.tree_excl = excl.copy()
        for i in range(m.nu):
            if m.actuator_trntype[i] == mujoco.mjtTrn.mjTRN_JOINT:
                t = int(m.body_treeid[m.jnt_bodyid[m.actuator_trnid[i, 0]]])
                if t >= 0:
                    self.tree_excl[t] = True
        self.tree_mass = np.where(self.tree_root >= 0, m.body_subtreemass[np.maximum(self.tree_root, 0)], 0.0)
        gb = m.geom_bodyid
        gt = np.where(gb > 0, m.body_treeid[gb], -1)
        mocap = m.body_mocapid[m.body_rootid[gb]] >= 0
        # per geom (index g + 1; index 0 is "no geom", flex contacts): tree of a participating geom + 1 (0 = support), side value of e
        tree1 = np.zeros(m.ngeom + 1, np.int64)
        side = np.zeros(m.ngeom + 1)
        for g in range(m.ngeom):
            t = int(gt[g])
            mat = self.materials[g]
            if mocap[g] or (t >= 0 and excl[t]):
                side[g + 1] = 0.0
            elif t >= 0 and ok[t]:
                tree1[g + 1] = t + 1
                side[g + 1] = e_object(mat)
            else:
                side[g + 1] = e_support(mat)
        self.geom_tree1, self.side_e = tree1, side
        self.events, self.released = [], {}
        self.t_last = -1.0
        self.stats = dict(opened=0, closed=0, clipped=0, timeout=0, released_writes=0, detect_calls=0, guarded=0, guard_J=0.0, impulse_J=0.0,
                          release_skipped_deep=0)
        self.log = []
        self.guard_log = []

    # ---------------------------------------------------------------- summaries
    def summary(self):
        m = self.mref()
        part = int(self.tree_ok.sum())
        bounce = int((self.side_e[1:][self.geom_tree1[1:] > 0] > 0).sum())
        nfree = int((self.tree_root >= 0).sum())
        return dict(installed=True, participating_trees=part, excluded_trees=len(self.excluded_names),
                    heavy_support_trees=nfree - part - len(self.excluded_names), excluded=self.excluded_names[:12],
                    bouncing_geoms=bounce, material_source=dict(self.mat_src), ngeom=int(m.ngeom) if m is not None else 0)

    def pair_e(self, g):
        """e of contact geom pairs g (n x 2, -1 = flex): min of the two sides, 0 unless a participating tree takes part."""
        g1 = g + 1
        e = np.minimum(self.side_e[g1[:, 0]], self.side_e[g1[:, 1]])
        return np.where((self.geom_tree1[g1[:, 0]] > 0) | (self.geom_tree1[g1[:, 1]] > 0), e, 0.0)

    # ---------------------------------------------------------------- helpers
    def _reset_if_rewound(self, d):
        if d.time < self.t_last:                                     # data was reset or set back without restore_state
            self.events.clear()
            self.released.clear()
        self.t_last = d.time

    def _dofs(self, m, d, trees):
        asleep = d.tree_asleep
        out = []
        for t in sorted(trees):
            if asleep[t] >= 0:                                       # asleep: its velocities are not changed
                continue
            a = int(m.tree_dofadr[t])
            out.extend(range(a, a + int(m.tree_dofnum[t])))
        return np.array(out, np.int64)

    def _energy(self, m, d, trees, v, post):
        """KE(v) + PE of the trees. post: called after the step (kinematics still at q_k): PE at q_{k+1} = PE(q_k) + h m (-g).v_com."""
        msk = np.zeros(m.nv)
        for t in trees:
            a = int(m.tree_dofadr[t])
            msk[a:a + int(m.tree_dofnum[t])] = 1.0
        vv = v * msk
        Mv = np.zeros(m.nv)
        mujoco.mj_mulM(m, d, Mv, vv)
        e = 0.5 * float(vv @ Mv)
        g = -m.opt.gravity
        for t in trees:
            r = int(m.tree_bodyadr[t])                               # the tree's root body (free root or the first body of a jointed tree)
            mass = float(m.body_subtreemass[r])
            e += mass * float(g @ d.subtree_com[r])
            if post:
                jac = np.zeros((3, m.nv))
                mujoco.mj_jacSubtreeCom(m, d, jac, r)
                e += m.opt.timestep * mass * float(g @ (jac @ v))
        return e

    def _kinetic(self, m, d, trees, v):
        msk = np.zeros(m.nv)
        for t in trees:
            a = int(m.tree_dofadr[t])
            msk[a:a + int(m.tree_dofnum[t])] = 1.0
        vv = v * msk
        Mv = np.zeros(m.nv)
        mujoco.mj_mulM(m, d, Mv, vv)
        return 0.5 * float(vv @ Mv)

    def _guard(self, m, d, evt, D=None, added=0.0):
        """Energy guard: while an event is open its contact only takes energy out, so the group (the event's trees and their contact
        partners) may never hold more than the lowest energy it had so far in the event (E_min; at the start the energy when each tree
        joined), plus `added` = what this event's own impulse just gave back (bounded by e^2 x the energy the contact took). Above that
        (+ slack) the group's awake velocities are scaled so that KE = ceiling - PE. A partner joining later raises E_min by its own energy.
        The energies compared are net of W_ext, the work that bodies outside the group did on it through their contacts since the event
        opened (_external_work): a driven drawer or door, a robot hand, keeps pushing a struck object while its event is open, and that
        energy is real (without it, a box slammed shut at 250 N had the cutlery and soap it pushed held back to their pre-event energy,
        so they sank through its 12-19 mm walls: s01 side_table, s02 run_west_oak drawer_a1)."""
        if not ENERGY_GUARD:
            return
        grp = set(evt["trees"]) | set(evt.get("partners", ()))
        Dg = self._dofs(m, d, grp)
        if not len(Dg):
            return
        E_grp = evt["E_pre"] + evt.get("E_partners", 0.0)
        W = evt.get("W_ext", 0.0)
        E_now = self._energy(m, d, grp, d.qvel, True) - W
        tol = GUARD_TOL_J + GUARD_TOL_REL * evt.get("KE_pre", 0.0)
        E_min = min(evt.get("E_min", E_grp), E_grp) + evt.get("E_min_add", 0.0)
        evt["E_min_add"] = 0.0
        ceiling = E_min + added
        if E_now <= ceiling + tol:
            evt["E_min"] = min(E_min, E_now) if not added else E_min
            return
        E_grp = ceiling
        E_now += W
        E_grp += W
        ke = self._kinetic(m, d, grp, d.qvel)
        target = max(E_grp - (E_now - ke), 0.0)
        f = min(math.sqrt(target / ke) if ke > 0 else 0.0, 1.0)
        d.qvel[Dg] *= f
        self.stats["guarded"] += 1
        self.stats["guard_J"] += E_now - E_grp
        evt["E_min"] = E_min
        if LOG:
            self.guard_log.append(dict(t=float(d.time), t_open=evt["t0"], trees=sorted(evt["trees"]), partners=sorted(evt.get("partners", ())),
                                       E_grp=E_grp, E_now=E_now, KE=ke, KE_after=ke * f * f))

    def _external_work(self, m, d, grp):
        """Work done on the trees grp in the step just taken by the contacts they have with moving bodies outside grp:
        h sum min(F.v_out, F.v_in), F the contact force on the grp side (world frame), v_out / v_in the outside / grp body's velocity at
        the contact point (v_{k+1}). F.v_in is the power the contact puts into the grp body, F.v_out what the outside body spends; the
        difference F.v_rel is the contact's own spring-damper. While the contact dissipates (F.v_rel <= 0) the credit is what the
        body really got (F.v_in); when it pushes the bodies apart faster than the outside body moves (F.v_rel > 0: a penetration
        recovered) only the outside body's share (F.v_out) is credited, so the energy a soft contact injects is still caught by the
        guard. Only a driven outside tree gives credit: one with an energy source of its own in this step (an applied force or torque,
        qfrc_applied / xfrc_applied, or an actuator force on its dofs). A passive outside body only hands back energy it got (a chair's
        footrest or the rug under its legs, books leaning on the struck one): crediting it let the energy circulate (ReadingStand,
        SpinMop: joints still turning at the end). Only power into the group counts (a step's credit is never negative): what the
        group gives away to an outside body is a real loss, already in E_now. Static and sleeping bodies give no credit."""
        n = d.ncon
        if n == 0:
            return 0.0
        g = d.contact.geom
        ok = (g[:, 0] >= 0) & (g[:, 1] >= 0)
        b1 = np.where(ok, m.geom_bodyid[np.maximum(g[:, 0], 0)], 0)
        b2 = np.where(ok, m.geom_bodyid[np.maximum(g[:, 1], 0)], 0)
        t1, t2 = m.body_treeid[b1], m.body_treeid[b2]
        G = np.fromiter(grp, np.int64, len(grp))
        in1, in2 = np.isin(t1, G), np.isin(t2, G)
        idx = np.flatnonzero(ok & (in1 ^ in2) & (d.contact.efc_address >= 0))
        if not len(idx):
            return 0.0
        src = np.abs(d.qfrc_applied) + np.abs(d.qfrc_actuator)       # driven trees: an energy source of their own this step
        driven = set(m.dof_treeid[src > 0].tolist()) | set(m.body_treeid[np.abs(d.xfrc_applied).sum(axis=1) > 0].tolist())
        w, f, jac = 0.0, np.zeros(6), np.zeros((3, m.nv))
        for i in idx.tolist():
            out_b, in_b = (int(b2[i]), int(b1[i])) if in1[i] else (int(b1[i]), int(b2[i]))
            t_out = int(m.body_treeid[out_b])
            if t_out < 0 or d.tree_asleep[t_out] >= 0 or t_out not in driven:
                continue                                             # static, asleep or passive: no energy source of its own
            mujoco.mj_contactForce(m, d, i, f)
            F = d.contact.frame[i].reshape(3, 3).T @ f[:3]           # force on geom2, world frame
            if not in2[i]:
                F = -F                                               # the grp body is geom1
            mujoco.mj_jac(m, d, jac, None, d.contact.pos[i], out_b)
            p_out = float(F @ (jac @ d.qvel))
            mujoco.mj_jac(m, d, jac, None, d.contact.pos[i], in_b)
            w += max(min(p_out, float(F @ (jac @ d.qvel))), 0.0)
        return m.opt.timestep * w

    def _partners(self, m, d):
        """pre-step2 (qvel = v_k, kinematics at q_k): every dynamic tree touching an open event's trees joins its partners with its energy now,
        before this step's contact forces act. Robot and people trees never join."""
        if not (ENERGY_GUARD and GUARD_PARTNERS and self.events) or d.ncon == 0:
            return
        g = d.contact.geom
        ok = (g[:, 0] >= 0) & (g[:, 1] >= 0)
        if not ok.any():
            return
        t1 = m.body_treeid[m.geom_bodyid[g[ok, 0]]]
        t2 = m.body_treeid[m.geom_bodyid[g[ok, 1]]]
        for evt in self.events:
            tr = evt["trees"]
            P = evt.setdefault("partners", set())
            new = set()
            for a, b in zip(t1.tolist(), t2.tolist()):
                for x, y in ((a, b), (b, a)):
                    if x in tr and y >= 0 and y not in tr and y not in P and not self.tree_excl[y]:
                        new.add(y)
            if new:
                e_new = self._energy(m, d, new, d.qvel, False)
                evt["E_partners"] = evt.get("E_partners", 0.0) + e_new
                if "E_min" in evt:
                    evt["E_min_add"] = evt.get("E_min_add", 0.0) + e_new
                P |= new

    def _dyn_body(self, m, g1, g2, trees):
        t2 = int(self.geom_tree1[g2 + 1]) - 1
        return int(m.geom_bodyid[g2]) if t2 in trees else int(m.geom_bodyid[g1])

    # ---------------------------------------------------------------- pre-step2 hook: release, detect
    def pre2(self, m, d):
        if self.events or self.released:
            self._reset_if_rewound(d)
        if self.released:
            self._release(m, d)
        if self.events:
            self._partners(m, d)
        ev = d.efc_vel
        if not ev.size or ev.min() >= -V_MIN:                        # idle: nothing approaches faster than V_MIN (any row; normal rows are a subset)
            return
        self._detect(m, d, ev)

    def _release(self, m, d):
        n = d.ncon
        if n == 0:
            self.released.clear()
            return
        con = d.contact
        g = con.geom
        adr = con.efc_address
        keys = g[:, 0].astype(np.int64) * self.ngeom + g[:, 1]
        rk = np.fromiter(self.released.keys(), np.int64, len(self.released))
        idx = np.flatnonzero(np.isin(keys, rk) & (adr >= 0))
        vn = d.efc_vel[adr[idx]]
        present = set(keys[idx].tolist())
        rel = {k: (v if isinstance(v, (tuple, list)) else (v, V_SEP)) for k, v in self.released.items()}   # (deadline, v_sep)
        vsep = np.array([rel[k][1] for k in keys[idx].tolist()])
        back = set(keys[idx][vn <= vsep].tolist())                  # stops for good once any of its contacts separates
        for k in list(self.released):                               # slower than its own v_sep (it settles, rocks or is wedged)
            if k not in present or k in back or d.time > rel[k][0]:
                del self.released[k]
        if not self.released:
            return
        deep = idx[con.dist[idx] < -RELEASE_MAX_DEPTH]
        if len(deep):                                                # a deep contact is never released: its key is dropped
            for k in set(keys[deep].tolist()):
                self.released.pop(k, None)
            if not self.released:
                return
        # a released pair must be alone: no other contact of its moving trees that is not itself released (a wall contact released
        # while a shower bar presses the box against the wall lets the bar push it in: first-aid box s04 r38, +0.40 J)
        gt = np.where(g >= 0, m.body_treeid[m.geom_bodyid[np.maximum(g, 0)]], -1)
        t_rel = set(gt[idx].ravel().tolist()) - {-1}
        if t_rel:
            rk = np.fromiter(self.released.keys(), np.int64, len(self.released))
            act = np.flatnonzero((adr >= 0) & ~np.isin(keys, rk))
            other = set(gt[act][np.isin(gt[act], list(t_rel)).any(axis=1)].ravel().tolist()) & t_rel
            if other:
                blocked = np.isin(gt[idx], list(other)).any(axis=1)
                for k in set(keys[idx][blocked].tolist()):
                    self.released.pop(k, None)
                idx, vn = idx[~blocked], vn[~blocked]
                vsep = vsep[~blocked]
                if not self.released or not len(idx):
                    return
        sep = idx[(vn > vsep) & (con.dist[idx] >= -RELEASE_MAX_DEPTH)]
        if len(sep):
            rk = np.fromiter(self.released.keys(), np.int64, len(self.released))
            sep = sep[np.isin(keys[sep], rk)]
            if len(sep):
                con.solimp[sep, 0] = MINIMP
                con.solimp[sep, 1] = MINIMP
                self.stats["released_writes"] += int(len(sep))

    def _detect(self, m, d, ev):
        n = d.ncon
        if n == 0:
            return
        self.stats["detect_calls"] += 1
        con = d.contact
        adr = con.efc_address
        vn = np.where(adr >= 0, ev[adr], 0.0)
        cand = np.flatnonzero(vn < -V_MIN)
        if not len(cand):
            return
        typ = d.efc_type[adr[cand]]
        cand = cand[(typ == _ELL) | (typ == _FRL)]                   # the first row is the normal row
        if not len(cand):
            return
        g = con.geom[cand]
        e = self.pair_e(g)
        sel = e > 0
        if self.released and sel.any():
            keys = g[:, 0].astype(np.int64) * self.ngeom + g[:, 1]
            sel &= ~np.isin(keys, np.fromiter(self.released.keys(), np.int64, len(self.released)))
        if not sel.any():
            return
        self._reset_if_rewound(d)
        pos, frame, fric, dim = con.pos, con.frame, con.friction, con.dim
        for i, gg, ei in zip(cand[sel].tolist(), g[sel].tolist(), e[sel].tolist()):
            g1, g2 = gg
            trees = frozenset(int(self.geom_tree1[x + 1]) - 1 for x in (g1, g2) if self.geom_tree1[x + 1] > 0)
            evt = next((x for x in self.events if x["trees"] & trees), None)
            if evt is None:
                evt = dict(trees=set(trees), t0=float(d.time), E_pre=self._energy(m, d, trees, d.qvel, False), pts=[], e_max=0.0,
                           KE_pre=self._kinetic(m, d, trees, d.qvel),
                           E_tree={t: self._energy(m, d, (t,), d.qvel, False) for t in trees},
                           KE_tree={t: self._kinetic(m, d, (t,), d.qvel) for t in trees})
                self.events.append(evt)
                self.stats["opened"] += 1
            elif not trees <= evt["trees"]:
                new = trees - evt["trees"]
                e_new = self._energy(m, d, new, d.qvel, False)
                evt["E_pre"] += e_new                                     # a tree joining later brings its own energy before its impact
                if "E_min" in evt:
                    evt["E_min_add"] = evt.get("E_min_add", 0.0) + e_new
                evt["KE_pre"] = evt.get("KE_pre", 0.0) + self._kinetic(m, d, new, d.qvel)
                evt.setdefault("E_tree", {}).update({t: self._energy(m, d, (t,), d.qvel, False) for t in new})
                evt.setdefault("KE_tree", {}).update({t: self._kinetic(m, d, (t,), d.qvel) for t in new})
                evt["trees"] |= new
            b = self._dyn_body(m, g1, g2, evt["trees"])
            loc = d.xmat[b].reshape(3, 3).T @ (pos[i] - d.xpos[b])
            key = g1 * self.ngeom + g2
            vin = -float(vn[i])
            hit = next((p for p in evt["pts"] if p["key"] == key and np.linalg.norm(p["loc"] - loc) < R_MATCH), None)
            if hit is None:
                evt["pts"].append(dict(key=key, body=b, loc=loc, vin=vin, e=ei, b1=int(m.geom_bodyid[g1]), b2=int(m.geom_bodyid[g2]),
                                       frame=frame[i].reshape(3, 3).copy(), mu=float(fric[i, 0]) if dim[i] >= 3 else 0.0))
            else:
                hit["vin"] = max(hit["vin"], vin)
            evt["e_max"] = max(evt["e_max"], ei)

    # ---------------------------------------------------------------- post-step hook: close events
    def post(self, m, d):
        for evt in list(self.events):
            D = self._dofs(m, d, evt["trees"])
            if not len(D):                                           # everything fell asleep: nothing to do
                self.events.remove(evt)
                continue
            if ENERGY_GUARD:
                evt["W_ext"] = evt.get("W_ext", 0.0) + self._external_work(m, d, set(evt["trees"]) | set(evt.get("partners", ())))
            self._guard(m, d, evt)
            rows = self._rows(m, d, evt)
            if rows is None:
                self.events.remove(evt)
                continue
            J = self._jac(m, d, rows, D)
            v = J @ d.qvel[D]
            vin = rows["vin"]
            crit = float((vin * v[0::3]).sum() / vin.sum()) if vin.sum() > 0 else 0.0
            timeout = d.time - evt["t0"] > T_OPEN
            if crit < -V_EPS and not timeout:
                continue                                             # still compressing
            self.events.remove(evt)
            self.stats["timeout"] += int(timeout)
            self._close(m, d, evt, rows, J, v, D)

    def _rows(self, m, d, evt):
        """Rows (vectorised): the current contacts of the struck body pairs that really touch (see the module docstring), target
        e v_in when the contact matches a struck point (same geom pair and body, within R_MATCH in the body frame), else 0. No row for
        a contact with any other body, for a contact apart (dist > includemargin + DIST_TOUCH), for a predicted contact whose depth the true distance
        does not confirm, and none for a struck point whose contact is gone. None when no row is left."""
        n = d.ncon
        P = evt["pts"]
        if not n or not P:
            return None
        nb = int(m.nbody)
        pairs = np.unique(np.array([min(p["b1"], p["b2"]) * nb + max(p["b1"], p["b2"]) for p in P], np.int64))
        con = d.contact
        g = con.geom
        ok = (con.efc_address >= 0) & (g[:, 0] >= 0) & (g[:, 1] >= 0) & (con.dist <= con.includemargin + DIST_TOUCH)
        if not ok.any():
            return None
        gb = np.where(g >= 0, m.geom_bodyid[np.maximum(g, 0)], -1)
        code = np.minimum(gb[:, 0], gb[:, 1]).astype(np.int64) * nb + np.maximum(gb[:, 0], gb[:, 1])
        idx = np.flatnonzero(ok & np.isin(code, pairs))
        deep = idx[con.dist[idx] < -PRED_CHECK]
        if len(deep):                                                # predicted contacts: false depth at a real gap (or a smaller real one)
            drop = [i for i in deep.tolist() if mujoco.mj_geomDistance(m, d, int(g[i, 0]), int(g[i, 1]), 0.05, None)
                    > float(con.dist[i]) + PRED_TOL]
            if drop:
                idx = np.setdiff1d(idx, np.array(drop, np.int64))
                self.stats["rows_predicted"] = self.stats.get("rows_predicted", 0) + len(drop)
        if not len(idx):
            return None
        trees1 = np.zeros(int(m.ntree) + 1, bool)
        trees1[[t + 1 for t in evt["trees"]]] = True
        pkey = np.array([p["key"] for p in P], np.int64)
        ploc = np.array([p["loc"] for p in P]).reshape(-1, 3)
        pbody = np.array([p["body"] for p in P], np.int64)
        g = g[idx]
        gb = gb[idx]
        dyn2 = trees1[self.geom_tree1[g[:, 1] + 1]]
        bb = np.where(dyn2, gb[:, 1], gb[:, 0])
        cpos = con.pos[idx]
        Rm = d.xmat[bb].reshape(-1, 3, 3)
        loc = np.einsum("nji,nj->ni", Rm, cpos - d.xpos[bb])
        keys = g[:, 0].astype(np.int64) * self.ngeom + g[:, 1]
        dist = np.linalg.norm(loc[:, None, :] - ploc[None, :, :], axis=2)
        dist = np.where((keys[:, None] == pkey[None, :]) & (bb[:, None] == pbody[None, :]), dist, np.inf)
        j = dist.argmin(1)
        hit = dist[np.arange(len(idx)), j] < R_MATCH
        pe = np.array([p["e"] for p in P])
        pv = np.array([p["vin"] for p in P])
        tgt = np.where(hit, pe[j] * pv[j], 0.0)
        vin = np.where(hit, pv[j], 0.0)
        e_row = np.where(hit, pe[j], 0.0)
        return dict(pos=cpos, frame=con.frame[idx].reshape(-1, 3, 3), b1=gb[:, 0], b2=gb[:, 1], tgt=tgt, vin=vin, e=e_row,
                    mu=np.where(con.dim[idx] >= 3, con.friction[idx, 0], 0.0), key=keys, dist=con.dist[idx].copy(),
                    pair=code[idx], nvirt=0, trees1=trees1)

    def _jac(self, m, d, rows, D):
        """Contact-frame Jacobian rows (n, t1, t2 per row; velocity of body2 relative to body1) on the dofs D. One mj_jacBody per body
        of the group, the point offset vectorised: Jp(p) = Jp(o) - [p - o]x Jr. Bodies outside the group (supports) count as fixed."""
        k = len(rows["pos"])
        J = np.zeros((k, 3, len(D)))
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        trees1 = rows["trees1"]
        for sgn, bs in ((-1.0, rows["b1"]), (1.0, rows["b2"])):
            for b in np.unique(bs):
                b = int(b)
                if b == 0 or not trees1[int(m.body_treeid[b]) + 1]:
                    continue
                mujoco.mj_jacBody(m, d, jp, jr, b)
                sel = np.flatnonzero(bs == b)
                r = rows["pos"][sel] - d.xpos[b]                      # (s, 3)
                JpD, JrD = jp[:, D], jr[:, D]                         # (3, nD)
                # [r]x Jr  row-wise: r x (Jr column)
                cross = np.stack([r[:, 1, None] * JrD[2] - r[:, 2, None] * JrD[1],
                                  r[:, 2, None] * JrD[0] - r[:, 0, None] * JrD[2],
                                  r[:, 0, None] * JrD[1] - r[:, 1, None] * JrD[0]], axis=1)   # (s, 3, nD)
                J[sel] += sgn * (JpD[None] - cross)
        J = np.einsum("kij,kjn->kin", rows["frame"], J)
        return J.reshape(3 * k, len(D))

    def _close(self, m, d, evt, rows, J, v, D):
        # only the trees that have a row take part: the impulse changes no other body (W = M^-1 J^T is zero on every other tree)
        rt = set()
        for b in np.concatenate([rows["b1"], rows["b2"]]).tolist():
            t = int(m.body_treeid[b]) if b > 0 else -1
            if t >= 0 and t in evt["trees"]:
                rt.add(t)
        keep = np.flatnonzero(np.isin(np.asarray(m.dof_treeid)[D], np.fromiter(rt, np.int64, len(rt))))
        if not len(keep):
            return
        D, J = D[keep], J[:, keep]
        nD = len(D)
        E = np.zeros((nD, m.nv))
        E[np.arange(nD), D] = 1.0
        X = np.zeros((nD, m.nv))
        mujoco.mj_solveM(m, d, X, E)
        Minv = X[:, D]                                               # the rows' trees are whole kinematic trees: exact block
        W = Minv @ J.T                                               # (nD, 3k)
        lam, it = pgs(J, W, v, rows["tgt"], rows["mu"], PGS_ITERS)
        dq = W @ lam
        Mdq = np.linalg.solve(Minv, dq)
        a2 = float(dq @ Mdq)
        b1 = float(lam @ v)
        dke1 = b1 + 0.5 * a2
        # (a) the measured approach energy of each struck pair with a row: the kinetic energy a plastic impact at its struck rows
        # would take out, 1/2 v_in^T A_SS^+ v_in (A_SS = J_n M^-1 J_n^T over those rows; one row: 1/2 v_in^2 / A_nn), at most the
        # pair's own kinetic energy when it joined the event; times e^2 of the pair
        allowed_pairs = 0.0
        struck = rows["vin"] > 0
        for pc in np.unique(rows["pair"][struck]).tolist():
            S = np.flatnonzero(struck & (rows["pair"] == pc))
            Jn = J[3 * S]
            A = Jn @ W[:, 3 * S]
            vs = rows["vin"][S]
            ea = 0.5 * float(vs @ np.linalg.pinv(A, rcond=1e-8, hermitian=True) @ vs)
            b1_, b2_ = divmod(int(pc), int(m.nbody))
            ke = sum(evt.get("KE_tree", {}).get(int(m.body_treeid[b]), 0.0) for b in {b1_, b2_} if b > 0)
            allowed_pairs += float(rows["e"][S].max()) ** 2 * min(max(ea, 0.0), ke if evt.get("KE_tree") else ea)
        # (b) what the rows' trees lost since they joined the event
        E_now = self._energy(m, d, rt, d.qvel, True)
        E_join = sum(evt.get("E_tree", {}).get(t, 0.0) for t in rt) if evt.get("E_tree") else evt["E_pre"]
        Wc = max(E_join - E_now, 0.0)
        allowed = min(evt["e_max"] ** 2 * Wc, allowed_pairs)
        s = 1.0
        if dke1 > allowed:
            s = (-b1 + math.sqrt(max(b1 * b1 + 2.0 * a2 * allowed, 0.0))) / a2 if a2 > 0 else 0.0
            s = min(max(s, 0.0), 1.0)
            self.stats["clipped"] += 1
        d.qvel[D] += s * dq
        added = max(s * b1 + 0.5 * s * s * a2, 0.0)
        self.stats["impulse_J"] += added                              # kinetic energy the impulses gave back (bounded above; tests read it)
        self._guard(m, d, evt, added=added)
        self.stats["closed"] += 1
        imp = rows["tgt"] > 0
        got = imp & (lam[0::3] > 0) & (rows["dist"] >= -RELEASE_MAX_DEPTH)
        self.stats["release_skipped_deep"] += int((imp & (lam[0::3] > 0) & (rows["dist"] < -RELEASE_MAX_DEPTH)).sum())
        for key, t_ in zip(rows["key"][got].tolist(), rows["tgt"][got].tolist()):
            vs = max(V_SEP, RELEASE_VFRAC * s * t_)
            old = self.released.get(int(key))
            if isinstance(old, (tuple, list)):
                vs = min(vs, old[1])
            self.released[int(key)] = (float(d.time) + T_RELEASE, vs)
        if LOG:
            vout = v + s * (J @ dq)
            rat = vout[0::3][got] / rows["tgt"][got]
            dke = s * b1 + 0.5 * s * s * a2
            self.log.append(dict(t=float(d.time), t_open=evt["t0"], trees=sorted(evt["trees"]), row_trees=sorted(rt), nrow=len(rows["tgt"]),
                                 nvirt=rows["nvirt"], npts=len(evt["pts"]), v_in=max(p["vin"] for p in evt["pts"]), e=[p["e"] for p in evt["pts"]],
                                 e_max=evt["e_max"], scale=s, E_pre=evt["E_pre"], E_join=E_join, E_now=E_now, E_after=E_now + dke, dKE=dke,
                                 allowed=allowed, allowed_pairs=allowed_pairs, allowed_lost=evt["e_max"] ** 2 * Wc,
                                 dE=E_now + dke - E_join, vn_ratio=float(rat.mean()) if len(rat) else None, pgs_it=it,
                                 KE_pre=evt.get("KE_pre"), KE_post=self._kinetic(m, d, evt["trees"], d.qvel)))

    # ---------------------------------------------------------------- checkpoints
    def capture(self):
        return dict(events=copy.deepcopy(self.events), released=dict(self.released), t_last=self.t_last)

    def restore(self, saved):
        self.events = copy.deepcopy(saved["events"]) if saved else []
        self.released = dict(saved["released"]) if saved else {}
        self.t_last = saved.get("t_last", -1.0) if saved else -1.0


def pgs(J, W, v, b, mu, iters, tol=PGS_TOL):
    """Projected Gauss-Seidel on the rows (n, t1, t2 per contact) in the group's dof space: the velocity change dq = W lam (W = M^-1 J^T)
    is kept up to date, so each row costs two small products (3 x nD). Normal: lam_n >= 0, vn' >= b, complementarity; tangential:
    target zero slip with the 2x2 block, projected onto |lam_t| <= mu lam_n. Stops when no impulse changes by more than
    tol + PGS_RTOL x the largest impulse. Returns (lam, iterations)."""
    k = len(b)
    nD = W.shape[0]
    lam = [0.0] * (3 * k)
    dq = np.zeros(nD)
    Jb = J.reshape(k, 3, nD)
    WbT = np.ascontiguousarray(W.T.reshape(k, 3, nD).transpose(0, 2, 1))          # (k, nD, 3)
    Ab = np.einsum("kin,kni->ki", Jb, WbT)[:, 0]                                  # A_nn
    Ab3 = np.einsum("kin,knj->kij", Jb, WbT)                                      # diagonal 3x3 blocks of A = J M^-1 J^T
    vb = v.reshape(k, 3).tolist()
    Ann = Ab.tolist()
    mul = [float(x) for x in mu]
    bl = [float(x) for x in b]
    Bi = [None] * k
    Atn = Ab3[:, 1:, 0].tolist()
    for i in range(k):
        if mul[i] > 0:
            Bi[i] = np.linalg.inv(Ab3[i, 1:, 1:] + 1e-12 * np.eye(2)).tolist()
    Jl = [Jb[i] for i in range(k)]
    Wl = [WbT[i] for i in range(k)]
    it = 0
    for it in range(1, iters + 1):
        dmax, lmax = 0.0, 0.0
        for i in range(k):
            a = Ann[i]
            if a <= 1e-12:
                continue
            r = 3 * i
            u0, u1, u2 = (Jl[i] @ dq).tolist()
            vi = vb[i]
            u0 += vi[0]
            l0 = lam[r]
            ln = l0 - (u0 - bl[i]) / a
            if ln < 0.0:
                ln = 0.0
            dl = ln - l0
            d1 = d2 = 0.0
            if Bi[i] is not None:
                t = Atn[i]
                ut1, ut2 = u1 + vi[1] + t[0] * dl, u2 + vi[2] + t[1] * dl
                B = Bi[i]
                o1, o2 = lam[r + 1], lam[r + 2]
                n1, n2 = o1 - (B[0][0] * ut1 + B[0][1] * ut2), o2 - (B[1][0] * ut1 + B[1][1] * ut2)
                nr = math.hypot(n1, n2)
                cap = mul[i] * ln
                if nr > cap:
                    f = cap / nr if nr > 0 else 0.0
                    n1, n2 = n1 * f, n2 * f
                d1, d2 = n1 - o1, n2 - o2
                lam[r + 1], lam[r + 2] = n1, n2
            lam[r] = ln
            if dl != 0.0 or d1 != 0.0 or d2 != 0.0:
                dq += Wl[i] @ np.array((dl, d1, d2))
                dmax = max(dmax, abs(dl), abs(d1), abs(d2))
            lmax = max(lmax, ln)
        if dmax <= tol + PGS_RTOL * lmax:
            break
    return np.array(lam), it


# ------------------------------------------------------------------------------------------------ install / hooks / state
_ROOMS = {}                 # id(data) -> Room


def _room(m, d):
    r = _ROOMS.get(id(d))
    if r is None or r.dref() is not d or r.mref() is not m:
        return None
    return r


def _pre2_hook(m, d):
    if ENABLED and _ROOMS:
        r = _room(m, d)
        if r is not None:
            r.pre2(m, d)


def _post_hook(m, d):
    if ENABLED and _ROOMS:
        r = _ROOMS.get(id(d))
        if r is not None and r.events and r.dref() is d:
            r.post(m, d)


def _capture(data):
    r = _ROOMS.get(id(data))
    return r.capture() if r is not None and r.dref() is data else None


def _restore(data, saved):
    r = _ROOMS.get(id(data))
    if r is not None and r.dref() is data:
        r.restore(saved)


def install(model, data, geom_material=None):
    """Install restitution on this room (model, data). Idempotent: a second call on the same model and data returns the summary of the
    first. geom_material: optional {geom id or name: material} that wins over the derived materials. Returns a summary dict."""
    r = _room(model, data)
    if r is not None:
        return dict(r.summary(), again=True)
    for k in [k for k, v in _ROOMS.items() if v.dref() is None or v.mref() is None]:
        del _ROOMS[k]
    if model.opt.integrator != int(mujoco.mjtIntegrator.mjINT_DISCRETE):
        return dict(installed=False, reason="needs the discrete integrator (contact changes after mj_step1)")
    r = Room(model, data, geom_material)
    _ROOMS[id(data)] = r
    step.register_contact_hook(_pre2_hook)
    step.register_post_hook(_post_hook)
    step.register_state("restitution", _capture, _restore)
    return r.summary()


def uninstall(model=None, data=None):
    """Remove the module from this room (data), or from every room (no data). The hooks are unregistered when no room is left."""
    if data is None:
        _ROOMS.clear()
    else:
        _ROOMS.pop(id(data), None)
    if not _ROOMS:
        step.unregister_contact_hook(_pre2_hook)
        step.unregister_post_hook(_post_hook)


def room(data):
    """The installed Room of this data (stats, log, materials), or None."""
    r = _ROOMS.get(id(data))
    return r if r is not None and r.dref() is data else None

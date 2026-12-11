"""S03's one flex object (soft-goods rule, category 5): the wet garment of the balcony drying-pole task. S01's calibrated
jersey cloth (benchmark/s01/data/soft.json `garment_jersey`: real thickness and in-plane stiffness, E matched to bending, soft cloth
contact by default) made wet: twice the dry T-shirt's mass and twice its air damping. Built only when an opening asks for it (adapter
option wet_garment=True, the hang-wet-garment task); every other opening has no flex.

Start: the garment lies flat on the balcony floor under the drying rack (it has slipped off the rack), in the
clear patch (about 0.86 x 0.63 m) between the floor cloths, the periwinkle pots and the tea table; only the floor touches it. A flat
cloth on the flat floor is its own rest shape, so it is at rest from step 0 and all its vertex trees sleep within a fraction of a
second. The earlier start (flat 0.23 m above the laundry bag on the washer) never came to rest: 0/88 trees asleep after 10 s, 14 mm into
the jug's hull, about 10 ms/step for the whole episode. Measured alternatives that were not taken: the folding stool's slatted seat (the
1 mm cloth on ~40 hulls never sleeps), the washer top (blocked by the laundry bag and the jug), starting asleep with mjSLEEP_INIT
(in a toy model MuJoCo 4.0.1 aborts, "mj_sleep: found sleeping tree in island", once a sleeping cloth tree touches an awake one).

Success check (PoleCheck, read by S03Backend): the garment hangs on a drying pole when the rack carrier's two poles carry >= 0.8 of its
weight (vertical part of the contact forces, read every 20 ms) without a break for >= 1 s, no robot or person geom touches it and no
vertex is below 0.05 m. The same rule as S04's towel on the heated rail (benchmark/s04/devices/towel.py, FlexTowel.support).

Readable states (S03Backend.obs, only in an opening with the garment):
  @s03.garment_on_pole     bool   hung on a drying pole by the rule above
  @s03.garment_pole_share  float  share of its weight the poles carry (last awake reading; while every vertex tree sleeps there are
                                  no contact rows and the last awake reading stands: nothing can change it without waking the cloth)
"""
import os

import mujoco
import numpy as np

from roboaide import paths
from roboaide.physics import soft_surface as SS

NAME = "wet_garment"
SPEC_FILE = os.path.join(paths.ROOT, "benchmark", "s01", "data", "soft.json")
WET_MASS_KG = 0.34                    # a jersey T-shirt 0.17 kg dry (soft.json items) holds about its own weight in water after spinning
WET_AIR_DAMPING = 6 * 0.00153  # N·s/m per vertex: 6x soft.json air_damping_Ns_m for the wet, heavier cloth (2x never slept; 6x sleeps by 5 s)
GRID_M = 0.07                         # 88 vertices: drapes over the pole on both sides (0.05 slid off one side), ~no extra ms/step
POS = (2.845, 4.605, 0.001)           # flat on the balcony floor (top z = 0), the vertex radius (1 mm) above it: x 2.495-3.195, y 4.36-4.85
EULER = (0, 0, 0)                     # the 0.7 m side along x, parallel to the poles
POLES = ("crank_rack_carrier_prim0", "crank_rack_carrier_prim1")     # the carrier's two drying poles (cylinders, r 9.5 mm)
FLOOR_Z = 0.05                        # no vertex below this (m) for the garment to count as hung
HUNG_SHARE, HUNG_HOLD_S = 0.8, 1.0    # the poles carry >= 80 % of its weight, without a break for 1 s
SAMPLE_S = 0.02                       # the support is read every 20 ms (10 steps); the hold timer runs every step
OBS_KEYS = ("@s03.garment_on_pole", "@s03.garment_pole_share")


def spec():
    s = SS.load(SPEC_FILE, "garment_jersey")
    s = dict(s, name=NAME, mass_kg=WET_MASS_KG, air_damping_Ns_m=WET_AIR_DAMPING)
    if GRID_M:
        s["grid_m"] = GRID_M
    return s


def xml():
    return SS.flex_xml(spec(), pos=POS, euler=EULER, name=NAME)


def after_compile(model):
    """Per-vertex air damping on the vertex bodies' slide dofs (the flex has dof=full: each vertex body has three slides)."""
    n = 0
    for j in range(model.njnt):
        if model.body(model.jnt_bodyid[j]).name.startswith(NAME + "_"):
            model.dof_damping[model.jnt_dofadr[j]] = WET_AIR_DAMPING
            n += 1
    return n


class PoleCheck:
    """The hung-on-the-pole state of the garment, updated every physics step (step) and read by the grader (observables)."""

    def __init__(self, model, data):
        self.m, self.d = model, data
        self.flex = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_FLEX, NAME)
        a, n = int(model.flex_vertadr[self.flex]), int(model.flex_vertnum[self.flex])
        self.bodies = np.array(model.flex_vertbodyid[a:a + n], int)
        self.trees = np.array(sorted({int(model.body_treeid[b]) for b in self.bodies}), int)
        self.poles = [g for g in (mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, p) for p in POLES) if g >= 0]
        self.weight = float(model.body_mass[self.bodies].sum() * abs(model.opt.gravity[2]))
        self._f6 = np.zeros(6)
        self._hung_s, self._since = 0.0, 1.0
        self._last = dict(ok=False, share=0.0, touched=False, low=False)

    @classmethod
    def bind(cls, model, data):
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_FLEX, NAME) < 0:
            return None
        return cls(model, data)

    def support(self, actor_geoms=None):
        """One reading: the vertical force the poles push the garment up with, whether a robot / person geom touches it, whether a
        vertex is near the floor. None while a vertex tree sleeps (no contact rows; the last awake reading stands)."""
        m, d = self.m, self.d
        if (d.tree_asleep[self.trees] >= 0).any():
            return None
        low = bool(d.xpos[self.bodies, 2].min() < FLOOR_Z)
        load, touched = 0.0, False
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
            on_pole = np.isin(other, self.poles)
            for i, fst in zip(rows[on_pole], first[on_pole]):
                mujoco.mj_contactForce(m, d, int(i), self._f6)
                fz = float(d.contact.frame[i, 2::3] @ self._f6[:3])     # world z of the force on the second side (frame rows: normal, t1, t2)
                load += -fz if fst else fz
        share = load / self.weight if self.weight > 0 else 0.0
        return dict(ok=bool(share >= HUNG_SHARE and not touched and not low), share=round(float(share), 3), touched=touched, low=low)

    def step(self, dt, actor_geoms=None):
        self._since += dt
        if self._since >= SAMPLE_S - 1e-9:          # one reading every SAMPLE_S (~0.2 ms per reading with ~20 bar contacts)
            self._since = 0.0
            r = self.support(actor_geoms)
            if r is not None:
                self._last = r
        self._hung_s = self._hung_s + dt if self._last["ok"] else 0.0

    def state(self):
        return dict(self._last, on=bool(self._hung_s >= HUNG_HOLD_S), held_s=round(self._hung_s, 3))

    def observables(self):
        r = self.state()
        return {"@s03.garment_on_pole": r["on"], "@s03.garment_pole_share": float(r["share"])}

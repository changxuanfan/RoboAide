"""The contact and joint class tables of roboaide/physics/materials.py against the engine (MuJoCo 4.1.0), no room build:

1. refsafe as measured: the time constant the engine uses (from efc_KBIP: B = 2 / (d_max x time constant)) is materials.refsafe_tc:
   as written while time constant x damping ratio >= timestep, otherwise timestep / damping ratio (at the 2 ms step: 0.002 1 and
   0.003 1.25 as written, 0.001 1.5 -> 1.33 ms, 0.003 0.5 -> 4 ms), within 0.05 % (the engine caps K at 1 / (d_max x timestep)^2
   and B at about 2 x ratio / (d_max x timestep); 0.002 1 sits on that boundary). Refsafe touches the normal row only.
2. Mixing (solmix "series"): materials.mixed() gives the contact solref / solimp the engine reports for every pair of contact
   classes (four material classes, the light contact, the special classes), and agrees with selfcollide.mix.
3. The mix matrix: no pair of standard-form classes mixes stiffer than its stiffer side (time constant x damping ratio), and every
   mixed time constant x damping ratio is at least one timestep (so refsafe leaves it as written). The rollator seat's measured
   contact_solref "0.002 1" stays outside the table.
4. The step's friction cap: step.friction_b0 equals the damping B of the engine's friction rows, standard and direct form: the
   written time constant, no refsafe on friction rows.
5. Joint springs: the discrete step is implicit in stiffness and damping (one-step map of a hinge spring against
   1 / (1 + c·dt/I + k·dt²/I)), so no armature guard: joint_dynamics' spring roles and tuned_joint's authored and stored springs get
   the armature rule alone, and the written damping is materials.spring_damping (c - k·dt, not below 0).
6. Constants: hands.PAD_SOLREF is materials.PAD_SOLREF; FLOOR_FRICTION / WALL_FRICTION come from the material table; every role
   alias names a role; limit classes and the precedence of limit_solref / limit_solimp; LIMIT_SOLIMP is gone.

    PYTHONPATH=. .venv/bin/python tests/unit/physics/test_contact_table.py
"""
import itertools
import math

import mujoco
import numpy as np

from roboaide.physics import materials as MT
from roboaide.physics import model as world
from roboaide.physics import selfcollide as SC
from roboaide.physics import step as stepper
from tests.helpers import Check

C = Check("contact and joint class tables")
DT = world.PHYSICS["timestep"]
IMP = "0.99 0.999 0.001 0.5 2"


def _pair_model(a, b):
    """A box resting 1 mm into a plane; a, b: attribute strings of the plane and the box."""
    P = world.PHYSICS
    xml = (f'<mujoco><option timestep="{DT}" integrator="discrete" cone="elliptic" impratio="30" solmix="{P["solmix"]}" '
           f'fricmix="{P["fricmix"]}"/><worldbody>'
           f'<geom name="p" type="plane" size="1 1 .1"{a}/>'
           f'<body pos="0 0 0.049"><freejoint/><geom name="b" type="box" size=".05 .05 .05"{b}/></body></worldbody></mujoco>')
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    return m, d


def _engine_rows(solref, solimp=IMP):
    """(normal-row K, B, first friction-row B, data) of a contact whose box side carries solref (box priority 1: its own parameters)."""
    m, d = _pair_model(f' solref="0.004 1.5" solimp="{IMP}"', f' solref="{solref}" solimp="{solimp}" priority="1"')
    i = int(np.flatnonzero(d.efc_type == int(mujoco.mjtConstraint.mjCNSTR_CONTACT_ELLIPTIC))[0])
    return float(d.efc_KBIP[i][0]), float(d.efc_KBIP[i][1]), float(d.efc_KBIP[i + 1][1]), d


# 1. refsafe as measured
rows = []
for sr in ("0.004 1.5", "0.002 1", "0.003 1.25", "0.001 1.5", "0.003 0.5", "0.0015 2", "0.005 1.5", "0.02 1"):
    tc, z = (float(x) for x in sr.split())
    _, B, _, _ = _engine_rows(sr)
    rows.append((sr, 2.0 / (0.999 * B), MT.refsafe_tc(tc, z, DT)))
C.ok("refsafe: the engine's time constant is materials.refsafe_tc (as written while tc x ratio >= timestep, else timestep / ratio)",
     all(abs(e - p) <= 1e-3 * p for _, e, p in rows),
     "; ".join(f"{s}: engine {e * 1e3:.4f} ms, table {p * 1e3:.4f} ms" for s, e, p in rows))
C.ok("refsafe: 4 ms is the project's floor, not the engine's (0.002 1 and 0.003 1.25 are used as written)",
     abs(rows[1][1] - 0.002) < 2e-6 and abs(rows[2][1] - 0.003) < 2e-6 and abs(rows[3][1] - max(0.001, DT / 1.5)) < 2e-6
     and abs(rows[4][1] - max(0.003, DT / 0.5)) < 4e-6)

# 2. mixing against the engine and selfcollide.mix
CLASSES = list(MT.CONTACT) + ["light"] + list(MT.SPECIAL)


def _attr(name):
    c = MT.contact_class(name)
    return f' solref="{c["solref"]}" solimp="{c["solimp"]}" priority="{c.get("priority", 0)}"'


def _sc(c):
    return dict(priority=int(c.get("priority", 0)), condim=3, friction=(1.0, 0.005, 0.0001, 0.0001, 0.0001),
                solref=tuple(float(x) for x in c["solref"].split()), solimp=tuple(float(x) for x in c["solimp"].split()), margin=0.0, gap=0.0)


bad, n = [], 0
for a, b in itertools.product(CLASSES, repeat=2):
    m, d = _pair_model(_attr(a), _attr(b))
    if d.ncon == 0:
        bad.append(f"{a}/{b}: no contact")
        continue
    sr_e, si_e = np.array(d.contact[0].solref), np.array(d.contact[0].solimp)
    sr_t, si_t = MT.mixed(a, b)
    sc = SC.mix(_sc(MT.contact_class(a)), _sc(MT.contact_class(b)))
    n += 1
    if not (np.allclose(sr_e, sr_t, rtol=1e-6, atol=1e-9) and np.allclose(si_e, si_t, rtol=1e-6, atol=1e-9)
            and np.allclose(sc["solref"], sr_t, rtol=1e-9) and np.allclose(sc["solimp"], si_t, rtol=1e-9)):
        bad.append(f"{a}/{b}: engine {sr_e.round(6).tolist()} {si_e.round(6).tolist()} table {np.round(sr_t, 6).tolist()} "
                   f"{np.round(si_t, 6).tolist()} selfcollide {np.round(sc['solref'], 6).tolist()}")
C.ok(f"mixing: materials.mixed matches the engine's contact solref / solimp and selfcollide.mix for all {n} class pairs", not bad,
     "; ".join(bad[:5]))

# 3. the mix matrix: nothing below 2 x timestep, refsafe leaves every pair as written
low = []
for a, b in itertools.combinations_with_replacement(CLASSES, 2):
    sr, _ = MT.mixed(a, b)
    if sr[0] <= 0:
        continue                                           # direct form (latch tips): not a time constant
    sides = [[float(x) for x in MT.contact_class(c)["solref"].split()] for c in (a, b)]
    stiffest = min(t * z for t, z in sides if t > 0) if all(t > 0 for t, _ in sides) else 0.0
    if sr[0] * sr[1] < DT - 1e-12 or sr[0] * sr[1] < stiffest - 1e-12:
        low.append(f"{a}/{b} {sr[0] * 1e3:.2f} ms x {sr[1]:.2f}")
# Series mixing also mixes the damping ratio, so a pair can come out with a time constant a little under either side's (hard 4 ms x 1.5
# with tissue 4 ms x 1.0: 3.79 ms x 1.35): its stiffness (time constant x ratio, 5.1 ms) stays between the two sides', only the
# damping is a little higher.
C.ok("mix matrix: no standard-form class pair is stiffer than its stiffer side (time constant x ratio), and refsafe never rewrites one",
     not low, "; ".join(low))
hard_rubber, pad_hard = MT.mixed("hard", "rubber")[0][0], MT.mixed("pad", "hard")[0][0]
C.ok("mix matrix: the series anchors (hard-rubber 6.32 ms, pad-hard 7.62 ms, the priority-1 spring surface keeps its 5 ms)",
     abs(hard_rubber - math.sqrt(0.5 * (0.004 ** 2 + 0.008 ** 2))) < 1e-12 and abs(pad_hard - math.sqrt(0.5 * (0.004 ** 2 + 0.010 ** 2))) < 1e-12 and abs(MT.mixed("spring_surface", "cushion")[0][0] - 0.005) < 1e-12,
     f"hard-rubber {hard_rubber * 1e3:.2f} ms, pad-hard {pad_hard * 1e3:.2f} ms")
C.ok("classes: the hard class is the world default contact (model.PHYSICS) and the chosen class values are unchanged",
     MT.CONTACT["hard"]["solref"] == world.PHYSICS["solref"] and MT.CONTACT["hard"]["solimp"] == world.PHYSICS["solimp"]
     and [MT.CONTACT[k]["solref"] for k in ("hard", "rubber", "soft", "cushion")] == ["0.004 1.5", "0.008 1.5", "0.01 1.5", "0.02 1.5"]
     and all("solmix" not in c for c in list(MT.CONTACT.values()) + [MT.LIGHT_CONTACT] + list(MT.SPECIAL.values())),
     str({k: v["solref"] for k, v in MT.CONTACT.items()}))

# 4. the friction cap's b0 against the engine's friction rows
cap = []
for sr in ("0.004 1.5", "0.002 1", "0.003 1.25", "0.001 1.5", "0.003 0.5", "0.02 1", "-5000 -1000", "-15000 -245"):
    _, _, Bf, d = _engine_rows(sr)
    c = d.contact[0]
    srf = np.array(c.solreffriction if c.solreffriction[0] != 0 else c.solref)[None, :]
    b0, _ = stepper.friction_b0(srf, np.array([c.solimp[1]]))
    cap.append((sr, Bf, float(b0[0])))
C.ok("friction cap: step.friction_b0 is the engine's friction-row damping (standard form as written, no refsafe; and direct form)",
     all(abs(e - t) <= 1e-6 * abs(e) for _, e, t in cap), "; ".join(f"{s}: engine {e:.6g} cap {t:.6g}" for s, e, t in cap))

# 5. joint springs
k_nail, I_nail = 18.37, 8.932e-6                          # nail clipper jaw_flex: stored rule spring, measured inertia
w0 = math.sqrt(k_nail / I_nail) * DT
_x = (f'<mujoco><option timestep="{DT}" integrator="discrete" gravity="0 0 0"/><worldbody><body><joint type="hinge" armature="{I_nail}" '
      f'stiffness="{k_nail}" damping="0"/><inertial pos="0 0 0" mass="1e-9" diaginertia="1e-15 1e-15 1e-15"/></body></worldbody></mujoco>')
_m = mujoco.MjModel.from_xml_string(_x)
_d = mujoco.MjData(_m)
_d.qpos[0] = 1e-3
mujoco.mj_step(_m, _d)
_lam2 = (_d.qpos[0] ** 2 + (_d.qvel[0] * math.sqrt(I_nail / k_nail)) ** 2) / 1e-6       # energy ratio after one step from rest at x0
C.ok(f"joint springs: implicit in the discrete step (the nail clipper's spring at omega x dt {w0:.2f}, undamped, loses energy per step)",
     w0 > 1.0 and _lam2 < 1.0, f"energy ratio {_lam2:.4f}, 1 / (1 + k dt^2 / I) = {1 / (1 + k_nail * DT ** 2 / I_nail):.4f}")
C.ok("joint springs: spring_damping writes c - k dt, not below 0",
     MT.spring_damping(0.05, 10.0, DT) == float(f"{0.05 - 10.0 * DT:.4g}") and MT.spring_damping(1e-4, k_nail, DT) == 0.0)
jd = MT.joint_dynamics("lever_spring", "hinge", I_nail, rng=(0.0, 1.4037))
C.ok("joint springs: joint_dynamics' spring roles get the armature floor alone (lever_spring over 1.4 deg on the clipper jaw)",
     "stiffness" in jd and jd["armature"] == float(f"{max(0.0, MT.I_MIN['hinge'] - I_nail):.4g}"), str(jd))

_measure = MT.measure_asset
MT.measure_asset = lambda asset: {"j": dict(I=I_nail, G=0.0, load=0.0, type="hinge")}


class _A:                                                   # a stand-in asset for tuned_joint (measure_asset is replaced above)
    dir = "/nonexistent"
    meta = dict(bodies={})


try:
    # role generic (no band): the armature rule alone; fit_band (tests/unit/physics/test_roles.py) would also move a banded spring
    for label, j in (("stored rule values", dict(name="j", type="hinge", role="generic", auto=True, damping=0.02689, frictionloss=0.01,
                                                  armature=0.0, stiffness=k_nail, springref=0.0, range=[0.0, 1.4037])),
                     ("authored values", dict(name="j", type="hinge", role="generic", damping=0.02689, frictionloss=0.01, stiffness=k_nail,
                                              range=[0.0, 1.4037]))):
        t = MT.tuned_joint(_A(), j)
        C.ok(f"joint springs: tuned_joint gives a spring from {label} the armature rule alone; stiffness, damping (asked, before"
             " spring_damping) and friction stay as written",
             t["armature"] == MT.armature_rule("hinge", I_nail, "generic") and t["stiffness"] == k_nail and t["damping"] == 0.02689
             and t["frictionloss"] == 0.01, str(t))
    t = MT.tuned_joint(_A(), dict(name="j", type="hinge", role="cabinet_door", damping=0.3, frictionloss=0.12, range=[0, 90]))
    C.ok("roles: an authored joint whose values are inside its role's band keeps them; no spring",
         t["damping"] == 0.3 and t["frictionloss"] == 0.12 and "stiffness" not in t, str(t))
finally:
    MT.measure_asset = _measure

# 6. constants
from roboaide.robots import hands

C.ok("pads: hands.PAD_SOLREF is materials.PAD_SOLREF (= SPECIAL['pad'] solref, 10 ms)",
     hands.PAD_SOLREF is MT.PAD_SOLREF and MT.SPECIAL["pad"]["solref"] == "0.010 1.5")
C.ok("floor / wall friction come from the material table",
     MT.FLOOR_FRICTION == MT.friction_str(MT.FLOOR) and MT.WALL_FRICTION == MT.friction_str(MT.WALL) and MT.FLOOR_FRICTION.startswith("0.35 "),
     f"{MT.FLOOR_FRICTION} / {MT.WALL_FRICTION}")
C.ok("roles: no alias table (every joint names a role of ROLES)", not hasattr(MT, "ROLE_ALIASES"))
C.ok("limits: limit_class gives its class, limit_solref / limit_solimp written on the joint win, no class gives the default",
     MT.limit_attr(dict(limit_class="limit_thread")) == (MT.constraint_solref(), "0.99 0.9999 0.0001 0.5 2")
     and MT.limit_attr(dict(limit_class="limit_thread", limit_solref="0.004 1.5")) == ("0.004 1.5", "0.99 0.9999 0.0001 0.5 2")
     and MT.limit_attr({}) == (MT.LIMIT_SOLREF, MT.LIMIT_SOLIMP_LIGHT))
C.ok("limits: the dead LIMIT_SOLIMP (0.95 0.99) is gone", not hasattr(MT, "LIMIT_SOLIMP"))
C.ok("contact_attr writes solref and solimp together (and priority where the class has one)",
     MT.contact_attr("tissue") == ' solref="0.004 1.0" solimp="0.99 0.999 0.001 0.5 2"'
     and MT.contact_attr("spring_surface").endswith(' priority="1"'), MT.contact_attr("tissue"))
C.done()

"""The contact and joint class tables of roboaide/physics/materials.py against the engine (MuJoCo 4.0.1), no room build:

1. refsafe as measured: the time constant the engine uses (from efc_KBIP: B = 2 / (d_max x time constant)) is materials.refsafe_tc:
   as written while time constant x damping ratio >= timestep, otherwise timestep / damping ratio (at the 2 ms step: 0.002 1 and
   0.003 1.25 as written, 0.001 1.5 -> 1.33 ms, 0.003 0.5 -> 4 ms), within 0.05 % (the engine caps K at 1 / (d_max x timestep)^2
   and B at about 2 x ratio / (d_max x timestep); 0.002 1 sits on that boundary). Refsafe touches the normal row only.
2. Mixing: materials.mixed() gives the contact solref / solimp the engine reports for every pair of contact classes (four material
   classes, the light contact, the special classes), and agrees with selfcollide.mix.
3. The mix matrix: no pair of standard-form classes mixes below 2 x timestep, and every mixed time constant x damping ratio is at
   least one timestep (so refsafe leaves it as written). The rollator seat's measured contact_solref "0.002 1" stays outside the
   table (seat_stiff is its proposed class).
4. The step's friction cap: step.friction_b0 equals the damping B of the engine's friction rows, standard and direct form: the
   written time constant, no refsafe on friction rows.
5. Joint springs: spring_armature brings omega x dt to SPRING_OMEGA_DT; joint_dynamics' spring roles satisfy it (the nail clipper's
   spring was at 2.87); tuned_joint applies it to authored and stored springs; a stable spring is left alone.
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
    xml = (f'<mujoco><option timestep="{DT}" integrator="discrete" cone="elliptic" impratio="30"/><worldbody>'
           f'<geom name="p" type="plane" size="1 1 .1"{a}/>'
           f'<body pos="0 0 0.049"><freejoint/><geom name="b" type="box" size=".05 .05 .05"{b}/></body></worldbody></mujoco>')
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    return m, d


def _engine_rows(solref, solimp=IMP):
    """(normal-row K, B, first friction-row B, data) of a contact whose box side carries solref (plane solmix 0, box solmix 1000)."""
    m, d = _pair_model(f' solref="0.004 1.5" solimp="{IMP}" solmix="0"', f' solref="{solref}" solimp="{solimp}" solmix="1000"')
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
    return f' solref="{c["solref"]}" solimp="{c["solimp"]}" solmix="{c["solmix"]:g}" priority="{c.get("priority", 0)}"'


def _sc(c):
    return dict(priority=int(c.get("priority", 0)), condim=3, friction=(1.0, 0.005, 0.0001, 0.0001, 0.0001), solmix=float(c["solmix"]),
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
    if sr[0] < 2 * DT - 1e-12 or sr[0] * sr[1] < DT - 1e-12:
        low.append(f"{a}/{b} {sr[0] * 1e3:.2f} ms x {sr[1]:.2f}")
C.ok("mix matrix: no standard-form class pair mixes below 2 x timestep, and refsafe never rewrites one", not low, "; ".join(low))
hard_rubber, pad_hard = MT.mixed("hard", "rubber")[0][0], MT.mixed("pad", "hard")[0][0]
C.ok("mix matrix: the measured anchors (hard-rubber 7 ms, pad-hard 8.5 ms, the priority-1 spring surface keeps its 5 ms)",
     abs(hard_rubber - 0.007) < 1e-9 and abs(pad_hard - 0.0085) < 1e-9 and abs(MT.mixed("spring_surface", "cushion")[0][0] - 0.005) < 1e-12,
     f"hard-rubber {hard_rubber * 1e3:.2f} ms, pad-hard {pad_hard * 1e3:.2f} ms")
C.ok("classes: the hard class is the world default contact (model.PHYSICS) and the chosen class values are unchanged",
     MT.CONTACT["hard"]["solref"] == world.PHYSICS["solref"] and MT.CONTACT["hard"]["solimp"] == world.PHYSICS["solimp"]
     and [(MT.CONTACT[k]["solref"], MT.CONTACT[k]["solmix"]) for k in ("hard", "rubber", "soft", "cushion")]
     == [("0.004 1.5", 1), ("0.008 1.5", 3), ("0.01 1.5", 5), ("0.02 1.5", 10)],
     str({k: (v["solref"], v["solmix"]) for k, v in MT.CONTACT.items()}))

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
arm = MT.spring_armature(k_nail, I_nail, DT)
w = math.sqrt(k_nail / (I_nail + arm)) * DT
C.ok(f"spring guard: spring_armature brings the nail clipper's spring from omega x dt {w0:.2f} to <= 1",
     w <= MT.SPRING_OMEGA_DT + 1e-9 and w > 0.99 and w0 > 2.8, f"armature {arm:.4g} kg m2, omega x dt {w:.4f}")
C.ok("spring guard: a stable spring is left alone (brake shoe k 25000 on 0.15 kg, a 1 kg slide with k 100)",
     MT.spring_armature(25000, 0.15, DT) == 0.0 and MT.spring_armature(100, 1.0, DT) == 0.0)
jd = MT.joint_dynamics("lever_spring", "hinge", I_nail, rng=(0.0, 1.4037))
C.ok("spring guard: joint_dynamics' spring roles stay at omega x dt <= 1 (lever_spring over 1.4 deg on the clipper jaw)",
     "stiffness" not in jd or math.sqrt(jd["stiffness"] / (I_nail + jd["armature"])) * DT <= MT.SPRING_OMEGA_DT * 1.0005, str(jd))

_measure = MT.measure_asset
MT.measure_asset = lambda asset: {"j": dict(I=I_nail, G=0.0, load=0.0, type="hinge")}


class _A:                                                   # a stand-in asset for tuned_joint (measure_asset is replaced above)
    dir = "/nonexistent"
    meta = dict(bodies={})


try:
    for label, j in (("stored rule values", dict(name="j", type="hinge", role="lever_spring", auto=True, damping=0.02689, frictionloss=0.01,
                                                  armature=0.0, stiffness=k_nail, springref=0.0, range=[0.0, 1.4037])),
                     ("authored values", dict(name="j", type="hinge", role="spring", damping=0.02689, frictionloss=0.01, stiffness=k_nail,
                                              range=[0.0, 1.4037]))):
        t = MT.tuned_joint(_A(), j)
        C.ok(f"spring guard: tuned_joint raises the armature of a spring from {label}; stiffness, damping and friction stay as written",
             math.sqrt(t["stiffness"] / (I_nail + t["armature"])) * DT <= 1.0005 and t["stiffness"] == k_nail and t["damping"] == 0.02689
             and t["frictionloss"] == 0.01, str(t))
    t = MT.tuned_joint(_A(), dict(name="j", type="hinge", role="hinge", damping=0.3, frictionloss=0.12, range=[0, 90]))
    C.ok("roles: an authored joint under an alias label keeps its values; no spring, no guard",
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
C.ok("roles: every alias names a role of ROLES", all(v in MT.ROLES for v in MT.ROLE_ALIASES.values()) and not set(MT.ROLE_ALIASES) & set(MT.ROLES))
C.ok("limits: limit_class gives its class, limit_solref / limit_solimp written on the joint win, no class gives the default",
     MT.limit_attr(dict(limit_class="limit_thread")) == ("0.004 1", "0.99 0.9999 0.0001 0.5 2")
     and MT.limit_attr(dict(limit_class="limit_thread", limit_solref="0.004 1.5")) == ("0.004 1.5", "0.99 0.9999 0.0001 0.5 2")
     and MT.limit_attr({}) == (MT.LIMIT_SOLREF, MT.LIMIT_SOLIMP_LIGHT))
C.ok("limits: the dead LIMIT_SOLIMP (0.95 0.99) is gone", not hasattr(MT, "LIMIT_SOLIMP"))
C.ok("contact_attr writes solref, solimp and solmix together (and priority where the class has one)",
     MT.contact_attr("seat_stiff") == ' solref="0.004 1.0" solimp="0.99 0.999 0.001 0.5 2" solmix="1"'
     and MT.contact_attr("spring_surface").endswith(' priority="1"'), MT.contact_attr("seat_stiff"))
C.done()

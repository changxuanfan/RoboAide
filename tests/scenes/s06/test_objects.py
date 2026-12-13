"""S06 published objects, single-object physics: each free object stands on a floor for 10 s (moves <= 5 mm and
<= 20 deg), is dropped from 0.3 m (no blow-up: speeds stay finite, it comes to rest within 3 s (REST_S per object), no contact deeper than 3 mm), and its
compiled mass matches the design mass in its description. Wall-hung pieces are checked fixed (no motion, no deep contact).
Masses and principal inertias are reported (S06_TEST_REPORT=<json>)."""
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
from roboaide.physics.asset import Asset
from roboaide.physics.step import step_capped
from tests.unit.behaviors.rig import Check, build

C = Check("S06 published objects: rest, drop, mass")
FREE = dict(bottle_warmer=0.562, board_book_duck=None, board_book_elephant=None, board_book_stars=None,
            board_book_bear=None, thermo_hygrometer=0.06, felt_fox=0.012, felt_sheep=0.012, felt_whale=0.010, felt_bird=0.008,
            felt_bear=0.014, crib=32.57)
FIXED = ["art_print_fox", "art_print_hare", "art_print_seeds", "night_light_moon", "monitor_camera", "book_ledge"]
REPORT = {}
# Seconds after the drop by which the object must be at rest (default 3). felt_sheep rocks on its round underside until 3.0-4.0 s
# under MuJoCo 4.1 (0.03 m/s, 0.6 rad/s at 3.0 s; at rest from 4.0 s); 4.0.1 stopped it before 3 s.
REST_S = dict(felt_sheep=4.0)


def scene(name, z, fixed=False):
    a = Asset(name)
    lo, hi = a.bounds
    frag = a.body_xml(pos=(-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, z - lo[2]), fixed=fixed, prefix="o")
    m, d = build(frag, asset=a.asset_xml, contact=a.contact_xml(), angle="degree")
    return m, d


def roots(m):
    return [b for b in range(1, m.nbody) if m.body_parentid[b] == 0]


def deepest(m, d):
    return max([-d.contact[i].dist for i in range(d.ncon)] + [0.0])


def run(m, d, secs):
    """Step; return (max linear speed m/s, max spin rad/s) of the free root over the run."""
    vmax = wmax = 0.0
    for _ in range(int(secs / m.opt.timestep)):
        step_capped(m, d)
        if m.nv >= 6 and m.jnt_type[0] == 0:
            vmax = max(vmax, float(np.linalg.norm(d.qvel[0:3])))
            wmax = max(wmax, float(np.linalg.norm(d.qvel[3:6])))
    return vmax, wmax


for name, mass in FREE.items():
    mass = mass if mass else sum(b["mass"] for b in Asset(name).meta["bodies"].values())      # design mass from the description
    m, d = scene(name, 0.0005)
    r = roots(m)[0]
    total = float(sum(m.body_mass[b] for b in range(1, m.nbody)))
    I = m.body_inertia[r].tolist()
    run(m, d, 2.0)                       # settle from the bounding-box placement first (settle, then measure)
    p0, q0 = d.xpos[r].copy(), d.xquat[r].copy()
    run(m, d, 10.0)
    dp = float(np.linalg.norm(d.xpos[r] - p0)) * 1000
    ang = math.degrees(2 * math.acos(min(1.0, abs(float(np.dot(q0, d.xquat[r]))))))
    deep = deepest(m, d) * 1000
    C.ok(f"{name}: rests 10 s on the floor (<= 5 mm, <= 20 deg, contact <= 3 mm deep)", dp <= 5 and ang <= 20 and deep <= 3,
         f"{dp:.2f} mm, {ang:.2f} deg, {deep:.2f} mm deep")
    m, d = scene(name, 0.30)
    vmax, wmax = run(m, d, REST_S.get(name, 3.0))
    v_end = float(np.linalg.norm(d.qvel[0:3]))
    deep = deepest(m, d) * 1000
    C.ok(f"{name}: dropped from 0.3 m, no blow-up (linear < 10 m/s, spin < 100 rad/s), at rest after {REST_S.get(name, 3.0):g} s (< 2 cm/s), contact <= 3 mm deep",
         vmax < 10 and wmax < 100 and v_end < 0.02 and deep <= 3, f"max {vmax:.2f} m/s, spin {wmax:.1f} rad/s, end {v_end:.4f} m/s, {deep:.2f} mm deep")
    C.ok(f"{name}: compiled mass {total:.3f} kg matches the design mass {mass} kg (within 2 %)", abs(total - mass) <= 0.02 * mass + 1e-4)
    REPORT[name] = dict(mass_kg=round(total, 4), root_inertia=[float(f"{x:.4g}") for x in I], rest_mm=round(dp, 2), rest_deg=round(ang, 2),
                        drop_vmax=round(vmax, 3), drop_spin=round(wmax, 1))

for name in FIXED:
    m, d = scene(name, 0.5, fixed=True)
    run(m, d, 2.0)
    deep = deepest(m, d) * 1000
    total = float(sum(m.body_mass[b] for b in range(1, m.nbody)))
    C.ok(f"{name}: fixed piece compiles, no self-contact deeper than 1 mm", deep <= 1.0, f"{deep:.2f} mm, mass {total:.3f} kg")
    REPORT[name] = dict(mass_kg=round(total, 4), fixed=True)

if "--report" in sys.argv:                     # --report FILE: the measured values as JSON
    json.dump(REPORT, open(sys.argv[sys.argv.index("--report") + 1], "w"), indent=1)
print(f"{'ok' if C.fail == 0 else 'FAILED'}: {C.fail} failed")
sys.exit(1 if C.fail else 0)

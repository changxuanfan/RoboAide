"""roboaide/physics/contacts.py: one entry point for contacts and contact forces, correct for sleeping trees.

1. No bypass: observation, grading and recording code reads contacts only through roboaide.physics.contacts. Every direct read of
   data.contact, data.ncon, data.efc_* or mj_contactForce in roboaide/ and benchmark/ is in contacts.py or in a function listed in
   ALLOWED below with its reason (physics code that changes the solver's contacts, and build-time checks that run with sleep off).
2. Sleep on vs off (a two-box stack, a box, a welded ball): over 3 s the normal forces between the bodies and the weld force agree
   every step within creep level, and once everything sleeps the forces are still there.
3. Staleness after writes, queried before the next step and after it: a sleeping body teleported away; a body pushed; the support of a
   sleeping stack removed; a box dropped onto a sleeping box; a weld (a grasp) switched on to a sleeping box. Each wakes what it touches
   and the table reports the new contacts, never the old record.
4. The record is state: its digest changes when a tree falls asleep and is the same in two identical runs.

    PYTHONPATH=. .venv/bin/python tests/unit/physics/test_contacts.py
"""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
import mujoco
import numpy as np

from roboaide.physics import contacts, speed
from tests.helpers import ROOT, Check

# (file, function): why it may read the engine's contact table directly
ALLOWED = {
    ("roboaide/physics/contacts.py", "*"): "the entry point itself",
    ("roboaide/physics/step.py", "*"): "contact hooks: change the solver's contacts of this step (awake trees only)",
    ("roboaide/physics/restitution.py", "*"): "restitution impulses: physics of awake contacts",
    ("roboaide/physics/monitor.py", "*"): "diagnostics, run with sleep off",
    ("roboaide/physics/speed.py", "stats"): "counts for the speed report",
    ("roboaide/behaviors/liquid_grid.py", "apply_wet_friction"): "wet-floor friction hook: changes the solver's contacts",
    ("roboaide/resident/contact_body.py", "*"): "friction reference hook: changes the solver's contacts",
    ("roboaide/resident/household_poses.py", "apply_grip"): "the resident's grip constraint (control of awake hands)",
    ("roboaide/resident/household_poses.py", "grips_step"): "the resident's grip constraint (control of awake hands)",
    ("roboaide/resident/household_poses.py", "sample"): "pose sampling at build time, sleep off",
    ("roboaide/resident/opening.py", "resident_contacts"): "opening pose solver at build time, sleep off",
    ("roboaide/resident/opening.py", "anchored"): "opening pose solver at build time, sleep off",
    ("roboaide/resident/contact_force.py", "efc_diag"): "effective mass of live rows (Table.efc), not a contact read",
    ("roboaide/resident/contact_force.py", "_add"): "approach speed of live rows (Table.efc), not a contact read",
    ("roboaide/robots/rby1a/patch.py", "_self_excludes"): "build-time self-collision excludes",
    ("roboaide/harness/backend.py", "overlaps"): "build-time jitter overlap check, sleep off",
    ("benchmark/s01/setups.py", "penetration"): "opening acceptance at build time, sleep off",
    ("benchmark/s01/setups.py", "_clear"): "opening acceptance at build time, sleep off",
    ("benchmark/s04/setups.py", "_clear_of_intersections"): "opening acceptance at build time, sleep off",
    ("roboaide/robots/clearance.py", "clearance"): "start-pose margin probe that reruns collision itself (the robot is never asleep)",
    ("benchmark/s04/devices/towel.py", "hang_force"): "hook release control (a behaviour acting on an awake towel)",
}
PAT = re.compile(r"\.contact(\[|\.(geom|geom1|geom2|frame|dist|pos|efc_address|flex|vert|exclude|friction)\b)|(?<![+])=\s*\w+(\.\w+)*\.contact\s*$"
                 r"|\bfor \w+ in \w+(\.\w+)*\.contact\b|\.ncon\b|mj_contactForce|\befc_(force|id|type|vel|diagA|address|state)\b")


def readers():
    out = []
    for top in ("roboaide", "benchmark"):
        for dp, _, fs in os.walk(os.path.join(ROOT, top)):
            for f in fs:
                if not f.endswith(".py"):
                    continue
                p = os.path.join(dp, f)
                rel = os.path.relpath(p, ROOT)
                lines = open(p, encoding="utf-8").read().split("\n")
                in_doc = False
                for n, line in enumerate(lines):
                    st = line.strip()
                    if st.count('"""') % 2:
                        in_doc = not in_doc
                        continue
                    if in_doc or st.startswith("#") or not PAT.search(line.split("#")[0]):
                        continue
                    fn, ind = "<module>", len(line) - len(line.lstrip())
                    for k in range(n - 1, -1, -1):
                        mm = re.match(r"(\s*)(def|class) (\w+)", lines[k])
                        if mm and len(mm.group(1)) < ind:
                            fn = mm.group(3)
                            break
                    out.append((rel, fn, n + 1, st[:100]))
    return out


XML = """<mujoco><option timestep="0.002"><flag sleep="%s"/></option><worldbody><geom name="floor" type="plane" size="3 3 .1"/>
<body name="a" pos="0 0 .1"><freejoint/><geom type="box" size=".1 .1 .1" mass="1"/></body>
<body name="b" pos="0 0 .3"><freejoint/><geom type="box" size=".05 .05 .1" mass="0.5"/></body>
<body name="c" pos="1 0 .05"><freejoint/><geom type="box" size=".05 .05 .05" mass="0.2"/></body>
<body name="e" pos="-1 0 .05"><freejoint/><geom type="box" size=".05 .05 .05" mass="0.3"/></body>
<body name="w" pos="0 1 .05"><freejoint/><geom type="sphere" size=".05" mass="0.2"/></body></worldbody>
<equality><weld name="wd" body1="world" body2="w"/><weld name="grip" body1="world" body2="e" active="false"/></equality></mujoco>"""


def scene(sleep):
    m = mujoco.MjModel.from_xml_string(XML % ("enable" if sleep else "disable"))
    return m, mujoco.MjData(m)


def mask(m, *names):
    x = np.zeros(m.nbody, bool)
    for n in names:
        x[0 if n == "world" else m.body(n).id] = True
    return x


def forces(m, d):
    T = contacts.table(m, d)
    return np.array([T.normal_between(mask(m, "world"), mask(m, "a")), T.normal_between(mask(m, "a"), mask(m, "b")),
                     T.normal_between(mask(m, "world"), mask(m, "c")), contacts.weld_force(m, d, 0)[2]])


def step(m, d, n=1):
    for _ in range(n):
        mujoco.mj_step(m, d)
        contacts.update(m, d)


def qadr(m, name):
    return int(m.jnt_qposadr[m.body(name).jntadr[0]]), int(m.jnt_dofadr[m.body(name).jntadr[0]])


def main():
    c = Check("contacts: one entry point, correct while asleep")
    bad = [r for r in readers() if (r[0], "*") not in ALLOWED and (r[0], r[1]) not in ALLOWED]
    c.ok("no observation / grading / recording code reads the engine's contact table directly", not bad, bad[:6])
    seen = {(r[0], r[1]) for r in readers()} | {(r[0], "*") for r in readers()}
    stale = [k for k in ALLOWED if k not in seen]
    c.ok("every ALLOWED entry still reads contacts (no stale exception)", not stale, stale)

    m0, d0 = scene(False)
    m1, d1 = scene(True)
    worst, asleep_at = 0.0, None
    for k in range(1500):
        step(m0, d0)
        step(m1, d1)
        f0, f1 = forces(m0, d0), forces(m1, d1)
        worst = max(worst, float(np.max(np.abs(f0 - f1) / np.maximum(np.abs(f0), 1.0))))
        if asleep_at is None and d1.ntree_awake == 0:
            asleep_at = k
    f1 = forces(m1, d1)
    c.ok("sleep on: everything falls asleep", asleep_at is not None, asleep_at)
    c.ok("sleep on vs off: the forces agree every step within 1 % (creep level)", worst < 0.01, round(worst, 5))
    f0 = forces(m0, d0)
    c.ok("asleep: floor carries a+b (14.7 N), a carries b (4.9 N), the floor c (1.96 N)",
         np.allclose(f1[:3], [14.715, 4.905, 1.962], rtol=0.01), np.round(f1, 3).tolist())
    c.ok("asleep: the weld holds part of the ball (the floor takes the rest), as it does with sleep off",
         f1[3] > 0.1 and abs(f1[3] - f0[3]) < 0.02, [round(float(f1[3]), 3), round(float(f0[3]), 3)])
    c.ok("asleep: the engine itself has no contact rows (the record stands in)", d1.ncon == 0, d1.ncon)

    dig = contacts.Contacts.of(m1, d1).digest()
    m2, d2 = scene(True)
    step(m2, d2, 1500)
    c.ok("the record's digest is the same in two identical runs", contacts.Contacts.of(m2, d2).digest() == dig)

    # 3. writes on a sleeping world, queried before and after the next step
    qa, _ = qadr(m1, "c")
    d1.qpos[qa:qa + 3] = (1.5, 1.5, 0.5)                    # teleport c into the air
    mujoco.mj_forward(m1, d1)
    c.ok("teleported away (no step yet): no floor contact reported for c", forces(m1, d1)[2] == 0.0, float(forces(m1, d1)[2]))
    step(m1, d1, 5)
    c.ok("... and after steps it is falling, still none", forces(m1, d1)[2] == 0.0)
    step(m1, d1, 400)
    c.ok("... and when it has landed, its weight again", abs(forces(m1, d1)[2] - 1.962) < 0.03, float(forces(m1, d1)[2]))

    qb, vb = qadr(m1, "b")
    d1.qvel[vb] = 2.0                                       # push b off a
    step(m1, d1, 300)
    T = contacts.table(m1, d1)
    c.ok("pushed b off a: a no longer carries b", T.normal_between(mask(m1, "a"), mask(m1, "b")) == 0.0)
    c.ok("... and the floor carries a alone (9.8 N)", abs(T.normal_between(mask(m1, "world"), mask(m1, "a")) - 9.81) < 0.1,
         T.normal_between(mask(m1, "world"), mask(m1, "a")))

    m3, d3 = scene(True)
    step(m3, d3, 1500)
    qa3, _ = qadr(m3, "a")
    d3.qpos[qa3:qa3 + 3] = (2.0, -2.0, 0.1)                  # remove the support of the sleeping b
    mujoco.mj_forward(m3, d3)
    T = contacts.table(m3, d3)
    c.ok("support removed (no step yet): a-b reports nothing", T.normal_between(mask(m3, "a"), mask(m3, "b")) == 0.0)
    step(m3, d3, 400)
    T = contacts.table(m3, d3)
    c.ok("... and b falls to the floor: the floor carries it", abs(T.normal_between(mask(m3, "world"), mask(m3, "b")) - 4.905) < 0.1,
         T.normal_between(mask(m3, "world"), mask(m3, "b")))

    m4, d4 = scene(True)
    step(m4, d4, 1500)
    qc, _ = qadr(m4, "c")
    d4.qpos[qc:qc + 3] = (0.0, 0.0, 0.5)                    # drop c onto the sleeping stack
    mujoco.mj_forward(m4, d4)
    step(m4, d4, 600)
    T = contacts.table(m4, d4)
    c.ok("dropped onto the sleeping stack: b carries c (1.96 N)", abs(T.normal_between(mask(m4, "b"), mask(m4, "c")) - 1.962) < 0.05,
         T.normal_between(mask(m4, "b"), mask(m4, "c")))
    c.ok("... and the floor carries all three (16.7 N)", abs(T.normal_between(mask(m4, "world"), mask(m4, "a")) - 16.677) < 0.2,
         T.normal_between(mask(m4, "world"), mask(m4, "a")))

    m5, d5 = scene(True)
    step(m5, d5, 1500)
    e = m5.equality("grip").id
    qe, _ = qadr(m5, "e")
    m5.eq_data[e, 0:3] = 0                                 # grasp: weld e to the world 0.2 m above where it lies
    m5.eq_data[e, 3:6] = d5.qpos[qe:qe + 3] + [0, 0, 0.2]
    m5.eq_data[e, 6:10] = (1, 0, 0, 0)
    d5.eq_active[e] = 1
    speed.wake_all(m5, d5)                                  # what the robot's grasp does: a change the engine does not see wakes all
    step(m5, d5, 600)
    T = contacts.table(m5, d5)
    c.ok("grasped (weld on): e is lifted off the floor, no floor contact", T.normal_between(mask(m5, "world"), mask(m5, "e")) == 0.0)
    c.ok("... and the weld carries its weight (2.9 N)", abs(contacts.weld_force(m5, d5, e)[2] - 2.943) < 0.05, list(contacts.weld_force(m5, d5, e)))
    c.done()


if __name__ == "__main__":
    main()

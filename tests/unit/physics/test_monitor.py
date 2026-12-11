"""Regression of the room monitor itself (Monitor in roboaide/physics/monitor.py): real tunnelling must be reported, three kinds
of false alarm must not.
    .venv/bin/python tests/unit/physics/test_monitor.py
"""
import sys

import mujoco

sys.path.insert(0, ".")
from roboaide.physics.monitor import Monitor

FAIL = 0


def check(name, ok, detail=""):
    global FAIL
    FAIL += 0 if ok else 1
    print(f"{'PASS' if ok else 'FAIL'}  {name}  [{detail}]")


def run(xml, velocities, steps=40):
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    for body, v in velocities.items():
        adr = m.jnt_dofadr[m.body(body).jntadr[0]]
        d.qvel[adr:adr + 3] = v
    monitor = Monitor(m, d, lambda b: m.body(b).name)
    for _ in range(steps):
        mujoco.mj_step(m, d)
        monitor.step()
    return monitor.report()


THIN = '''<mujoco><option timestep="0.002"/><worldbody><geom name="floor" type="plane" size="5 5 .1"/>
<body name="plate" pos="0 0 0.5"><geom type="box" size="0.3 0.3 0.0005"/></body>
<body name="ball" pos="0 0 1.0"><freejoint/><geom type="sphere" size="0.004" mass="0.01"/></body></worldbody></mujoco>'''
CABINET = '''<mujoco><option timestep="0.002" gravity="0 0 0"/><worldbody>
<body name="cabinet" pos="0 0 0.5"><freejoint/><geom type="box" size="0.3 0.01 0.3" pos="0 0.3 0"/><geom type="box" size="0.3 0.01 0.3" pos="0 -0.3 0"/>
<geom type="box" size="0.01 0.3 0.3" pos="0.3 0 0"/><geom type="box" size="0.01 0.3 0.3" pos="-0.3 0 0"/></body>
<body name="item" pos="0.1 0 0.5"><freejoint/><geom type="box" size="0.03 0.03 0.03" mass="0.05"/></body></worldbody></mujoco>'''
TRAY = '''<mujoco><option timestep="0.002" gravity="0 0 0"/><worldbody>
<body name="tray" pos="0 0 0.5"><freejoint/><geom type="box" size="0.1 0.1 0.005"/></body>
<body name="pill" pos="0 0 0.52"><freejoint/><geom type="sphere" size="0.004" mass="0.001"/></body></worldbody></mujoco>'''
SLAB = '''<mujoco><option timestep="0.002"><flag speculative="enable"/></option><worldbody><geom name="floor" type="plane" size="5 5 .1" solref="0.005 1.5"/>
<body name="slab" pos="0 0 0.3"><freejoint/><geom type="box" size="0.1 0.1 0.01" mass="1" solref="0.005 1.5"/></body></worldbody></mujoco>'''

r = run(THIN, dict(ball=[0, 0, -60]))
check("small ball through a 1 mm plate at 60 m/s: tunnelling reported", r["tunnels"] == 1, f"{r['tunnels']} pairs")
r = run(CABINET, dict(cabinet=[3, 0, 0]), steps=60)
check("hollow cabinet moving, its centre of mass sweeping an item inside: no tunnelling reported", r["tunnels"] == 0, f"{r['tunnels']} pairs")
r = run(TRAY, dict(tray=[2, 0, 0], pill=[2, 0, 0]))
check("pill moving together with its tray: no tunnelling reported", r["tunnels"] == 0, f"{r['tunnels']} pairs")
r = run(SLAB, dict(slab=[0, 0, -6]), steps=200)
worst = min([v for _, _, v in r["worst"]] or [0.0])
check("slab landing at 6 m/s (predicted contacts on): the reported penetration is the true depth, not the equivalent distance", worst > -15.0,
      f"deepest {worst} mm, contacts with only an equivalent distance {r['speculative_only']} times")
check("slab lying flat after landing: no held penetration over 1 mm", r["held_pairs"][">1mm"] == 0, str(r["held_pairs"]))
sys.exit(1 if FAIL else 0)

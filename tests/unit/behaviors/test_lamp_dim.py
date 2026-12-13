"""Lamp `dim` input: a dimmer knob read by DetentIndex.angle_deg scales the brightness; an unbound Lamp is unchanged.
Run: MUJOCO_GL=egl .venv/bin/python tests/unit/behaviors/test_lamp_dim.py"""
import math
import os
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
from roboaide.behaviors import World
from tests.helpers import steps
from tests.unit.behaviors.rig import Check, build, push

C = Check("lamp dim input")
XML = """
<body name="wall" pos="0 0 1"><geom class="nc" type="box" size=".05 .5 .5" mass="1"/>
  <body name="rocker" pos=".06 0 0"><joint name="rocker" type="hinge" axis="0 1 0" range="-0.105 0.105" damping="0.05" frictionloss="0.02"/><geom class="nc" type="box" size=".003 .01 .015" mass="0.01"/></body>
  <body name="knob" pos=".06 .1 0"><joint name="knob" type="hinge" axis="1 0 0" range="0 4.712" damping="0.02" frictionloss="0.01"/><geom class="nc" type="cylinder" size=".018 .007" mass="0.012"/></body>
</body>
"""
R = lambda n: dict(name=n, type="BistableRocker", bind=dict(joint=n, spring=n, damping=n, frictionloss=n))
BIND = [R("rocker"),
        dict(name="knob_level", type="DetentIndex", bind=dict(joint="knob"), params=dict(count=12)),
        dict(name="dimmed", type="Lamp", bind=dict(switch=["rocker.on"], dim="knob_level.angle_deg", light="dimmed_bulb"),
             params=dict(zones={"room": 100.0}, dim_max=270.0, dim_min=0.1)),
        dict(name="plain", type="Lamp", bind=dict(switch=["rocker.on"], light="plain_bulb"), params=dict(zones={"room": 50.0}))]

m, d = build(XML)
w = World(m, d, BIND)
O = w.observables
w.advance(steps(0.2, w.dt))
push(w, "rocker", 0.09, 0.15)
w.advance(steps(0.2, w.dt))
C.ok("switched on: the knob at 0 deg gives the dimmer minimum (0.1); the unbound lamp is at full brightness",
     O()["dimmed.lit"] and abs(O()["dimmed.brightness"] - 0.1) < 0.01 and abs(O()["plain.brightness"] - 1.0) < 1e-12,
     f"dimmed {O()['dimmed.brightness']:.3f}, plain {O()['plain.brightness']}")
for target in (135.0, 270.0):
    d.qpos[m.joint("knob").qposadr[0]] = math.radians(target)
    w.advance(steps(0.12, w.dt))
    want = 0.1 + 0.9 * min(target, 270.0) / 270.0
    C.ok(f"knob at {target:.0f} deg: brightness {want:.2f}, power and light follow", abs(O()["dimmed.brightness"] - want) < 0.02
         and abs(w.visual_state["emission:dimmed_bulb"][0] - O()["dimmed.brightness"]) < 1e-9,
         f"{O()['knob_level.angle_deg']:.1f} deg -> {O()['dimmed.brightness']:.3f}")
push(w, "rocker", -0.09, 0.15)
w.advance(steps(0.2, w.dt))
C.ok("switched off: both lamps out whatever the knob says", not O()["dimmed.lit"] and O()["dimmed.brightness"] == 0.0 and not O()["plain.lit"])
C.done()

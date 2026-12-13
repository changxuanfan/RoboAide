"""Tests of mechanical behaviours: one standalone small model per type, forces applied like a gripper.
Run: MUJOCO_GL=egl .venv/bin/python tests/unit/behaviors/test_mechanisms.py"""
import os
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
from roboaide.behaviors import BindingError, World
from tests.helpers import steps
from tests.unit.behaviors.rig import Check, build, dof, place, push, push_body, q, roundtrip

C = Check("mechanical behaviours")

# ---------------- all fixtures in one model, kept apart ----------------
XML = """
<body name="panel" pos="0 0 0.5"><geom class="nc" type="box" size=".04 .04 .01" mass="1"/>
  <body name="btn" pos="0 0 .012"><joint name="btn" type="slide" axis="0 0 -1" range="0 0.003" damping="3" frictionloss="0.8"/><geom class="nc" type="box" size=".01 .01 .003" mass="0.01"/></body>
  <body name="rocker" pos=".1 0 .012"><joint name="rocker" type="hinge" axis="0 1 0" range="-0.105 0.105" damping="0.05" frictionloss="0.02"/><geom class="nc" type="box" size=".015 .01 .003" mass="0.01"/></body>
</body>
<body name="door" pos="1 0 1"><joint name="door" type="hinge" axis="0 0 1" range="0 1.6" damping="0.5" frictionloss="0.05"/><geom class="nc" type="box" size=".4 .02 .9" pos=".4 0 0" mass="20"/>
  <body name="handle" pos=".7 .05 0"><joint name="handle" type="hinge" axis="0 1 0" range="0 0.7" stiffness="1.2" damping="0.03"/><geom class="nc" type="box" size=".06 .01 .01" pos="-.06 0 0" mass="0.2"/></body>
  <body name="handle2" pos=".7 -.05 0"><joint name="handle2" type="hinge" axis="0 1 0" range="0 0.7" stiffness="1.2" damping="0.03"/><geom class="nc" type="box" size=".06 .01 .01" pos="-.06 0 0" mass="0.2"/></body>
</body>
<body name="cab" pos="3 0 1"><joint name="cab" type="hinge" axis="0 0 1" range="-1.57 0" damping="0.05" frictionloss="0.02"/><geom class="nc" type="box" size=".2 .01 .3" pos=".2 0 0" mass="2"/></body>
<body name="cdoor" pos="5 0 1"><joint name="cdoor" type="hinge" axis="0 0 1" range="0 1.6" damping="2.0"/><geom class="nc" type="box" size=".4 .02 .9" pos=".4 0 0" mass="20"/></body>
<body name="bin" pos="0 2 0.2"><geom class="nc" type="box" size=".1 .1 .2" mass="2"/>
  <body name="pedal" pos=".12 0 -.18"><joint name="pedal" type="hinge" axis="0 1 0" range="0 0.3" stiffness="1.5" damping="0.02"/><geom class="nc" type="box" size=".03 .03 .005" pos=".03 0 0" mass="0.05"/></body>
  <body name="binlid" pos="-.1 0 .21"><joint name="binlid" type="hinge" axis="0 -1 0" range="0 1.4" damping="0.05" frictionloss="0.02"/><geom class="nc" type="box" size=".1 .1 .005" pos=".1 0 0" mass="0.1"/></body>
</body>
<body name="tbase" pos="2 2 0.3"><geom class="nc" type="box" size=".2 .2 .02" mass="5"/>
  <body name="column" pos="0 0 .3"><joint name="lift" type="slide" axis="0 0 1" range="0 0.3" damping="3" frictionloss="0.8"/><geom class="nc" type="box" size=".3 .2 .01" mass="5"/>
    <body name="lever" pos=".25 0 -.03"><joint name="lever" type="hinge" axis="0 1 0" range="0 0.314" stiffness="0.5" damping="0.05"/><geom class="nc" type="box" size=".04 .01 .005" mass="0.05"/></body>
  </body>
</body>
<body name="bottle" pos="0 4 0.1"><geom type="cylinder" size=".03 .1" mass="0.5"/>
  <body name="cap" pos="0 0 .11"><joint name="cap_rise" type="slide" axis="0 0 1" range="0 0.02" damping="2"/><joint name="cap_turn" type="hinge" axis="0 0 1" damping="0.05"/><geom name="cap" type="cylinder" size=".016 .008" mass="0.005" rgba=".2 .4 .9 1"/></body>
</body>
<body name="capfree" pos="1 4 0.5"><freejoint name="capfree"/><geom name="capfree" type="cylinder" size=".016 .008" mass="0.005" rgba=".2 .4 .9 1"/></body>
<body name="jar" pos="2 4 0.1"><geom type="cylinder" size=".05 .1" mass="1"/></body>
<body name="jarlid" pos="2 4 0.206"><freejoint name="jarlid"/><geom type="cylinder" size=".052 .005" mass="0.05"/></body>
<body name="towel" pos="4 4 1.15"><freejoint name="towel"/><geom type="box" size=".05 .01 .05" mass="0.2"/><site name="towel_loop" pos="0 0 .05"/></body>
<body name="chair" pos="6 0 0.3"><geom class="nc" type="box" size=".2 .2 .02" mass="10"/>
  <body name="wheel" pos="0 .25 0"><joint name="wheel" type="hinge" axis="0 1 0" damping="0.05" frictionloss="0.02"/><geom class="nc" type="cylinder" size=".25 .02" euler="1.5708 0 0" mass="1.5"/></body>
  <body name="brake" pos=".2 .22 .1"><joint name="brake" type="hinge" axis="0 1 0" range="0 0.611" damping="0.1" frictionloss="1.0"/><geom class="nc" type="box" size=".01 .01 .06" pos="0 0 .06" mass="0.1"/></body>
</body>
"""
EQ = ('<weld name="jarlid" body1="jar" body2="jarlid"/><weld name="hang_towel" body1="world" body2="towel"/>')
ACT = '<position name="lift_hold" joint="lift" kp="30000" kv="800"/>'
FRAMES = {"hook_a": {"body": "world", "pos": [4, 4, 1.2]}, "hook_b": {"body": "world", "pos": [4.4, 4, 1.2]}}      # the loop towel_loop is a site in the model, the hooks are in the frames table
BIND = [
    dict(name="btn", type="SpringReturnButton", bind=dict(joint="btn", spring="btn", damping="btn", frictionloss="btn")),
    dict(name="rocker", type="BistableRocker", bind=dict(joint="rocker", spring="rocker", damping="rocker", frictionloss="rocker")),
    dict(name="door", type="Latch", bind=dict(door="door", handles=["handle", "handle2"], door_range="door")),
    dict(name="cab", type="Latch", bind=dict(door="cab", door_spring="cab"), params=dict(magnet_torque=0.5, magnet_range=0.02)),
    dict(name="cdoor", type="Latch", bind=dict(door="cdoor", door_force="cdoor"), params=dict(closer_torque=3.0)),
    dict(name="bin", type="CoupledJoints", bind=dict(leader="pedal", follower="binlid", follower_spring="binlid")),
    dict(name="table", type="CoupledJoints", bind=dict(leader="lever", follower="lift", follower_actuator="lift_hold"), params=dict(mode="release")),
    dict(name="cap", type="ThreadedCap", bind=dict(turn="cap_turn", cap="cap", base="bottle", free="capfree", cap_collide="cap", free_collide="capfree",
                                                   free_qpos="capfree", turn_qpos="cap_turn", rise_spring="cap_rise")),
    dict(name="jarlid", type="DetachableLid", bind=dict(force="jarlid", lid="jarlid", seat="jar", weld="jarlid", capture="jarlid")),
    dict(name="towel", type="Hanging", bind=dict(force="hang_towel", loop="towel_loop", hooks={"a": "hook_a", "b": "hook_b"}, weld="hang_towel", capture="hang_towel")),
    dict(name="brake", type="WheelBrake", bind=dict(lever="brake", wheel="wheel", wheel_damping="wheel", wheel_frictionloss="wheel", lever_spring="brake")),
]


def fresh():
    m, d = build(XML, EQ, ACT)
    return World(m, d, BIND, frames=FRAMES)


w = fresh()
m, d = w.model, w.data
O = w.observables
w.advance(steps(0.5, w.dt))

# ---------------- SpringReturnButton ----------------
push(w, "btn", 1.2, 0.2)
C.ok("button: a light 1.2 N press does not count", not O()["btn.pressed"] and O()["btn.press_count"] == 0, f"travel {O()['btn.travel_frac']:.2f}")
d.qfrc_applied[dof(m, "btn")] = 4.0
w.advance(steps(0.2, w.dt))
C.ok("button: 4 N presses it, counted once", O()["btn.pressed"] and O()["btn.press_count"] == 1, f"travel {O()['btn.travel_frac']:.2f}")
w.advance(steps(0.5, w.dt))
C.ok("button: hold time is measured while pressed", abs(O()["btn.held_s"] - 0.5) < 0.2 and O()["btn.press_count"] == 1, f"{O()['btn.held_s']:.2f} s")
d.qfrc_applied[dof(m, "btn")] = 0
w.advance(steps(0.3, w.dt))
C.ok("button: springs back to rest when released", not O()["btn.pressed"] and O()["btn.travel_frac"] < 0.05, f"travel {O()['btn.travel_frac']:.3f}")
push(w, "btn", 4.0, 0.2); w.advance(steps(0.2, w.dt)); push(w, "btn", 4.0, 0.2); w.advance(steps(0.2, w.dt))
C.ok("button: two more presses make three", O()["btn.press_count"] == 3)

# ---------------- BistableRocker ----------------
C.ok("rocker: rests at one end, state off", abs(q(m, d, "rocker") + 0.105) < 0.01 and not O()["rocker.on"], f"q={q(m, d, 'rocker'):.3f}")
push(w, "rocker", 0.03, 0.3); w.advance(steps(0.4, w.dt))
C.ok("rocker: 0.03 N·m does not pass the middle, returns on release", not O()["rocker.on"] and abs(q(m, d, "rocker") + 0.105) < 0.01, f"q={q(m, d, 'rocker'):.3f}")
push(w, "rocker", 0.09, 0.15); w.advance(steps(0.4, w.dt))
C.ok("rocker: 0.09 N·m past the middle snaps to the other end and stays", O()["rocker.on"] and abs(q(m, d, "rocker") - 0.105) < 0.01 and O()["rocker.toggle_count"] == 1, f"q={q(m, d, 'rocker'):.3f}")
push(w, "rocker", -0.09, 0.15); w.advance(steps(0.4, w.dt))
C.ok("rocker: pushed back the other way, state off", not O()["rocker.on"] and O()["rocker.toggle_count"] == 2)

wi = World(*build(XML, EQ, ACT), [dict(name="r", type="BistableRocker", bind=dict(joint="rocker", spring="rocker", damping="rocker"), params=dict(initial="on"))])
wi.data.qpos[wi.model.jnt_qposadr[wi.model.joint("rocker").id]] = -0.04            # starts tilted to the "off" side
wi.advance(steps(0.3, wi.dt))
C.ok("rocker: with initial state on, the spring pulls it to the on end without counting a toggle", wi.observables()["r.on"] and wi.observables()["r.toggle_count"] == 0 and abs(q(wi.model, wi.data, "rocker") - 0.105) < 0.01)

# ---------------- Latch: bolt ----------------
push(w, "door", 30.0, 0.5)
C.ok("latch: without pressing the handle, 30 N·m cannot push it open", O()["door.latched"] and q(m, d, "door") < 0.02 and not O()["door.open"], f"door angle {q(m, d, 'door'):.4f}")
d.qfrc_applied[dof(m, "handle2")] = 1.5
w.advance(steps(0.3, w.dt))
C.ok("latch: pressing the outer handle releases the bolt", O()["door.handle_down"] and not O()["door.latched"], f"handle {q(m, d, 'handle2'):.2f} rad")
push(w, "door", 6.0, 0.6)
d.qfrc_applied[dof(m, "handle2")] = 0
w.advance(steps(0.2, w.dt))
C.ok("latch: pushing with the handle pressed opens the door", O()["door.open"] and O()["door.open_count"] == 1 and q(m, d, "door") > 0.2, f"door angle {q(m, d, 'door'):.2f}")
C.ok("latch: releasing the handle while the door is open does not lock", not O()["door.latched"] and not O()["door.handle_down"])
push(w, "door", -6.0, 2.5); w.advance(steps(0.2, w.dt))
C.ok("latch: pushed back to closed it latches by itself", O()["door.latched"] and not O()["door.open"], f"door angle {q(m, d, 'door'):.4f}")
push(w, "door", 30.0, 0.5)
C.ok("latch: once latched it cannot be pushed open again", q(m, d, "door") < 0.02)
wl = World(*build(XML, EQ, ACT), [dict(name="key", type="BistableRocker", bind=dict(joint="rocker", spring="rocker", damping="rocker"), params=dict(initial="on")),
                                 dict(name="door", type="Latch", bind=dict(door="door", handles=["handle"], door_range="door", lock="key.on"))])
wl.advance(steps(0.2, wl.dt))
wl.data.qfrc_applied[dof(wl.model, "handle")] = 1.5
push(wl, "door", 6.0, 0.5)
C.ok("latch: deadlocked, pressing the handle does not open it", wl.observables()["door.latched"] and q(wl.model, wl.data, "door") < 0.02 and q(wl.model, wl.data, "handle") > 0.6)
push(wl, "rocker", -0.09, 0.15); push(wl, "door", 6.0, 0.5)
C.ok("latch: with the deadlock off, pressing the handle opens it", not wl.observables()["key.on"] and wl.observables()["door.open"])

# ---------------- Latch: magnetic catch, door closer ----------------
for i in range(steps(0.8, w.dt)):          # ramp the force slowly to 0.3 N·m over 0.5 s (a sudden pull would carry past the catch's range by inertia)
    d.qfrc_applied[dof(m, "cab")] = -0.3 * min(1.0, i * w.dt / 0.5)
    w.advance(1)
C.ok("magnetic catch: a slow pull to 0.3 N·m does not open it (holding torque 0.5)", O()["cab.latched"] and abs(q(m, d, "cab")) < 0.02, f"door angle {q(m, d, 'cab'):.4f}")
d.qfrc_applied[dof(m, "cab")] = 0
w.advance(steps(0.2, w.dt))
push(w, "cab", -0.9, 0.5)
C.ok("magnetic catch: 0.9 N·m pulls it open", O()["cab.open"] and not O()["cab.latched"], f"door angle {q(m, d, 'cab'):.2f}")
d.qpos[m.jnt_qposadr[m.joint("cdoor").id]] = 1.0
w.advance(steps(5.0, w.dt))
C.ok("door closer: a door opened to 1 rad closes by itself within 5 s", q(m, d, "cdoor") < 0.02 and not O()["cdoor.open"] and O()["cdoor.open_count"] == 1, f"door angle {q(m, d, 'cdoor'):.4f}")

# ---------------- CoupledJoints ----------------
C.ok("pedal coupling: lid closed when not pressed", q(m, d, "binlid") < 0.05 and not O()["bin.engaged"], f"lid {q(m, d, 'binlid'):.3f}")
d.qfrc_applied[dof(m, "pedal")] = 1.0
w.advance(steps(0.8, w.dt))
C.ok("pedal coupling: pedal fully down opens the lid", q(m, d, "binlid") > 1.2 and O()["bin.engaged"], f"pedal {q(m, d, 'pedal'):.2f}, lid {q(m, d, 'binlid'):.2f}")
d.qfrc_applied[dof(m, "pedal")] = 0
w.advance(steps(1.0, w.dt))
C.ok("pedal coupling: foot off, the lid drops back", q(m, d, "binlid") < 0.05, f"lid {q(m, d, 'binlid'):.3f}")
h0 = q(m, d, "lift")
push_body(w, "column", [0, 0, 130, 0, 0, 0], 1.0)
C.ok("lever release: without the lever, lifting 80 N (net) does not move the top", abs(q(m, d, "lift") - h0) < 0.005 and not O()["table.engaged"], f"moved {(q(m, d, 'lift') - h0) * 1000:.1f} mm")
w.advance(steps(0.4, w.dt))
d.qfrc_applied[dof(m, "lever")] = 0.4
w.advance(steps(0.2, w.dt))
push_body(w, "column", [0, 0, 130, 0, 0, 0], 1.0)
h1 = q(m, d, "lift")
C.ok("lever release: lifting with the lever pulled raises the top", O()["table.engaged"] and h1 - h0 > 0.03, f"rose {(h1 - h0) * 100:.1f} cm")
d.qfrc_applied[dof(m, "lever")] = 0
w.advance(steps(0.2, w.dt))
h1 = q(m, d, "lift")
w.advance(steps(1.0, w.dt))
C.ok("lever release: after letting go of the lever it locks at the new height", not O()["table.engaged"] and abs(q(m, d, "lift") - h1) < 0.004, f"moved another {(q(m, d, 'lift') - h1) * 1000:.1f} mm in 1 s")

# ---------------- ThreadedCap ----------------
fq = m.jnt_qposadr[m.joint("capfree").id]
C.ok("threaded cap: while engaged the twin rests in place without collision", O()["cap.engaged"] and np.allclose(d.qpos[fq:fq + 3], [1, 4, 0.5]) and m.geom_contype[m.geom("capfree").id] == 0)
push(w, "cap_turn", 0.3, 1.0)
C.ok("threaded cap: below 1.5 turns it stays on, rising with the angle", O()["cap.engaged"] and 0.3 < O()["cap.turns"] < 1.5 and q(m, d, "cap_rise") > 0.0005,
     f"{O()['cap.turns']:.2f} turns, risen {q(m, d, 'cap_rise') * 1000:.2f} mm")
d.qfrc_applied[dof(m, "cap_turn")] = 0.3
for _ in range(steps(6.0, w.dt)):
    w.advance(1)
    if not O()["cap.engaged"]:
        break
d.qfrc_applied[dof(m, "cap_turn")] = 0
cap_at = d.xpos[m.body("cap").id].copy()
w.advance(1)
C.ok("threaded cap: after enough turns it comes off and the twin appears at the cap's position", not O()["cap.engaged"] and O()["cap.release_count"] == 1 and np.linalg.norm(d.qpos[fq:fq + 3] - cap_at) < 0.003
     and m.geom_contype[m.geom("capfree").id] == 1 and m.geom_contype[m.geom("cap").id] == 0 and m.geom_rgba[m.geom("cap").id, 3] == 0,
     f"apart {np.linalg.norm(d.qpos[fq:fq + 3] - cap_at) * 1000:.2f} mm")
C.ok("threaded cap: the visual timeline records visibility", w.visual_state.get("visible:cap") is False and w.visual_state.get("visible:capfree") is True)
w.advance(steps(0.6, w.dt))
C.ok("threaded cap: the released cap is free and lands on the bottle mouth without passing through", 0.20 < d.qpos[fq + 2] < 0.215, f"z={d.qpos[fq + 2]:.4f}")
place(w, "capfree", [0.3, 4, 0.3]); w.advance(steps(0.1, w.dt))
C.ok("threaded cap: stays released after being taken away", not O()["cap.engaged"])
place(w, "capfree", cap_at + [0.002, 0, 0]); w.advance(steps(0.006, w.dt))
C.ok("threaded cap: put back on the mouth it engages again, a quarter turn before release", O()["cap.engaged"] and O()["cap.attach_count"] == 1 and abs(O()["cap.turns"] - 1.25) < 0.05, f"{O()['cap.turns']:.2f} turns")
place(w, "capfree", [0.3, 4.3, 0.3]); w.advance(steps(0.1, w.dt))

# ---------------- DetachableLid ----------------
lq = m.jnt_qposadr[m.joint("jarlid").id]
lid0 = d.qpos[lq:lq + 3].copy()
push_body(w, "jarlid", [0, 0, 2.5, 0, 0, 0], 0.5)
C.ok("lid: 2.5 N cannot lift it (threshold 4 N)", O()["jarlid.attached"] and np.linalg.norm(d.qpos[lq:lq + 3] - lid0) < 0.002)
push_body(w, "jarlid", [0, 0, 8.0, 0, 0, 0], 0.15)
C.ok("lid: lifted with 8 N it detaches", not O()["jarlid.attached"] and O()["jarlid.detach_count"] == 1 and d.qpos[lq + 2] > lid0[2] + 0.02, f"rose {(d.qpos[lq + 2] - lid0[2]) * 100:.1f} cm")
place(w, "jarlid", [2.3, 4, 0.05]); w.advance(steps(0.2, w.dt))
C.ok("lid: placed elsewhere it does not re-attach by itself", not O()["jarlid.attached"])
place(w, "jarlid", lid0 + [0.004, -0.003, 0.001]); w.advance(steps(0.016, w.dt))
C.ok("lid: put back within tolerance it locks on again", O()["jarlid.attached"] and O()["jarlid.attach_count"] == 1)
push_body(w, "jarlid", [2.0, 0, 0, 0, 0, 0], 0.5)
C.ok("lid: once on, a 2 N sideways push does not knock it off", O()["jarlid.attached"] and np.linalg.norm(d.qpos[lq:lq + 3] - lid0) < 0.008, f"off by {np.linalg.norm(d.qpos[lq:lq + 3] - lid0) * 1000:.1f} mm")

# ---------------- Hanging ----------------
tq = m.jnt_qposadr[m.joint("towel").id]
C.ok("hook: hangs on a at the start", O()["towel.hanging"] and O()["towel.hook"] == "a" and abs(d.qpos[tq + 2] - 1.15) < 0.003)
push_body(w, "towel", [1.5, 0, 0, 0, 0, 0], 0.5)
C.ok("hook: a 1.5 N sideways push does not knock it off", O()["towel.hanging"])
w.advance(steps(0.2, w.dt))
push_body(w, "towel", [0, 0, 1.0, 0, 0, 0], 0.5)
C.ok("hook: lifting with 1 N (less than its 1.96 N weight) does not detach it", O()["towel.hanging"])
push_body(w, "towel", [0, 0, 3.2, 0, 0, 0], 0.2)
C.ok("hook: lifted up (3.2 N, more than its weight) it comes off", not O()["towel.hanging"] and O()["towel.release_count"] == 1 and O()["towel.hook"] == "")
w.advance(steps(0.8, w.dt))
C.ok("hook: once off it falls to the floor", d.qpos[tq + 2] < 0.1, f"z={d.qpos[tq + 2]:.3f}")
place(w, "towel", [4.4, 4.002, 1.151]); w.advance(steps(0.016, w.dt))
C.ok("hook: bringing the loop to hook b hangs it there", O()["towel.hanging"] and O()["towel.hook"] == "b" and O()["towel.hang_count"] == 1)
w.advance(steps(1.0, w.dt))
C.ok("hook: once hung it stays where it was put, not pulled back to hook a", np.linalg.norm(d.qpos[tq:tq + 3] - [4.4, 4.002, 1.151]) < 0.003, f"off by {np.linalg.norm(d.qpos[tq:tq + 3] - [4.4, 4.002, 1.151]) * 1000:.2f} mm")

# ---------------- WheelBrake ----------------
wv = dof(m, "wheel")
push(w, "wheel", 2.0, 0.5)
C.ok("wheel brake: released, 2 N·m turns the wheel (speed read from the joint velocity port)", abs(d.qvel[wv]) > 1.0 and not O()["brake.locked"] and abs(O()["brake.wheel_speed"] - d.qvel[wv]) < 0.5, f"{O()['brake.wheel_speed']:.2f} rad/s")
push(w, "brake", 4.0, 0.4)
w.advance(steps(0.5, w.dt))
C.ok("wheel brake: the lever pushed over its dead point snaps on and stays (detent spring) and the wheel is braked", O()["brake.locked"] and O()["brake.lever_deg"] > 18 and abs(d.qvel[wv]) < 1e-3, f"lever {O()['brake.lever_deg']:.0f}°")
a0 = q(m, d, "wheel")
push(w, "wheel", 5.0, 0.5)
C.ok("wheel brake: braked, 5 N·m for half a second turns the wheel less than 3° (dry friction is a soft constraint and creeps slowly)", abs(q(m, d, "wheel") - a0) < 0.05, f"turned {abs(q(m, d, 'wheel') - a0):.4f} rad")
push(w, "brake", -4.0, 0.4); w.advance(steps(0.1, w.dt))
push(w, "wheel", 2.0, 0.5)
C.ok("wheel brake: released, the wheel turns again", not O()["brake.locked"] and abs(d.qvel[wv]) > 1.0)

# ---------------- binding errors must be explained clearly ----------------
mk = lambda b, **kw: World(*build(XML, EQ, ACT), b, frames=FRAMES, **kw)
C.raises("binding: missing required role", lambda: mk([dict(name="x", type="WheelBrake", bind=dict(lever="brake"))]), BindingError, ["wheel_damping", "WheelBrake"])
C.raises("binding: misspelt joint name suggests similar names", lambda: mk([dict(name="x", type="SpringReturnButton", bind=dict(joint="btnn"))]), BindingError, ["btnn", "'btn'"])
C.raises("binding: frame not found", lambda: mk([dict(name="x", type="Hanging", bind=dict(force="hang_towel", loop="towel_loopp", hooks=["hook_a"], weld="hang_towel"))]),
         BindingError, ["towel_loopp", "towel_loop", "frames"])
C.raises("binding: a hook constraint with the item as body1 raises an error", lambda: World(*build(XML, '<weld name="hang_towel" body1="towel" body2="world"/><weld name="jarlid" body1="jar" body2="jarlid"/>', ACT),
         [dict(name="x", type="Hanging", bind=dict(force="hang_towel", loop="towel_loop", hooks=["hook_a"], weld="hang_towel"))], frames=FRAMES), BindingError, ["body2=item"])
C.raises("binding: no such type", lambda: mk([dict(name="x", type="Buton", bind={})]), BindingError, ["Buton", "SpringReturnButton"])
C.raises("binding: two behaviours write the same output", lambda: mk([BIND[0], dict(name="y", type="BistableRocker", bind=dict(joint="btn", spring="btn"))]), BindingError, ["same target"])
C.raises("binding: misspelt parameter name", lambda: mk([dict(name="x", type="SpringReturnButton", bind=dict(joint="btn"), params=dict(forse=1))]), BindingError, ["forse", "force"])
C.raises("binding: joint without limits", lambda: mk([dict(name="x", type="SpringReturnButton", bind=dict(joint="wheel"))]), BindingError, ["wheel", "limits"])

# ---------------- snapshot/restore ----------------
w = fresh()
m, d = w.model, w.data
w.advance(steps(0.4, w.dt))


def script(k):
    ts = k * w.dt + 1e-9            # seconds since the script started (+1e-9: a step on a boundary counts as reached)
    """A sequence of actions that depends only on the time: press the button, flip the rocker, open the door, press the pedal, unscrew the cap, lift the lid, lift the towel, pull the brake."""
    f = d.qfrc_applied
    f[dof(m, "btn")] = 4.0 if 0.1 <= ts < 0.3 or 0.8 <= ts < 1 else 0.0
    f[dof(m, "rocker")] = 0.09 if 0.2 <= ts < 0.36 else -0.09 if 1.4 <= ts < 1.56 else 0.0
    f[dof(m, "handle")] = 1.5 if 0.2 <= ts < 1 else 0.0
    f[dof(m, "door")] = 6.0 if 0.4 <= ts < 1 else -6.0 if 1.2 <= ts < 2.2 else 0.0
    f[dof(m, "cab")] = -0.9 if 0.6 <= ts < 1 else 0.0
    f[dof(m, "pedal")] = 1.0 if 0.4 <= ts < 1.2 else 0.0
    f[dof(m, "lever")] = 0.4 if 0.6 <= ts < 1.6 else 0.0
    f[dof(m, "cap_turn")] = 0.3
    f[dof(m, "brake")] = 4.0 if 1 <= ts < 1.4 else 0.0
    f[dof(m, "wheel")] = 2.0
    d.xfrc_applied[m.body("column").id, 2] = 130.0 if 0.7 <= ts < 1.6 else 0.0
    d.xfrc_applied[m.body("jarlid").id, 2] = 8.0 if 0.8 <= ts < 0.92 else 0.0
    d.xfrc_applied[m.body("towel").id, 2] = 3.2 if 1.2 <= ts < 1.4 else 0.0


K0 = steps(0.24, w.dt)
for k in range(K0):                       # run a while first, so the snapshot falls in the middle of the button and door handle being pressed
    script(k); w.advance(1)
s0 = w.capture_state()
obs_same, qpos_same, back_same = roundtrip(w, lambda k: script(k + K0), steps(3.0, w.dt))
o = w.observables()
C.ok("replay: the events in the script actually happened", o["btn.press_count"] == 2 and o["rocker.toggle_count"] == 2 and o["door.open_count"] == 1 and o["cap.release_count"] == 1
     and o["jarlid.detach_count"] == 1 and o["towel.release_count"] == 1 and o["brake.locked"] is True and o["table.follower_target"] > 0.02,
     {k: o[k] for k in ("btn.press_count", "rocker.toggle_count", "door.open_count", "cap.release_count", "jarlid.detach_count", "towel.release_count")})
C.ok("replay: after restore, identical to the snapshot moment", back_same)
C.ok("replay: snapshot -> 3 s -> restore -> 3 s, public state and visual timeline bit-identical", obs_same)
C.ok("replay: qpos bit-identical", qpos_same)
w.restore_state(s0)
C.ok("replay: restore also reverts model arrays changed by behaviours (cap collision, door limits)", m.geom_contype[m.geom("cap").id] == 1 and m.geom_contype[m.geom("capfree").id] == 0
     and m.jnt_range[m.joint("door").id, 1] > 1.0 and w.observables()["cap.engaged"])
C.done()

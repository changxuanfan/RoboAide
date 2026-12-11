"""OnOffAppliance and the sound field: a rocker or a button toggles an appliance, a spinning part spins up and coasts down, the
indicator and the power draw follow, and every start and stop is a sound event that task checks can ask for.
Run: MUJOCO_GL=egl .venv/bin/python tests/unit/behaviors/test_onoff_appliance.py"""
import os
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
from roboaide.behaviors import BindingError, World
from tests.unit.behaviors.rig import Check, build, push

C = Check("on/off appliance and sound events")
XML = """
<body name="wall" pos="0 0 1"><geom class="nc" type="box" size=".05 .5 .5" mass="1"/>
  <body name="rocker" pos=".06 0 0"><joint name="rocker" type="hinge" axis="0 1 0" range="-0.105 0.105" damping="0.05" frictionloss="0.02"/><geom class="nc" type="box" size=".003 .01 .015" mass="0.01"/></body>
  <body name="btn" pos=".06 .1 0"><joint name="btn" type="slide" axis="1 0 0" range="0 0.0025" damping="8" frictionloss="0.1"/><geom class="nc" type="cylinder" size=".009 .003" mass="0.004"/></body>
</body>
<body name="fan_a" pos="1 0 1"><joint name="fan_a" type="hinge" axis="0 0 1" damping="0.0005"/><geom class="nc" type="cylinder" size=".1 .005" mass="0.1"/></body>
<body name="fan_b" pos="1 1 1"><joint name="fan_b" type="hinge" axis="0 0 1" damping="0.0005"/><geom class="nc" type="cylinder" size=".1 .005" mass="0.1"/></body>
"""
ACT = '<velocity name="fan_a_motor" joint="fan_a" kv="0.05"/>'
R = dict(name="rocker", type="BistableRocker", bind=dict(joint="rocker", spring="rocker", damping="rocker", frictionloss="rocker"))
B = dict(name="btn", type="SpringReturnButton", bind=dict(joint="btn", spring="btn", damping="btn", frictionloss="btn"), params=dict(force=2.5))
FAN_A = dict(name="fan_a", type="OnOffAppliance", bind=dict(switch=["rocker.on"], spin="fan_a_motor", spin_vel="fan_a", light="fan_a_led", at="fan_a"),
             params=dict(rpm=600.0, watts=30.0))
FAN_B = dict(name="fan_b", type="OnOffAppliance", bind=dict(button="btn.press_count", spin_force="fan_b", spin_vel="fan_b"),
             params=dict(socket="mains", rpm=300.0, watts=12.0, gain=0.01, torque_max=0.2))
NOISE = dict(name="noise", type="OnOffAppliance", bind=dict(button="btn.press_count"), params=dict(watts=3.0, sound_on="", sound_off="noise_stop"))
BIND = [R, B, FAN_A, FAN_B, NOISE]


def press(w):
    push(w, "btn", 3.0, 0.15)
    w.advance(150)


m, d = build(XML, actuator=ACT)
w = World(m, d, BIND)
O, snd = w.observables, w.fields["sound"]
w.advance(200)
C.ok("at rest everything is off and silent", not O()["fan_a.running"] and not O()["fan_b.running"] and not O()["noise.running"]
     and O()["fan_a.rpm"] < 1 and O()["@sound.count"] == 0 and O()["@sound.events"] == [])
C.ok("battery powered (socket None) counts as powered while off; nothing draws", O()["fan_a.powered"] and O()["fan_a.watts"] == 0.0 and O()["@power.mains.load_w"] == 0.0)

push(w, "rocker", 0.09, 0.15)
t_on = d.time
w.advance(1000)
C.ok("rocker on: fan A runs at its rpm through the velocity actuator", O()["fan_a.running"] and abs(O()["fan_a.rpm"] - 600.0) < 30.0, f"{O()['fan_a.rpm']:.1f} rpm")
C.ok("its indicator lit and it draws its watts, off the mains (battery)", w.visual_state["emission:fan_a_led"][0] == 1.0 and O()["fan_a.watts"] == 30.0
     and O()["@power.mains.load_w"] == 0.0)
ev = snd.events(source="fan_a")
C.ok("one power_on sound event from fan A, at the fan, at the moment it started", len(ev) == 1 and ev[0]["kind"] == "power_on" and ev[0]["pos"] == [1.0, 0.0, 1.0]
     and t_on - 0.3 <= ev[0]["t"] <= t_on + 0.2 and ev[0]["loudness_db"] == 50.0, ev)
C.ok("button appliances untouched by the rocker", not O()["fan_b.running"] and not O()["noise.running"])

snap = w.capture_state()
press(w)
w.advance(1500)
C.ok("button press: fan B toggles on and its hinge is driven towards its rpm (settles a little below against the damping)",
     O()["fan_b.running"] and 250.0 < O()["fan_b.rpm"] <= 305.0, f"{O()['fan_b.rpm']:.1f} rpm")
C.ok("fan B is plugged into the mains: the mains carries its 12 W", abs(O()["@power.mains.load_w"] - 12.0) < 1e-9)
C.ok("the same press started the noise machine with no sound (sound_on empty)", O()["noise.running"] and not snd.any_sound(source="noise"))
C.ok("fan B emitted power_on", snd.any_sound(kind="power_on", source="fan_b") and O()["@sound.count"] == 2)

push(w, "rocker", -0.09, 0.15)
w.advance(600)
C.ok("rocker off: fan A stops (actuator target 0), indicator out, no draw", not O()["fan_a.running"] and O()["fan_a.rpm"] < 5.0
     and w.visual_state["emission:fan_a_led"][0] == 0.0 and O()["fan_a.watts"] == 0.0, f"{O()['fan_a.rpm']:.1f} rpm")
C.ok("any_sound: power_off from fan A yes; from fan B no; since a later time no",
     snd.any_sound(kind="power_off", source="fan_a") and not snd.any_sound(kind="power_off", source="fan_b")
     and not snd.any_sound(kind="power_off", since=d.time + 1.0))

rpm0 = O()["fan_b.rpm"]
press(w)
C.ok("second press: fan B off, it coasts (still turning, slower), no torque, no draw; the noise machine stops with noise_stop",
     not O()["fan_b.running"] and 0.0 < O()["fan_b.rpm"] < rpm0 and d.qfrc_applied[m.joint("fan_b").dofadr[0]] == 0.0
     and O()["@power.mains.load_w"] == 0.0 and snd.any_sound(kind="noise_stop", source="noise"), f"{rpm0:.0f} -> {O()['fan_b.rpm']:.0f} rpm")
C.ok("sound events are numbered in order and the observable lists them", [e["seq"] for e in O()["@sound.events"]] == [1, 2, 3, 4, 5]
     and O()["@sound.last_seq"] == 5, [(e["seq"], e["source"], e["kind"]) for e in O()["@sound.events"]])

w.restore_state(snap)
C.ok("restore: the sound field returns to the snapshot (one event), fan B off again", O()["@sound.count"] == 1 and len(snd.events()) == 1
     and not O()["fan_b.running"])
press(w)
C.ok("after restore the seq goes on from the snapshot (2), not from before the restore", snd.events(source="fan_b")[0]["seq"] == 2)

w.advance(int(31.0 / m.opt.timestep))
C.ok("events older than keep_s (30 s) are dropped; the count is kept", snd.events() == [] and O()["@sound.count"] == 2)
for i in range(300):
    snd.emit("test", "tick")
C.ok("at most max_events are kept, oldest dropped", len(snd.events()) == 256 and snd.events()[0]["seq"] == 302 - 255)

m2, d2 = build(XML, actuator=ACT)
C.raises("no control bound: binding error", lambda: World(m2, d2, [dict(name="x", type="OnOffAppliance", bind=dict())]), BindingError, ["switch", "button"])
m2, d2 = build(XML, actuator=ACT)
C.raises("spin_force without spin_vel: binding error", lambda: World(m2, d2, [R, dict(name="x", type="OnOffAppliance", bind=dict(switch=["rocker.on"], spin_force="fan_b"))]),
         BindingError, ["spin_vel"])
C.done()

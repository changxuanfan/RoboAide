"""OnOffAppliance step 4 additions: fan levels by button (cooker hood), the running sound with a volume knob (radio, white noise),
the rotary on/off volume knob of the radio as the switch.
Run: MUJOCO_GL=egl .venv/bin/python tests/unit/behaviors/test_onoff_levels.py"""
import math
import os
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
from roboaide.behaviors import World
from tests.helpers import steps
from tests.unit.behaviors.rig import Check, build, push

C = Check("on/off appliance: levels, running sound, volume")
XML = """
<body name="hood" pos="0 0 2"><geom class="nc" type="box" size=".3 .3 .1" mass="1"/>
  <body name="btn_fan" pos=".31 0 0"><joint name="btn_fan" type="slide" axis="-1 0 0" range="0 0.0025" damping="8" frictionloss="0.1"/><geom class="nc" type="cylinder" size=".009 .003" mass="0.004"/></body>
  <body name="hood_fan" pos="0 0 -.05"><joint name="hood_fan" type="hinge" axis="0 0 1" damping="0.0005"/><geom class="nc" type="cylinder" size=".1 .005" mass="0.1"/></body>
</body>
<body name="radio" pos="2 0 1"><geom class="nc" type="box" size=".1 .05 .06" mass="1"/>
  <body name="radio_volume" pos=".1 0 0"><joint name="radio_volume" type="hinge" axis="1 0 0" range="0 4.712" damping="0.02" frictionloss="0.01"/><geom class="nc" type="cylinder" size=".015 .007" mass="0.012"/></body>
</body>
"""
ACT = '<velocity name="hood_motor" joint="hood_fan" kv="0.05"/>'
BIND = [dict(name="hood_btn_fan", type="SpringReturnButton", bind=dict(joint="btn_fan", spring="btn_fan", damping="btn_fan", frictionloss="btn_fan"), params=dict(force=2.5)),
        dict(name="hood_fan", type="OnOffAppliance", bind=dict(button="hood_btn_fan.press_count", spin="hood_motor", spin_vel="hood_fan"),
             params=dict(levels=[0.6, 1.0], rpm=1000.0, watts=90.0, sound_on="fan", sound_off="", sound_running="fan", sound_period_s=4.0, running_db=58.0, running_db_min=58.0)),
        dict(name="radio_volume", type="DetentIndex", bind=dict(joint="radio_volume"), params=dict(count=12)),
        dict(name="radio", type="OnOffAppliance", bind=dict(switch=["radio_volume.index"], volume="radio_volume.angle_deg", at="radio"),
             params=dict(watts=4.0, sound_on="", sound_off="", sound_running="radio", sound_period_s=5.0, running_db=65.0, running_db_min=35.0, volume_max=270.0))]


def press(w):
    push(w, "btn_fan", 3.0, 0.15)
    w.advance(steps(0.3, w.dt))


def knob(w, deg):
    d.qpos[m.joint("radio_volume").qposadr[0]] = math.radians(deg)
    w.advance(steps(0.2, w.dt))


m, d = build(XML, actuator=ACT)
w = World(m, d, BIND)
O, snd = w.observables, w.fields["sound"]
w.advance(steps(0.2, w.dt))
C.ok("at rest: hood fan off (level 0), radio off (knob at 0 = the off detent), silent",
     O()["hood_fan.level"] == 0 and not O()["radio.running"] and O()["radio.loudness_db"] == 0.0 and snd.events() == [])
press(w)
w.advance(steps(1.6, w.dt))
C.ok("hood key once: level 1 = 60 % (600 rpm, 54 W)", O()["hood_fan.level"] == 1 and abs(O()["hood_fan.rpm"] - 600) < 30 and abs(O()["hood_fan.watts"] - 54.0) < 1e-9,
     f"{O()['hood_fan.rpm']:.0f} rpm")
press(w)
w.advance(steps(1.6, w.dt))
C.ok("twice: level 2 = full (1000 rpm, 90 W), still one start sound", O()["hood_fan.level"] == 2 and abs(O()["hood_fan.rpm"] - 1000) < 50
     and O()["hood_fan.watts"] == 90.0, f"{O()['hood_fan.rpm']:.0f} rpm")
n_fan = len(snd.events(source="hood_fan"))
w.advance(int(8.2 / m.opt.timestep))
T = [e["t"] for e in snd.events(source="hood_fan")]
C.ok("while running the fan hum repeats every 4 s (the first 4 s after the start sound)", len(T) - n_fan == 2 and all(abs(b - a - 4.0) < 0.05 for a, b in zip(T, T[1:])) and snd.events(source="hood_fan")[-1]["loudness_db"] == 58.0,
     [(e["t"], e["kind"]) for e in snd.events(source="hood_fan")])
press(w)
w.advance(steps(1.6, w.dt))
n_after = len(snd.events(source="hood_fan"))
w.advance(int(5.0 / m.opt.timestep))
C.ok("third press: off, spins down, no more hum (sound_off empty)", O()["hood_fan.level"] == 0 and not O()["hood_fan.running"] and O()["hood_fan.rpm"] < 30
     and len(snd.events(source="hood_fan")) == n_after)

knob(w, 135.0)
C.ok("radio knob turned off its 0 detent: on, the running sound at half volume (50 dB), at the radio",
     O()["radio.running"] and abs(O()["radio.loudness_db"] - 50.0) < 0.5 and snd.any_sound(kind="radio", source="radio")
     and snd.events(source="radio")[0]["pos"] == [2.0, 0.0, 1.0], O()["radio.loudness_db"])
knob(w, 270.0)
w.advance(int(5.1 / m.opt.timestep))
C.ok("turned up: the next radio events are at 65 dB", abs(snd.events(source="radio")[-1]["loudness_db"] - 65.0) < 0.1, snd.events(source="radio")[-1]["loudness_db"])
knob(w, 0.0)
k = len(snd.events(source="radio"))
w.advance(int(6.0 / m.opt.timestep))
C.ok("back to the off detent: off, silent", not O()["radio.running"] and O()["radio.loudness_db"] == 0.0 and len(snd.events(source="radio")) == k)
C.done()

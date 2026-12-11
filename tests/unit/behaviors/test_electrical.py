"""Tests of electrical behaviours (the mains library: the rooms run on batteries; this script binds its lamp and TV
to the mains explicitly to keep the mains, socket and plug types covered): socket/plug, lamps, call system, remote + TV, air conditioner, bed handset, curtain, clocks,
displays, radiator. Every operation applies force on the joints of buttons, rockers and valves.
Run: MUJOCO_GL=egl .venv/bin/python tests/unit/behaviors/test_electrical.py"""
import json
import math
import os
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
from roboaide.behaviors import Timeline, World, visual_state_at
from tests.unit.behaviors.rig import Check, build, dof, place, push, q, roundtrip

C = Check("electrical behaviours")
BTN = []


def btn(name, pos):
    BTN.append(name)
    return (f'<body name="{name}" pos="{pos[0]} {pos[1]} {pos[2]}"><joint name="{name}" type="slide" axis="0 0 -1" range="0 0.003" damping="3" frictionloss="0.8"/>'
            f'<geom class="nc" type="box" size=".006 .006 .002" mass="0.005"/></body>')


TV_KEYS = ("power", "ch_up", "ch_down", "vol_up", "vol_down", "mute")
AC_KEYS = ("power", "mode", "temp_up", "temp_down", "swing")
BED_KEYS = ("backrest_up", "backrest_down", "knee_up", "knee_down", "height_up", "height_down")
XML = f"""
<body name="wall" pos="0 0 1"><geom class="nc" type="box" size=".05 .5 .5" mass="1"/>
  <body name="rocker" pos=".06 0 0"><joint name="rocker" type="hinge" axis="0 1 0" range="-0.105 0.105" damping="0.05" frictionloss="0.02"/><geom class="nc" type="box" size=".003 .01 .015" mass="0.01"/></body>
  <body name="rocker2" pos=".06 .1 0"><joint name="rocker2" type="hinge" axis="0 1 0" range="-0.105 0.105" damping="0.05" frictionloss="0.02"/><geom class="nc" type="box" size=".003 .01 .015" mass="0.01"/></body>
  {btn("lamp_btn", (.06, .2, 0))}{btn("panel_call", (.06, .3, 0))}{btn("panel_cancel", (.06, .35, 0))}{btn("thermo_btn", (.06, .4, 0))}{btn("scale_btn", (.06, .45, 0))}
  <body name="valve" pos=".06 -.2 0"><joint name="valve" type="hinge" axis="1 0 0" range="0 4.712" damping="0.05" frictionloss="0.02"/><geom class="nc" type="cylinder" size=".02 .01" mass="0.05"/></body>
</body>
<body name="pendant" pos="0 1 0.8"><geom class="nc" type="box" size=".02 .03 .01" mass="0.05"/>{btn("call_btn", (0, 0, .012))}</body>
<body name="plug" pos="1 1 0.3"><freejoint name="plug"/><geom type="box" size=".01 .01 .01" mass="0.03"/></body>
<body name="remote" pos="0 0 1.0"><joint name="aim" type="hinge" axis="0 0 1" damping="1" frictionloss="0.5"/><geom class="nc" type="box" size=".08 .02 .008" mass="0.1"/>
  {"".join(btn("tv_" + k, (-.06 + .02 * i, 0, .01)) for i, k in enumerate(TV_KEYS))}</body>
<body name="remote_ac" pos="0 -1 1.0"><geom class="nc" type="box" size=".08 .02 .008" mass="0.1"/>
  {"".join(btn("ac_" + k, (-.06 + .02 * i, 0, .01)) for i, k in enumerate(AC_KEYS))}</body>
<body name="tv" pos="3 0 1"><geom class="nc" type="box" size=".03 .5 .3" mass="8"/></body>
<body name="ac" pos="3 -1 2.2"><geom class="nc" type="box" size=".1 .45 .15" mass="10"/>
  <body name="flap" pos="-.1 0 -.15"><joint name="flap" type="hinge" axis="0 1 0" range="-0.873 0" damping="0.05" frictionloss="0.02"/><geom class="nc" type="box" size=".04 .4 .004" pos="-.04 0 0" mass="0.3"/></body></body>
<body name="bedframe" pos="-2 0 0.3"><geom class="nc" type="box" size="1 .45 .05" mass="60"/>
  <body name="platform" pos="0 0 .1"><joint name="bed_height" type="slide" axis="0 0 1" range="0 0.42" damping="3" frictionloss="0.8"/><geom class="nc" type="box" size="1 .45 .02" mass="20"/>
    <body name="backrest" pos="-.2 0 .03"><joint name="bed_backrest" type="hinge" axis="0 1 0" range="0 1.222" damping="0.05" frictionloss="0.02"/><geom class="nc" type="box" size=".4 .45 .02" pos="-.4 0 0" mass="8"/></body>
    <body name="knee" pos=".2 0 .03"><joint name="bed_knee" type="hinge" axis="0 -1 0" range="0 0.611" damping="0.05" frictionloss="0.02"/><geom class="nc" type="box" size=".2 .45 .02" pos=".2 0 0" mass="4"/></body>
  </body>
  <body name="handset" pos="0 .6 .3"><geom class="nc" type="box" size=".03 .08 .01" mass="0.2"/>{"".join(btn("hs_" + k, (0, -.06 + .02 * i, .012)) for i, k in enumerate(BED_KEYS))}</body>
</body>
<body name="curtain" pos="0 -3 1.5"><joint name="curtain" type="slide" axis="1 0 0" range="0 1.2" damping="3" frictionloss="0.8"/><geom class="nc" type="box" size=".6 .01 1" mass="1.5"/></body>
"""
ACT = ('<position name="bed_height_hold" joint="bed_height" kp="300000" kv="6000"/><position name="bed_backrest_hold" joint="bed_backrest" kp="8000" kv="300"/>'
       '<position name="bed_knee_hold" joint="bed_knee" kp="8000" kv="300"/>')
YZ = [math.sqrt(0.5), 0, math.sqrt(0.5), 0]            # turns the frame's z axis to the body's +x
FRAMES = {"plug_tip": {"body": "plug", "pos": [0, 0, 0]}, "sock1_face": {"body": "world", "pos": [1, 0, 0.3]}, "sock2_face": {"body": "world", "pos": [1, -1, 0.3]},
          "tv_emitter": {"body": "remote", "pos": [0.08, 0, 0], "quat": YZ}, "tv_receiver": {"body": "tv", "pos": [-0.03, 0, -0.25]},
          "ac_emitter": {"body": "remote_ac", "pos": [0.08, 0, 0], "quat": YZ}, "ac_receiver": {"body": "ac", "pos": [-0.1, 0, 0]}}
B = lambda n: dict(name=n, type="SpringReturnButton", bind=dict(joint=n, spring=n, damping=n, frictionloss=n))
R = lambda n: dict(name=n, type="BistableRocker", bind=dict(joint=n, spring=n, damping=n, frictionloss=n))
BIND = [B(n) for n in BTN] + [R("rocker"), R("rocker2"),
    dict(name="sock1", type="Socket"), dict(name="sock2", type="Socket", bind=dict(switch="rocker2.on")),
    dict(name="ceiling", type="Lamp", bind=dict(switch=["rocker.on"], light="ceiling_bulb"), params=dict(socket="mains", zones={"room": 150.0}, watts=18)),
    dict(name="bedlamp", type="Lamp", bind=dict(button="lamp_btn.press_count", light="bedlamp_bulb"), params=dict(socket=None, zones={"room": 60.0}, levels=[0.3, 1.0])),
    dict(name="bedlamp_plug", type="Plug", bind=dict(plug="plug_tip", sockets={"sock1": "sock1_face", "sock2": "sock2_face"}), params=dict(appliance="bedlamp")),
    dict(name="call", type="CallSystem", bind=dict(call={"pendant": "call_btn.pressed", "panel": "panel_call.pressed"}, cancel=["panel_cancel.pressed"],
                                                   indicators=["head_unit_led", "corridor_led"])),
    dict(name="remote_tv", type="RemoteControl", bind=dict(buttons={k: f"tv_{k}.pressed" for k in TV_KEYS}, emitter="tv_emitter")),
    dict(name="tv", type="Television", bind=dict(receiver="tv_receiver", screen="tv_screen", led="tv_led", osd="tv_osd"), params=dict(socket="mains", channels=["news", "opera", "weather"])),
    dict(name="remote_ac", type="RemoteControl", bind=dict(buttons={k: f"ac_{k}.pressed" for k in AC_KEYS}, emitter="ac_emitter"), params=dict(channel="ac")),
    dict(name="ac", type="AirConditioner", bind=dict(receiver="ac_receiver", louvre="flap", louvre_spring="flap", display="ac_display", led="ac_led")),
    dict(name="handset", type="BedHandset", bind=dict(buttons={k: f"hs_{k}.pressed" for k in BED_KEYS},
                                                       joints={"backrest": "bed_backrest", "knee": "bed_knee", "height": "bed_height"},
                                                       actuators={"backrest": "bed_backrest_hold", "knee": "bed_knee_hold", "height": "bed_height_hold"})),
    dict(name="curtain", type="Curtain", bind=dict(joint="curtain"), params=dict(zones={"room": 0.02})),
    dict(name="wall_clock", type="Clock", bind=dict(hour_hand="wall_clock_hour", minute_hand="wall_clock_minute")),
    dict(name="alarm_clock", type="Clock", params=dict(offset_min=5)),
    dict(name="hygrometer", type="Display", bind=dict(source="@heat.room_air.temp_c", screen="hygro_lcd"), params=dict(fmt="{:.1f}°C")),
    dict(name="thermometer", type="Display", bind=dict(trigger="thermo_btn.press_count", screen="thermo_lcd"), params=dict(fmt="{:.1f}", measure_s=1.5, value=36.6)),
    dict(name="bp", type="Display", params=dict(fmt="{:.0f}/{:.0f} pulse {:.0f}", measure_s=2.0, value=[128, 82, 71])),
    dict(name="scale", type="Display", bind=dict(power_button="scale_btn.press_count", screen="scale_lcd"), params=dict(fmt="{:.1f} kg", value=58.4, start_on=False)),
    dict(name="radiator", type="Heater", bind=dict(valve="valve", glow="radiator_glow"), params=dict(node="room_air", watts=1200.0)),
]
FIELDS = {"clock": {"start": "07:12"}}


def fresh():
    m, d = build(XML, actuator=ACT)
    return World(m, d, BIND, frames=FRAMES, fields=FIELDS)


def press(w, name, hold=0.08, wait=0.08):
    push(w, name, 4.0, hold)
    w.advance(int(wait / w.dt))


def flip(w, name, sign):
    push(w, name, 0.09 * sign, 0.15)
    w.advance(100)


w = fresh()
m, d = w.model, w.data
O = w.observables
w.advance(100)

# ---------------- clocks ----------------
C.ok("clock: two clocks read the same clock, wall clock 07:12, alarm clock 5 minutes fast", O()["wall_clock.time_text"] == "07:12" and O()["alarm_clock.time_text"] == "07:17" and O()["@clock.time_text"] == "07:12")
C.ok("clock: hand angles are in the visual state", abs(w.visual_state["value:wall_clock_hour"] - (7 * 30 + 6)) <= 0.5 and abs(w.visual_state["value:wall_clock_minute"] - 72) <= 1.5,
     f"hour hand {w.visual_state['value:wall_clock_hour']}°, minute hand {w.visual_state['value:wall_clock_minute']}°")

# ---------------- lamps, power, light ----------------
lux0 = O()["@light.room.lux"]
C.ok("light: early morning with the curtain closed the room is dark", O()["@light.room.dark"] and O()["curtain.open_frac"] == 0.0, f"{lux0:.1f} lux (outdoors {O()['@light.outdoor_lux']:.0f})")
flip(w, "rocker", +1)
C.ok("lamp: rocker switched on, the ceiling lamp lights and room illuminance rises by 150 lux", O()["ceiling.lit"] and abs(O()["@light.room.lux"] - lux0 - 150) < 1 and not O()["@light.room.dark"]
     and w.visual_state["emission:ceiling_bulb"][0] == 1.0, f"{O()['@light.room.lux']:.1f} lux")
C.ok("power: ceiling lamp 18 W plus TV standby 0.5 W counted on the mains", abs(O()["@power.mains.load_w"] - 18.5) < 1e-6, f"{O()['@power.mains.load_w']} W")
flip(w, "rocker", -1)
C.ok("lamp: switched back, the lamp goes out", not O()["ceiling.lit"] and w.visual_state["emission:ceiling_bulb"][0] == 0.0)
press(w, "lamp_btn")
C.ok("bedside lamp: unplugged, pressing the switch does not light it (switch on, but no power)", O()["bedlamp.on"] and not O()["bedlamp.powered"] and not O()["bedlamp.lit"] and not O()["bedlamp_plug.plugged"])
for _ in range(60):                                  # a hand keeps holding the plug in socket 1
    place(w, "plug", [1.003, 0.002, 0.3]); w.advance(1)
C.ok("bedside lamp: plugged into socket 1 it lights (first level 0.3)", O()["bedlamp_plug.socket"] == "sock1" and O()["bedlamp.lit"] and abs(O()["bedlamp.brightness"] - 0.3) < 1e-9
     and abs(O()["sock1.load_w"] - 9 * 0.3) < 0.01, f"socket 1 load {O()['sock1.load_w']:.2f} W")
for name in ("lamp_btn",):
    d.qfrc_applied[dof(m, name)] = 4.0
for _ in range(40):
    place(w, "plug", [1.003, 0.002, 0.3]); w.advance(1)
d.qfrc_applied[dof(m, "lamp_btn")] = 0
for _ in range(60):
    place(w, "plug", [1.003, 0.002, 0.3]); w.advance(1)
C.ok("bedside lamp: another press goes to the second level 1.0", abs(O()["bedlamp.brightness"] - 1.0) < 1e-9 and abs(O()["@light.room.lux"] - lux0 - 60) < 1)
for _ in range(60):                                  # move to socket 2: its switch (rocker2) is still off
    place(w, "plug", [1.0, -1.0, 0.3]); w.advance(1)
C.ok("bedside lamp: plugged into socket 2 with its switch off, it does not light", O()["bedlamp_plug.socket"] == "sock2" and not O()["sock2.live"] and not O()["bedlamp.lit"] and O()["bedlamp.on"])
d.qfrc_applied[dof(m, "rocker2")] = 0.09
for _ in range(120):
    if _ == 75:
        d.qfrc_applied[dof(m, "rocker2")] = 0
    place(w, "plug", [1.0, -1.0, 0.3]); w.advance(1)
C.ok("bedside lamp: switching socket 2 on lights it (switch ∧ power)", O()["sock2.live"] and O()["bedlamp.lit"])
w.advance(300)                                       # let go, the plug falls out
C.ok("bedside lamp: the plug falls out and it goes out", not O()["bedlamp_plug.plugged"] and not O()["bedlamp.lit"])
# ---------------- curtain ----------------
push(w, "curtain", 12.0, 1.5); w.advance(100)
lux1 = O()["@light.room.lux"]
C.ok("curtain: opened, daylight comes in and illuminance rises", O()["curtain.open_frac"] > 0.9 and lux1 > lux0 + 20, f"open {O()['curtain.open_frac']:.2f}, {lux0:.1f} → {lux1:.1f} lux")

# ---------------- call system ----------------
C.ok("call: no call at the start, indicators off", not O()["call.active"] and w.visual_state["emission:head_unit_led"][0] == 0.0)
t_call = d.time
press(w, "call_btn")
C.ok("call: after the bedside call key, a call is in progress and the bedside and corridor indicators are lit", O()["call.active"] and O()["call.call_count"] == 1 and O()["call.last_source"] == "pendant"
     and w.visual_state["emission:head_unit_led"][0] == 1.0 and w.visual_state["emission:corridor_led"][0] == 1.0 and abs(O()["call.last_call_time"] - t_call) < 0.1)
C.ok("call: the button springs back on release", not O()["call_btn.pressed"] and O()["call_btn.travel_frac"] < 0.1)
press(w, "call_btn"); w.advance(250)
C.ok("call: pressing again during a call only logs repeat, no new call; waiting time runs", O()["call.call_count"] == 1 and O()["call.press_count"] == 2 and O()["call.waiting_s"] > 0.5,
     f"waited {O()['call.waiting_s']:.2f} s")
press(w, "panel_cancel")
C.ok("call: the panel cancel key resets it, lights off", not O()["call.active"] and O()["call.cancel_count"] == 1 and w.visual_state["emission:corridor_led"][0] == 0.0)
press(w, "panel_call")
log = O()["call.log"]
C.ok("call: the panel call key calls too; the log has four entries in time order", O()["call.active"] and O()["call.call_count"] == 2 and [e[1] for e in log] == ["call", "repeat", "cancel", "call"]
     and [e[2] for e in log] == ["pendant", "pendant", "0", "panel"] and all(log[i][0] < log[i + 1][0] for i in range(3)), [e[1:] for e in log])

# ---------------- remote + TV ----------------
C.ok("TV: standby at the start, screen black, standby light on", not O()["tv.on"] and O()["tv.image"] == "off")
press(w, "tv_power")
C.ok("TV: the power key aimed at the TV turns it on, showing channel 1", O()["tv.on"] and O()["tv.image"] == "news" and w.visual_state["image:tv_screen"] == "news" and O()["remote_tv.last_command"] == "power")
press(w, "tv_ch_up"); press(w, "tv_ch_up")
C.ok("TV: channel up twice to 3", O()["tv.channel"] == 3 and w.visual_state["image:tv_screen"] == "weather")
press(w, "tv_ch_up")
C.ok("TV: once more wraps to 1", O()["tv.channel"] == 1 and O()["tv.image"] == "news")
press(w, "tv_ch_down")
C.ok("TV: channel down to 3", O()["tv.channel"] == 3)
press(w, "tv_vol_up"); press(w, "tv_vol_up"); press(w, "tv_vol_down")
C.ok("TV: volume +2 −1", O()["tv.volume"] == 13, O()["tv.volume"])
push(w, "tv_vol_up", 4.0, 1.0); w.advance(50)
C.ok("TV: holding the volume key for 1 s auto-repeats", 15 <= O()["tv.volume"] <= 17, O()["tv.volume"])
press(w, "tv_mute")
C.ok("TV: mute, the on-screen text follows", O()["tv.muted"] and "MUTE" in w.visual_state["text:tv_osd"], w.visual_state["text:tv_osd"])
push(w, "aim", 3.0, 1.2); w.advance(200)
ang = math.degrees(q(m, d, "aim"))
n0 = O()["tv.command_count"]
press(w, "tv_power")
C.ok("TV: with the remote turned away from the TV, pressing does nothing", O()["tv.on"] and O()["tv.command_count"] == n0 and O()["remote_tv.last_command"] == "power" and abs(ang) > 60, f"remote off by {ang:.0f}°")
tv_events = [e for e in w.timeline.events if e[1] == "image:tv_screen"]
C.ok("TV: the channel changes are in the timeline", [e[2] for e in tv_events] == ["off", "news", "opera", "weather", "news", "weather"], [e[2] for e in tv_events])

# ---------------- air conditioner ----------------
T0 = O()["@heat.room_air.temp_c"]
press(w, "ac_power")
C.ok("AC: switched on, default cool 26°C, shown on the panel", O()["ac.on"] and O()["ac.mode"] == "cool" and O()["ac.display_text"] == "Cool 26°C" and w.visual_state["text:ac_display"] == "Cool 26°C")
C.ok("AC: room at 22°C below the set point, the compressor does not run", O()["ac.thermal_w"] == 0.0)
for _ in range(8):
    press(w, "ac_temp_down", 0.06, 0.06)
C.ok("AC: 8 presses lower the set point to 18°C and cooling starts "
     "(total load = compressor 800 W + TV 80 W)",
     O()["ac.setpoint_c"] == 18.0 and O()["ac.thermal_w"] == -2600.0 and abs(O()["@power.mains.load_w"] - 880) < 1, f"total load {O()['@power.mains.load_w']:.0f} W")
w.advance(1500)
C.ok("AC: the louvre is pulled to the open position", abs(O()["ac.louvre_frac"] - 0.7) < 1e-6 and abs(q(m, d, "flap") - (-0.873 * 0.7)) < 0.08, f"louvre {math.degrees(q(m, d, 'flap')):.0f}°")
t0, T1 = d.time, O()["@heat.room_air.temp_c"]
w.advance(5000)
T2 = O()["@heat.room_air.temp_c"]
rate = (T2 - T1) / (d.time - t0)
C.ok("heat: cooling lowers the room air temperature at about −2600 W / 4e5 J/K", abs(rate - (-2600 / 4.0e5)) < 0.0005 and abs(O()["hygrometer.value"] - T2) < 0.05,
     f"{rate * 60:.3f} °C/min (theory {-2600 / 4e5 * 60:.3f}), thermometer shows {O()['hygrometer.text']}")
press(w, "ac_swing")
fs = []
for _ in range(12):
    w.advance(250); fs.append(O()["ac.louvre_frac"])
C.ok("AC: after the swing key the louvre swings between 0.4 and 1.0", O()["ac.swing"] and min(fs) < 0.5 and max(fs) > 0.9 and all(0.4 - 1e-9 <= f <= 1.0 + 1e-9 for f in fs[2:])
     and abs(q(m, d, "flap") - (-0.873 * fs[-1])) < 0.1, [round(f, 2) for f in fs])
press(w, "ac_swing"); w.advance(1500)
C.ok("AC: pressing again stops the swing and returns to the fixed opening", not O()["ac.swing"] and abs(O()["ac.louvre_frac"] - 0.7) < 1e-6)
press(w, "ac_mode")
C.ok("AC: the mode key switches to heat and the panel text changes", O()["ac.mode"] == "heat" and O()["ac.display_text"] == "Heat 18°C" and O()["ac.thermal_w"] == 0.0)
press(w, "ac_power"); w.advance(2500)
C.ok("AC: switched off, the louvre retracts and the panel goes dark", not O()["ac.on"] and O()["ac.louvre_frac"] == 0.0 and abs(q(m, d, "flap")) < 0.08 and O()["ac.display_text"] == "",
     f"on={O()['ac.on']} opening={O()['ac.louvre_frac']} louvre={q(m, d, 'flap'):.3f} text={O()['ac.display_text']!r}")
# ---------------- radiator ----------------
push(w, "valve", 0.5, 1.5); w.advance(100)
C.ok("radiator: with the valve opened it sends heat into the room air", O()["radiator.on"] and O()["radiator.output_w"] > 600, f"opening {O()['radiator.level']:.2f}, {O()['radiator.output_w']:.0f} W")
T3 = O()["@heat.room_air.temp_c"]; w.advance(2500)
C.ok("radiator: room temperature rises again", O()["@heat.room_air.temp_c"] > T3 + 0.005, f"{T3:.3f} → {O()['@heat.room_air.temp_c']:.3f} °C")

# ---------------- displays ----------------
C.ok("thermometer: the screen is empty before measuring", O()["thermometer.text"] == "" and O()["thermometer.reading_count"] == 0)
press(w, "thermo_btn"); w.advance(100)
C.ok("thermometer: after the key it first shows measuring", O()["thermometer.measuring"] and O()["thermometer.text"] == "---")
w.advance(800)
C.ok("thermometer: after 1.5 s it shows 36.6", not O()["thermometer.measuring"] and O()["thermometer.text"] == "36.6" and w.visual_state["text:thermo_lcd"] == "36.6" and O()["thermometer.reading_count"] == 1)
w.command("thermometer", "set", value=38.2)
press(w, "thermo_btn"); w.advance(900)
C.ok("thermometer: after the resident side sets the temperature to 38.2, a new measurement follows it", O()["thermometer.text"] == "38.2" and O()["thermometer.reading_count"] == 2)
C.ok("scale: the screen starts off", not O()["scale.on"] and O()["scale.text"] == "")
press(w, "scale_btn"); w.advance(600)
C.ok("scale: the power key switches it on and it shows the reading", O()["scale.on"] and O()["scale.text"] == "58.4 kg" and w.visual_state["text:scale_lcd"] == "58.4 kg")
press(w, "scale_btn"); w.advance(100)
C.ok("scale: pressed again it switches off and the screen clears", not O()["scale.on"] and O()["scale.text"] == "" and w.visual_state["text:scale_lcd"] == "")
C.ok("blood pressure monitor: a command starts a measurement", w.command("bp", "measure")["ok"])
w.advance(1100)
C.ok("blood pressure monitor: after 2 s it shows three numbers", O()["bp.text"] == "128/82 pulse 71" and O()["bp.value"] == 128.0, O()["bp.text"])

# ---------------- bed handset ----------------
b0 = q(m, d, "bed_backrest")
push(w, "hs_backrest_up", 4.0, 4.0)
b1 = q(m, d, "bed_backrest")
C.ok("handset: holding backrest up for 4 s raises the backrest at about 2.9°/s", abs(math.degrees(b1 - b0) - 4.0 * math.degrees(0.05)) < 1.5 and O()["handset.moving"] == "backrest_up",
     f"rose {math.degrees(b1 - b0):.1f}° (theory {4 * math.degrees(0.05):.1f}°)")
w.advance(500)
b2 = q(m, d, "bed_backrest")
C.ok("handset: stops on release and holds", O()["handset.moving"] == "" and abs(b2 - b1) < 0.01 and abs(O()["handset.positions"]["backrest"] - b2) < 1e-3, f"moved another {math.degrees(b2 - b1):.2f}° after release")
push(w, "hs_backrest_down", 4.0, 6.0); w.advance(250)
C.ok("handset: holding backrest down stops at 0 without passing the limit", abs(q(m, d, "bed_backrest")) < 0.01 and O()["handset.targets"]["backrest"] == 0.0, f"{math.degrees(q(m, d, 'bed_backrest')):.2f}°")
h0 = q(m, d, "bed_height")
push(w, "hs_height_up", 4.0, 3.0); w.advance(100)
C.ok("handset: raising the bed for 3 s lifts about 5 cm", abs(q(m, d, "bed_height") - h0 - 0.051) < 0.008, f"{(q(m, d, 'bed_height') - h0) * 100:.1f} cm")
k0 = q(m, d, "bed_knee")
push(w, "hs_knee_up", 4.0, 2.0); w.advance(100)
C.ok("handset: knee up for 2 s gives about 4.6°", abs(math.degrees(q(m, d, "bed_knee") - k0) - 4.6) < 1.0, f"{math.degrees(q(m, d, 'bed_knee') - k0):.1f}°")
w.fields["power"].set_on("mains", False)
k1 = q(m, d, "bed_knee")
push(w, "hs_knee_up", 4.0, 1.0); w.advance(100)
C.ok("handset: during a power cut pressing does nothing", abs(q(m, d, "bed_knee") - k1) < 0.003 and not O()["handset.powered"] and not O()["tv.on"] and O()["tv.image"] == "off")
w.fields["power"].set_on("mains", True); w.advance(50)
C.ok("power: when power returns the TV goes to standby and does not switch itself on", O()["tv.powered"] and not O()["tv.on"])

# ---------------- description table, timeline file ----------------
desc = w.describe()
C.ok("describe: every public state quantity has a type, unit and description, and the keys match observables()",
     set(O()) == {f"{b}.{k}" for b, v in desc["behaviors"].items() for k in v["observables"]} | {f"@{f}.{k}" for f, v in desc["fields"].items() for k in v["observables"]}
     and all(o["doc"] and o["type"] for v in desc["behaviors"].values() for o in v["observables"].values()), f"{len(O())} quantities")
json.dumps(O(), ensure_ascii=False)
import tempfile

path = os.path.join(tempfile.mkdtemp(prefix="roboaide_timeline_"), "timeline_test.json")
w.timeline.save(path)
tv_on_t = next(e[0] for e in w.timeline.events if e[1] == "image:tv_screen" and e[2] == "news")
va, vb, vc = visual_state_at(path, tv_on_t - 0.01), visual_state_at(path, tv_on_t + 0.01), visual_state_at(path, d.time)
ch = Timeline.load(path).changes(tv_on_t - 0.01, tv_on_t + 0.01)
C.ok("timeline: changes(t0, t1) gives the changes in that interval", ("image:tv_screen", "news") in [(k, v) for _, k, v in ch] and all(tv_on_t - 0.01 < t <= tv_on_t + 0.01 for t, _, _ in ch), len(ch))
C.ok("timeline: saved as JSON and read back, the state at each moment is correct", va["image:tv_screen"] == "off" and vb["image:tv_screen"] == "news" and
     json.dumps(vc, sort_keys=True, ensure_ascii=False) == json.dumps(w.visual_state, sort_keys=True, ensure_ascii=False), f"{len(w.timeline.events)} changes, {len(vc)} keys")

# ---------------- snapshot/restore ----------------
w = fresh()
m, d = w.model, w.data
w.advance(100)
SEQ = [("rocker", 0.09, 20, 100), ("tv_power", 4, 150, 200), ("tv_ch_up", 4, 300, 350), ("ac_power", 4, 400, 450), ("ac_temp_down", 4, 500, 900), ("call_btn", 4, 600, 650),
       ("hs_backrest_up", 4, 200, 1200), ("lamp_btn", 4, 700, 750), ("thermo_btn", 4, 800, 850), ("panel_cancel", 4, 1000, 1050), ("valve", 0.5, 300, 900), ("curtain", 12, 100, 700)]


def script(k):
    for name, f, a, b in SEQ:
        d.qfrc_applied[dof(m, name)] = f if a <= k < b else 0.0


for k in range(320):
    script(k); w.advance(1)
obs_same, qpos_same, back_same = roundtrip(w, lambda k: script(k + 320), 1500)
o = w.observables()
C.ok("replay: the events in the script actually happened", o["tv.on"] and o["tv.channel"] == 2 and o["ac.setpoint_c"] < 26 and o["call.cancel_count"] == 1 and o["handset.positions"]["backrest"] > 0.05
     and o["thermometer.reading_count"] == 1 and o["bedlamp.on"] and o["curtain.open_frac"] > 0.5,
     dict(ch=o["tv.channel"], set=o["ac.setpoint_c"], backrest=round(o["handset.positions"]["backrest"], 3)))
C.ok("replay: after restore, identical to the snapshot moment", back_same)
C.ok("replay: snapshot -> 1500 steps -> restore -> 1500 steps, public state and visual timeline bit-identical", obs_same)
C.ok("replay: qpos bit-identical", qpos_same)
C.done()

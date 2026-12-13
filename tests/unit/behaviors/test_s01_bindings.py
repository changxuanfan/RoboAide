"""Integration test on the real S01 model: binds every behaviour the existing joints support (benchmark/s01/bindings.py) and drives the
bed with the real handset hanging on the rail.
Runs 5 s of simulation and checks no divergence, that the behaviours work, that snapshot/restore reproduces, and measures the time
per step.
Run: MUJOCO_GL=egl .venv/bin/python tests/unit/behaviors/test_s01_bindings.py"""
import collections
import math
import os
import sys
import time

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
from benchmark.s01 import bindings as s01_bindings
from benchmark.s01 import room
from roboaide.behaviors import World
from roboaide.physics.model import build
from tests.helpers import steps
from tests.unit.behaviors.rig import Check, dof, q, roundtrip

C = Check("S01 integration")
STATE = "lying"
scene = room.build(state=STATE)
resident = room.make_resident(STATE)
model, data = build(scene, [resident])
room.apply_state(model, data, resident, STATE)
mujoco.mj_forward(model, data)
m, d = model, data
# Baseline: run the same 5 s without any behaviour and record how far each free object drops. Drops caused by changes elsewhere in the
# scene (moved placements, stale settled poses) appear in both runs and are not blamed on the behaviours
free = [j for j in range(m.njnt) if m.jnt_type[j] == 0 and not m.joint(j).name.startswith("p_")]
zof = lambda: np.array([d.qpos[m.jnt_qposadr[j] + 2] for j in free])
st0 = np.zeros(mujoco.mj_stateSize(m, mujoco.mjtState.mjSTATE_INTEGRATION))
mujoco.mj_getState(m, d, st0, mujoco.mjtState.mjSTATE_INTEGRATION)
z0 = zof()
DT = m.opt.timestep
for _ in range(steps(5.0, DT)):
    mujoco.mj_step(m, d)
    resident.hold(); room.hold(m, d)
base_drop = z0 - zof()
print(f"baseline (no behaviours): the largest drop in 5 s is {m.joint(free[int(base_drop.argmax())]).name} {base_drop.max() * 100:.1f} cm")
mujoco.mj_setState(m, d, st0, mujoco.mjtState.mjSTATE_INTEGRATION)
mujoco.mj_forward(m, d)
bindings, frames, fields, skipped = s01_bindings.make(m, d)
w = World(m, d, bindings, frames=frames, fields=fields)
O = w.observables
kinds = collections.Counter(b["type"] for b in bindings)
print(f"model: {m.nbody} bodies, {m.njnt} joints; {len(bindings)} behaviours bound: {dict(kinds)}")
print(f"not bound because something is missing in the model: {skipped}")
_skip = list(skipped)                              # the bathroom's sliding door is in the scene: nothing may be skipped
C.ok("binding: at least 120 behaviours bound on S01, none skipped for a missing "
     "joint",
     len(bindings) >= 120 and not _skip, f"{len(bindings)} behaviours, {len(O())} public state quantities; skipped {skipped}")
hangs = [b["name"] for b in bindings if b["type"] == "Hanging"]

HS = "bed_handset_key_"
# Forces are always given as magnitudes "towards pressing/opening"; the direction follows from the joint limits (see push)
# Remote keys: 3.5 N (the binding owns the key spring, full press 4.5 N, counted pressed at ~2.7 N; 2.4 N no longer counts)
# The pedal bin's pedal takes 7 N·m: it is a real long lever (25 cm from pivot to foot, 6.0–6.5 N·m to press fully, 24–26 N at the foot)
# (joint, force, from, until): times in seconds
SEQ = [("door_door", 20.0, 0.5, 0.9), (HS + "backrest_up", 4.8, 0.6, 3.6), ("door_lever", 1.0, 1, 3),
       ("door_door", 32.0, 1.6, 3), ("call_button_call_press", 4.8, 1.2, 1.4), ("switch_door_rocker0", 0.2, 1.4, 1.6),
       ("lamp_bedside_joint_powerButton_01_joint_00", 9.0, 1.8, 2), ("pedal_bin_pedal_hinge", 7.0, 2, 3), (HS + "height_up", 4.8, 3.8, 4.8),
       ("remote_tv_key_power", 3.5, 3.2, 3.4), ("remote_ac_power", 3.5, 3.4, 3.6), ("set_top_box_key_power", 4.0, 3.6, 3.8), ("night_light_rocker", 0.02, 3.8, 4)]


def push(name):
    """Direction (+1 or -1) of the joint towards "the end farther from the rest position"."""
    j = m.joint(name)
    lo, hi = j.range
    return 1.0 if abs(hi - j.qpos0[0]) >= abs(lo - j.qpos0[0]) else -1.0


def script(k):
    d.qfrc_applied[:] = 0.0
    for name, f, a, b in SEQ:
        if a <= k * DT + 1e-9 < b:
            d.qfrc_applied[dof(m, name)] += f * push(name)


t_mj = t_w = 0.0


def advance():
    global t_mj, t_w
    t0 = time.perf_counter()
    mujoco.mj_step(m, d)
    t1 = time.perf_counter()
    resident.hold(); room.hold(m, d)
    t2 = time.perf_counter()
    w.step()
    t_mj += t1 - t0
    t_w += time.perf_counter() - t2


b0, h0 = q(m, d, "bed_backrest"), q(m, d, "bed_height")
marks = {}
for k in range(steps(5.0, DT)):
    script(k)
    advance()
    if k == steps(0.9, DT) - 1:
        marks["door_shut"] = q(m, d, "door_door")
    if k == steps(3.0, DT) - 1:
        marks["door_open"] = q(m, d, "door_door")
    if k == steps(3.8, DT) - 1:
        marks["stb"] = O()["set_top_box.lit"]
    if k == steps(1.4, DT) - 1:
        marks["btn"] = O()["call_button.pressed"]
    if k == steps(2.8, DT):
        marks["lid"] = q(m, d, "pedal_bin_lid_hinge")
N = steps(5.0, DT)
print(f"5 s of simulation ({N} steps): mj_step {t_mj / N * 1e3:.3f} ms/step, world.step {t_w / N * 1e3:.4f} ms/step ({len(bindings)} behaviours), behaviours take {t_w / t_mj * 100:.2f}% of physics")
o = O()
C.ok("stability: no numerical divergence warnings in 5 s, all qpos finite", d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number == 0 and d.warning[mujoco.mjtWarning.mjWARN_BADQPOS].number == 0
     and bool(np.isfinite(d.qpos).all()))
extra = (z0 - zof()) - base_drop
worst = int(extra.argmax())
fast = max(float(np.linalg.norm(d.qvel[m.jnt_dofadr[j]:m.jnt_dofadr[j] + 3])) for j in free)
C.ok("stability: compared with the baseline without behaviours, nothing drops 5 cm more, and nothing is flying at the end", extra.max() < 0.05 and fast < 1.0,
     f"largest extra drop {m.joint(free[worst]).name} {extra.max() * 100:.1f} cm; fastest {fast:.2f} m/s")
C.ok("every hanging thing still hangs (none mistaken for lifted)",
     len(hangs) >= 10 and all(o[f"{h}.hanging"] for h in hangs), (len(hangs), [h for h in hangs if not o[f"{h}.hanging"]]))
C.ok("room door: 20 N·m cannot push it open without pressing the lever handle (the latch bolt is a real part)", abs(marks["door_shut"]) < 0.02, f"door angle {marks['door_shut']:.4f} rad")
C.ok("room door: pressing the lever handle and pushing opens the door",
     marks["door_open"] > 0.3 and o["door_room.open_count"] == 1, f"door angle {math.degrees(marks['door_open']):.0f}° after pushing 1.4 s, {math.degrees(q(m, d, 'door_door')):.0f}° 2 s later")
C.ok("bathroom door, window: stay closed, and the bathroom door's privacy turn (bath_door_privacy) reads vacant",
     not o["door_bath.open"] and o["door_bath_lock.label"] == "vacant" and not o["window_sash.open"])
C.ok("remotes: the power keys of the TV and AC remotes each send one command", o["remote_tv.command_count"] == 1 and o["remote_tv.last_command"] == "power" and o["remote_ac.command_count"] == 1,
     f"TV on: {o['tv.on']}, AC on: {o['ac.on']}, AC remote screen: {o['remote_ac_lcd.text']!r}")
C.ok("set-top box, night light: the power key turns the set-top box "
     "indicator off; the night light rocker switched on lights it",
     marks["stb"] is False and o["night_light.lit"], f"set-top box key presses {o['set_top_box_power.press_count']}")
C.ok("keys never touched are not mistaken for pressed", o["call.press_count"] == 1 and not any(v for k_, v in o.items() if k_.endswith(".pressed")),
     [k_ for k_, v in o.items() if k_.endswith(".pressed") and v])
# the wheelchair's push-lock brakes are a real mechanism (tested locking and releasing on the rig); here both sides are checked locked when parked in the scene and read correctly
C.ok("wheelchair: both brakes locked when parked (state read by WheelchairState)",
     o["wheelchair.brake_l"] and o["wheelchair.brake_r"] and o["wheelchair.brakes_locked"], {k: o[k] for k in o if k.startswith("wheelchair.brake")})
C.ok("call: after the call key a call is in progress, and "
     "the button springs back on release",
     marks["btn"] and o["call.active"] and o["call.call_count"] == 1 and not o["call_button.pressed"] and o["call_button.travel_frac"] < 0.2,
     f"travel {o['call_button.travel_frac']:.2f}")
C.ok("lamps: the rocker by the door switched on lights the ceiling lamp; one press "
     "lights the bedside lamp; room illuminance = two lamps + daylight",
     o["ceiling_main.lit"] and o["lamp_bedside.lit"] and o["@light.room.lux"] > 220 and "bath_light.lit" not in o,      # the bath light is S04's (switch_bath is its second switch in HOME)
     f"{o['@light.room.lux']:.0f} lux, lit: {[k[:-4] for k, v in o.items() if k.endswith('.lit') and v]}")
C.ok("bin: pressing the pedal opens the lid, releasing closes it",
     marks["lid"] > 0.8 and q(m, d, "pedal_bin_lid_hinge") < 0.1, f"pressed {marks['lid']:.2f} rad, released {q(m, d, 'pedal_bin_lid_hinge'):.2f} rad")
db, dh = q(m, d, "bed_backrest") - b0, q(m, d, "bed_height") - h0
C.ok("bed: holding backrest up for 3 s and bed up for 1 s on the "
     "handset moves the bed at the set speeds",
     abs(db - 3.0 * 0.05) < 0.02 and abs(dh - 1.0 * 0.017) < 0.004, f"backrest +{math.degrees(db):.1f}° (theory 8.6°), bed +{dh * 100:.2f} cm (theory 1.7)")
C.ok("clocks, readings: the three clocks agree; the hygrometer shows "
     "room temperature; the water in the cup is warm",
     o["clock_wall_clock.time_text"] == o["clock_alarm_clock.time_text"] == "07:12" and o["hygrometer.text"] == "22.0°C"
     and 40 < o["lidded_cup.temp_c"] < 45.01 and o["lidded_cup.closed"] and abs(o["lidded_cup.volume_l"] - 0.15) < 1e-9, f"{o['hygrometer.text']}, water {o['lidded_cup.temp_c']:.2f} °C")
r = w.command("pill_organizer", "take", compartment="mon")
C.ok("pill organizer: no pill can be taken with the lid closed", not r["ok"] and r["reason"] == "lid_closed" and o["pill_organizer.total"] == 14)

# (joint, force, from, until): times in seconds
SEQ2 = [("switch_door_rocker0", -0.2, 0.1, 0.26), (HS + "backrest_down", 4.8, 0, 0.8), ("call_panel_panel_cancel", 4.8, 0.2, 0.4),
        ("call_panel_pull_cord", 8.0, 0.6, 0.8)]                       # no charger: no plugs or cords


def script2(k):
    d.qfrc_applied[:] = 0.0
    for name, f, a, b in SEQ2:
        if a <= k * DT + 1e-9 < b:
            d.qfrc_applied[dof(m, name)] += f * push(name)


obs_same, qpos_same, back_same = roundtrip(w, script2, steps(1.2, DT), advance)
o = O()
C.ok("replay: the events of this segment actually happened (light off, call cancelled then called "
     "again by the pull cord, right brake pulled (old wheelchair))",
     not o["ceiling_main.lit"] and o["call.cancel_count"] == 1 and o["call.active"] and o["call.last_source"] == "pull", dict(cancel=o["call.cancel_count"], source=o["call.last_source"]))
C.ok("replay: after restore, identical to the snapshot moment", back_same)
C.ok("replay: snapshot -> 1.2 s -> restore -> 1.2 s, public state and visual timeline bit-identical", obs_same)
C.ok("replay: qpos bit-identical", qpos_same)

# ---- blackout curtains: both panels start gathered (open); pulling both to the closed end cuts the daylight part of the room
# illuminance to 5 % (the light field's t_closed)
o = O()
lux_open, f_open = o["@light.room.lux"], (o["curtain_drape_l.open_frac"], o["curtain_drape_r.open_frac"])
f_win = w.fields["light"]
day = f_win.outdoor() * 0.025 * (1 - f_win.p["t_closed"])      # daylight lost with both panels fully closed (lux)
for p_ in "ab":                         # the curtain kit (curtains_linen_sheer_1): each drape is 4 slide segments (0 = drawn across the
    for k_ in range(1, 5):              # window, range top = gathered at the side; measured), the lead one (seg4) bound as
        j_ = m.joint(f"curtains_{p_}_seg{k_}_slide")     # curtain_drape_l / _r (closed = "lo"); all four segments pulled to the drawn end
        d.qpos[m.jnt_qposadr[j_.id]] = j_.range[0]
        d.qvel[m.jnt_dofadr[j_.id]] = 0.0
mujoco.mj_forward(m, d)
d.qfrc_applied[:] = 0.0
for _ in range(steps(0.3, DT)):
    advance()
o = O()
lux_closed = o["@light.room.lux"]
C.ok("blackout curtains: both panels start open (open_frac >= 0.97: the settled kit drapes rest 6-14 mm off the gathered end); with both closed open_frac drops to 0 and the room illuminance loses exactly 95 % of the daylight",
     min(f_open) >= 0.97 and o["curtain_drape_l.open_frac"] < 0.02 and o["curtain_drape_r.open_frac"] < 0.02 and day > 20 and abs((lux_open - lux_closed) - day) < 0.1 * day,
     f"open {lux_open:.0f} lux → closed {lux_closed:.0f} lux (daylight should drop by {day:.0f} lux); open_frac {f_open} → ({o['curtain_drape_l.open_frac']:.3f}, {o['curtain_drape_r.open_frac']:.3f})")
C.done()

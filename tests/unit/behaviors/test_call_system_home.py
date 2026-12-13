"""Home-wide call system (functional plan step 3): bindings_call_system finds every call panel, pendant and pull cord in the model and
binds one CallSystem over them; a new call lights every panel's indicator and emits a "call" sound event from the key that raised it.
Run: MUJOCO_GL=egl .venv/bin/python tests/unit/behaviors/test_call_system_home.py"""
import os
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
from roboaide.behaviors import World
from roboaide.behaviors.devices import bindings_call_system
from tests.helpers import steps
from tests.unit.behaviors.rig import Check, build, push

C = Check("home-wide call system")


def key(name, x, y, travel=0.003):                # a sprung key like the assets' (return spring in the joint itself)
    return (f'<body name="{name}" pos="{x} {y} 1"><joint name="{name}" type="slide" axis="1 0 0" range="0 {travel}" stiffness="800" damping="4"/>'
            f'<geom class="nc" type="box" size=".005 .01 .01" mass="0.004"/></body>')


XML = "".join([key("s02_call_panel_panel_call", 0, 0), key("s02_call_panel_panel_cancel", 0, .1, .002), key("s02_call_panel_pull_cord", 0, .2, .012),
               key("s03_call_panel_panel_call", 1, 0), key("s03_call_panel_panel_cancel", 1, .1, .002),
               key("pendant_call_press", 2, 0), key("cord_wc_pull", 3, 0, .012), key("shop_call_panel_panel_call", 4, 0)])
m, d = build(XML)
BL = bindings_call_system(m, cords=("cord_wc",), indicators=["corridor_door_light"], exclude=("shop_call_panel",))
B = [b for b, _ in BL]
cs = next(b for b in B if b["type"] == "CallSystem")
C.ok("found every key: 2 panels (call, cancel, pull cord), the pendant, the S04 cord; the excluded row is left out",
     sorted(cs["bind"]["call"]) == ["cord_wc/pull", "pendant/call_press", "s02_call_panel/panel_call", "s02_call_panel/pull_cord", "s03_call_panel/panel_call"]
     and sorted(cs["bind"]["cancel"]) == ["s02_call_panel/panel_cancel", "s03_call_panel/panel_cancel"]
     and cs["name"] == "call" and len([b for b in B if b["type"] == "SpringReturnButton"]) == 7, cs["bind"])
C.ok("indicators: each panel's LED plus the extra ones", cs["bind"]["indicators"] == ["s02_call_panel_led_call", "s03_call_panel_led_call", "corridor_door_light"])
w = World(m, d, B)
O, snd = w.observables, w.fields["sound"]
w.advance(steps(0.2, w.dt))
C.ok("at rest: no call, indicators off, silent", not O()["call.active"] and w.visual_state["emission:s03_call_panel_led_call"][0] == 0.0 and snd.events() == [])

push(w, "s02_call_panel_panel_call", 6.0, 0.1)
w.advance(steps(0.2, w.dt))
ev = snd.events(kind="call")
C.ok("S02 panel key: a call, every indicator lit (S03's panel too), one call tone from that key",
     O()["call.active"] and O()["call.last_source"] == "s02_call_panel/panel_call" and w.visual_state["emission:s03_call_panel_led_call"][0] == 1.0
     and w.visual_state["emission:corridor_door_light"][0] == 1.0 and len(ev) == 1 and ev[0]["source"] == "s02_call_panel/panel_call"
     and ev[0]["loudness_db"] == 70.0, ev)
push(w, "pendant_call_press", 6.0, 0.1)
w.advance(steps(0.2, w.dt))
C.ok("the pendant during the call: a repeat (press counted, no second call, no second tone)", O()["call.press_count"] == 2 and O()["call.call_count"] == 1
     and len(snd.events(kind="call")) == 1)
push(w, "s03_call_panel_panel_cancel", 6.0, 0.1)
w.advance(steps(0.2, w.dt))
C.ok("cancel at the S03 panel ends it: indicators off, no cancel tone by default", not O()["call.active"] and O()["call.cancel_count"] == 1
     and w.visual_state["emission:s02_call_panel_led_call"][0] == 0.0 and len(snd.events()) == 1)
push(w, "cord_wc_pull", 30.0, 0.1)
w.advance(steps(0.2, w.dt))
C.ok("the S04 pull cord raises a new call with its own tone", O()["call.active"] and O()["call.call_count"] == 2 and snd.any_sound(kind="call", source="cord_wc/pull"))
push(w, "shop_call_panel_panel_call", 6.0, 0.1)
w.advance(steps(0.2, w.dt))
C.ok("the excluded panel's key does nothing", O()["call.press_count"] == 3)
C.ok("nothing found: no bindings", bindings_call_system(build(key("lamp_switch", 0, 0))[0]) == [])
C.done()

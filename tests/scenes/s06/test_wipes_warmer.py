"""S06 wipes-warmer prototype (task card wipes-warmer; function spec wipes_warmer.lid_hinge, power_switch, warm_led, count)."""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
from benchmark.s06.devices import wipes_warmer as ww
from tests.scenes.s06.devkit import Bench
from tests.unit.behaviors.rig import Check

C = Check("S06 wipes-warmer prototype")


def bench(tau_s=None, stack_at=(0.4, 0.0, 0.03)):
    specs, frames = ww.bindings("ww", stacks=["stack"])
    if tau_s:
        specs[-1]["params"] = dict(tau_s=tau_s)
    w, a, c = ww.parts("ww")
    b = Bench(w + ww.stack_xml("stack", stack_at), specs, frames, asset=a, contact=c)
    b.run(0.3)
    return b


def power(b, on):
    b.joint_force = {"ww_power": 0.04 if on else -0.04}
    b.run(0.3)
    b.joint_force = {}
    b.run(0.3)


b = bench()
C.ok("starts shut, off, empty", b.obs("ww.lid_shut") and not b.obs("ww.power_on") and not b.obs("ww.loaded") and b.obs("ww.count") == 0)
b.turn("ww_lid", math.radians(100), "ww_lid_body", tmax=0.2)
b.run(1.0)
C.ok("lid opens and stays open (>= 90 deg)", math.degrees(b.j("ww_lid")) >= 90, f"{math.degrees(b.j('ww_lid')):.1f} deg")
b.teleport("stack", (0.0, 0.0, 0.08))
b.run(1.0)
C.ok("a refill stack dropped into the tray: loaded, 60 wipes", b.obs("ww.loaded") and b.obs("ww.count") == 60)
b.turn("ww_lid", 0.0, "ww_lid_body", tmax=0.2)
b.run(0.5)
C.ok("lid shuts over the stack and reads shut", b.obs("ww.lid_shut"), f"{math.degrees(b.j('ww_lid')):.2f} deg")
power(b, True)
C.ok("rocker pushed: snaps on, powered, LED on", b.obs("ww.power_on") and math.degrees(b.j("ww_power")) > 10, f"{math.degrees(b.j('ww_power')):.1f} deg")
t0, T0 = b.d.time, b.obs("ww.wipes_temp_c")
b.run(300.0)
T = b.obs("ww.wipes_temp_c")
model = 40.0 + (T0 - 40.0) * math.exp(-(b.d.time - t0) / 900.0)
C.ok("after 5 min the wipes follow the warming model within 0.5 K (to warm, 35 C, the model needs about 19 min)", abs(T - model) < 0.5,
     f"{T:.2f} C, model {model:.2f} C")

b = bench(tau_s=60.0, stack_at=(0.0, 0.0, 0.08))
power(b, True)
b.run(240.0)
C.ok("(fast time constant for the logic) loaded, shut and on: warm", b.obs("ww.warm"), f"{b.obs('ww.wipes_temp_c'):.1f} C")
b.turn("ww_lid", math.radians(100), "ww_lid_body", tmax=0.2)
b.run(240.0)
C.ok("lid left open: wipes cool, not warm", not b.obs("ww.warm") and b.obs("ww.wipes_temp_c") < 35.0, f"{b.obs('ww.wipes_temp_c'):.1f} C")

# ---- failure cases
b = bench()
power(b, True)
b.run(20.0)
C.ok("negative: switched on with no stack: dry heater reported (dry_on_s counts), count 0", b.obs("ww.dry_on_s") >= 15 and b.obs("ww.count") == 0,
     f"{b.obs('ww.dry_on_s'):.1f} s")
b = bench(stack_at=(0.0, 0.0, 0.08))
b.w.fields["power"].set_on("mains", False)
power(b, True)
b.run(60.0)
C.ok("battery powered: with the mains off the rocker still powers it and it warms", b.obs("ww.power_on") and b.obs("ww.wipes_temp_c") > 22.5,
     f"{b.obs('ww.wipes_temp_c'):.2f} C")
b = bench(stack_at=(0.3, 0.0, 0.03))
power(b, True)
b.run(5.0)
C.ok("negative: a stack lying beside the warmer is not counted", b.obs("ww.count") == 0 and not b.obs("ww.loaded"))
print(f"{'ok' if C.fail == 0 else 'FAILED'}: {C.fail} failed")
sys.exit(1 if C.fail else 0)

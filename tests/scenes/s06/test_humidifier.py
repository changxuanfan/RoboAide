"""S06 humidifier prototype (task cards humidifier-refill, humidifier-away-from-crib, room-temperature, sick-day-setup,
power-cut-reset; function spec humidifier.tank_removable, level, knob, mist_state, nozzle_hinge, pose)."""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
from benchmark.s06.devices import humidifier as hu
from tests.scenes.s06.devkit import Bench
from tests.unit.behaviors.rig import Check

C = Check("S06 humidifier prototype")
CRIB = (1.0, 0.0)


def bench():
    specs, frames = hu.bindings("hum", target=CRIB)
    w, a, c = hu.parts("hum")
    b = Bench(w, specs, frames, asset=a, contact=c)
    b.run(0.5)
    return b


def knob(b, idx):
    tgt = math.radians([0, 90, 180][idx])
    b.joint_force = {"hum_knob": 0.08 if tgt > b.j("hum_knob") else -0.08}
    def each(bb):
        if abs(bb.j("hum_knob") - tgt) < math.radians(15):
            bb.joint_force = {}
    b.run(0.8, each)
    b.joint_force = {}
    b.run(0.4)


def tank_out(b):
    b.teleport("hum_tank", (0.35, 0.0, 0.001 - hu.BASE_H))    # standing on the floor beside the base
    b.run(1.0)


def tank_in(b):
    b.teleport("hum_tank", (0.0, 0.0, 0.004))                  # published tank: its origin is the unit origin when seated
    b.run(1.5)


b = bench()
C.ok("starts off, tank seated and empty: low-water warning", b.obs("hum.mode") == "off" and b.obs("hum.tank_seated") and b.obs("hum.low_water"))
knob(b, 1)
C.ok("negative: knob to low with an empty tank: no mist, warning stays", b.obs("hum.mode") == "low" and not b.obs("hum.misting") and b.obs("hum.low_water"))
tank_out(b)
C.ok("tank lifted off: not seated", not b.obs("hum.tank_seated"))
b.w.command("hum_tank", "fill", liters=2.0, temp_c=20.0)
b.run(0.5)
C.ok("tank filled to 2.0 L off the base (no mist: not seated)", abs(b.obs("hum.water_l") - 2.0) < 0.01 and not b.obs("hum.misting"))
tank_in(b)
C.ok("tank set back on the base: seated, misting at low", b.obs("hum.tank_seated") and b.obs("hum.misting"))
v0, t0, rh0 = b.obs("hum.water_l"), b.d.time, b.obs("hum.room_rh_pct")
b.run(300.0)
drh = b.obs("hum.room_rh_pct") - rh0
# low mist into 40.8 m3 at 22 C: +25 %/h at first (0.20 L/h / 7.9 g per % RH), the loss term small near base -> about +2.0 % in 300 s
C.ok("room humidity rises while misting (low, 300 s: +1.5 .. +2.2 %); the thermo-hygrometer reading pairs it with the air temperature",
     1.5 <= drh <= 2.2 and abs(b.obs("hum.room_air")[1] - b.obs("hum.room_rh_pct")) < 1e-9 and 15 < b.obs("hum.room_air")[0] < 30,
     f"{rh0:.1f} -> {b.obs('hum.room_rh_pct'):.2f} %")
used = v0 - b.obs("hum.water_l")
rate = used / (b.d.time - t0) * 3600
C.ok("low uses 0.20 L/h (+-10 %)", abs(rate - 0.20) <= 0.02, f"{rate:.3f} L/h")
knob(b, 2)
v0, t0 = b.obs("hum.water_l"), b.d.time
b.run(300.0)
rate = (v0 - b.obs("hum.water_l")) / (b.d.time - t0) * 3600
C.ok("high uses 0.35 L/h (+-10 %)", abs(rate - 0.35) <= 0.035, f"{rate:.3f} L/h")
tank_out(b)
C.ok("negative: tank taken off while on: mist stops", not b.obs("hum.misting"))
tank_in(b)
b.w.fields["power"].set_on("mains", False)
b.run(1.0)
C.ok("battery powered: a mains power cut does not stop the mist", b.obs("hum.misting"))
b.w.fields["power"].set_on("mains", True)
b.run(1.0)

# ---- nozzle: turned by hand, stays, reports its angle to the crib
b.turn("hum_nozzle", b.j("hum_nozzle") + math.radians(90), "hum_nozzle_body", gain=0.4, tmax=0.06, damp=0.01, seconds=4.0)
b.run(1.0)
h0, a0 = b.obs("hum.nozzle_heading_deg"), b.obs("hum.nozzle_to_target_deg")
C.ok("nozzle turned a quarter turn to face the crib: angle to the crib about 0 (blowing at it)", a0 <= 12, f"{a0:.0f} deg")
b.turn("hum_nozzle", b.j("hum_nozzle") + math.radians(180), "hum_nozzle_body", gain=0.4, tmax=0.06, damp=0.01, seconds=4.0)
b.run(2.0)
h1, a1 = b.obs("hum.nozzle_heading_deg"), b.obs("hum.nozzle_to_target_deg")
d = (h1 - h0 + 540) % 360 - 180
C.ok("nozzle turned half a turn by hand stays there (friction), heading changes by about 180 deg", abs(abs(d) - 180) <= 10, f"{h0:.0f} -> {h1:.0f} deg")
C.ok("turned away: angle to the crib about 180 (the humidifier-away-from-crib condition)", a1 >= 168, f"{a0:.0f} -> {a1:.0f} deg")
C.ok("the distance to the crib is reported", abs(b.obs("hum.distance_to_target_m") - 1.0) < 0.02, f"{b.obs('hum.distance_to_target_m'):.3f} m")
print(f"{'ok' if C.fail == 0 else 'FAILED'}: {C.fail} failed")
sys.exit(1 if C.fail else 0)

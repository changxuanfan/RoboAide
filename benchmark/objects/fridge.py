"""Integrated fridge-freezer electronics: seal state of every door and drawer, door-ajar alarm, cabinet temperatures, interior light,
display.

The doors and drawers are real joints; their magnetic gaskets are shared Latch behaviours (magnet_torque), which hold them shut once
they are pushed home. This behaviour reads the joints: a compartment is sealed only when its door (or drawer) is within seal_deg /
seal_m of shut. Any compartment unsealed for longer than alarm_s raises the alarm (DOOR on the display) until everything is
sealed again. Temperatures follow a first-order model: warming toward the room while unsealed, pulled back to the set point while
sealed.
"""

import math

from robocare.behaviors.core import Behavior, In, Obs, Out, register


@register
class FridgeFreezer(Behavior):
    watch = ("doors", "drawers")
    fields = ("sound",)
    thermal_period = 0.1
    contract = (
        "Door joints are hinges whose closed position is the limit nearest qpos0; drawer joints are slides closed at the limit "
        "nearest qpos0. The first `fridge_doors` bound doors belong to the fridge cabinet, every drawer to the freezer."
    )
    inputs = dict(
        doors=In("joint_pos", "fridge door hinges", many=True),
        drawers=In("joint_pos", "freezer drawer slides", many=True),
        t=In("time"),
    )
    outputs = dict(
        light=Out("emission", "interior light (on while a fridge door is open)", required=False),
        display=Out("text", "temperature pair or door alarm", required=False),
    )
    params = dict(
        seal_deg=(1.5, "°", "a door further open than this is not sealed"),
        seal_m=(0.004, "m", "a drawer further out than this is not sealed"),
        alarm_s=(60.0, "s", "unsealed this long sounds the alarm"),
        room_c=(22.0, "°C", "room temperature"),
        fridge_set_c=(4.0, "°C", "fridge set point"),
        freezer_set_c=(-18.0, "°C", "freezer set point"),
        warm_tau_s=(900.0, "s", "time constant of warming toward the room while unsealed (door open)"),
        cool_tau_s=(1800.0, "s", "time constant of cooling back to the set point while sealed"),
    )
    observables = dict(
        doors_open_deg=Obs("list", "°", "opening of each door"),
        drawers_out_m=Obs("list", "m", "travel of each drawer"),
        sealed=Obs("bool", "", "every door and drawer is sealed"),
        fridge_sealed=Obs("bool", "", "fridge doors sealed"),
        freezer_sealed=Obs("bool", "", "freezer drawers sealed"),
        ajar=Obs("bool", "", "something is unsealed but less than 10° / 3 cm open (looks shut, is not)"),
        unsealed_s=Obs("float", "s", "time since something became unsealed"),
        alarm=Obs("bool", "", "door-ajar alarm sounding"),
        alarm_count=Obs("int", "times", "alarms sounded"),
        fridge_c=Obs("float", "°C", "fridge cabinet temperature"),
        freezer_c=Obs("float", "°C", "freezer temperature"),
        light=Obs("bool", "", "interior light on"),
        display=Obs("str", "", "display text: fridge / freezer temperatures, or the alarm"),
    )

    def setup(self, info):
        def closed_of(j):
            lo, hi = j["range"]
            return (lo, 1.0) if abs(j["qpos0"] - lo) <= abs(j["qpos0"] - hi) else (hi, -1.0)

        self.dref = [closed_of(j) for j in info["doors"]]
        self.wref = [closed_of(j) for j in info["drawers"]]
        p = self.p
        self.s.update(
            doors_open_deg=[0.0] * len(self.dref),
            drawers_out_m=[0.0] * len(self.wref),
            sealed=True,
            fridge_sealed=True,
            freezer_sealed=True,
            ajar=False,
            unsealed_s=0.0,
            alarm=False,
            alarm_count=0,
            fridge_c=p["fridge_set_c"],
            freezer_c=p["freezer_set_c"],
            light=False,
            display=self._text(p["fridge_set_c"], p["freezer_set_c"], False),
        )

    @staticmethod
    def _text(fc, zc, alarm):
        return "DOOR" if alarm else f"{fc:.0f}°  {zc:.0f}°"

    def _temperature(self, temp, target, sealed, dt, ticks):
        # Group identical first-order steps without applying a new door
        # position to the preceding interval.
        p = self.p
        target = target if sealed else p["room_c"]
        tau = p["cool_tau_s"] if sealed else p["warm_tau_s"]
        return target + (temp - target) * (1.0 - dt / tau) ** ticks

    def step(self, inp, dt):
        s, p = self.s, self.p
        dg = [math.degrees((q - c) * sg) for q, (c, sg) in zip(inp["doors"], self.dref)]
        dm = [(q - c) * sg for q, (c, sg) in zip(inp["drawers"], self.wref)]
        # Restore invalidates subscriptions. Rechecking the same inputs between
        # thermal samples must preserve the original deadline and public values.
        due = s.get("_wake_at")
        if (
            "_sampled" in s
            and (due is None or inp["t"] + 1e-9 < due)
            and dg == s["doors_open_deg"]
            and dm == s["drawers_out_m"]
        ):
            return None
        f_ok = all(a <= p["seal_deg"] for a in dg)
        z_ok = all(x <= p["seal_m"] for x in dm)
        sealed = f_ok and z_ok
        ajar = (not sealed) and all(a < 10.0 for a in dg) and all(x < 0.03 for x in dm)
        now = inp["t"]
        elapsed = max(1, round((now - s.get("_sampled", now)) / dt))
        s["_sampled"] = now
        if sealed:
            s.pop("_alarm_at", None)
            s["unsealed_s"] = 0.0
        else:
            deadline = s.setdefault("_alarm_at", now - dt + p["alarm_s"])
            s["unsealed_s"] = max(0.0, now - deadline + p["alarm_s"])
        alarm = not sealed and now + 1e-9 >= s["_alarm_at"]
        if alarm and not s["alarm"]:
            s["alarm_count"] += 1
            self.f["sound"].emit(self.name, "door_alarm", time=now)

        def advance(value, target, previous, current):
            if previous != current and elapsed > 1:
                value = self._temperature(value, target, previous, dt, elapsed - 1)
            ticks = elapsed if previous == current else 1
            return self._temperature(value, target, current, dt, ticks)

        fc = advance(s["fridge_c"], p["fridge_set_c"], s["fridge_sealed"], f_ok)
        zc = advance(s["freezer_c"], p["freezer_set_c"], s["freezer_sealed"], z_ok)
        # Stable closed cabinets need only a door event. A pending alarm has
        # priority over the slower thermal refresh.
        cooling = fc != p["fridge_set_c"] or zc != p["freezer_set_c"]
        due = now + self.thermal_period if not sealed or cooling else None
        if not sealed and not alarm:
            due = min(due, s["_alarm_at"])
        s["_wake_at"] = due
        light = any(a > p["seal_deg"] for a in dg)
        s.update(
            doors_open_deg=dg,
            drawers_out_m=dm,
            sealed=sealed,
            fridge_sealed=f_ok,
            freezer_sealed=z_ok,
            ajar=ajar,
            alarm=alarm,
            fridge_c=fc,
            freezer_c=zc,
            light=light,
            display=self._text(fc, zc, alarm),
        )
        return dict(light=[1.0, 0.97, 0.92, 1.0] if light else 0.0, display=s["display"])


def drawers(name, stem=None):
    """Magnetic gaskets hold the three freezer drawers shut at 25 N."""
    rows = []
    for i in (1, 2, 3):
        joint = f"{name}_drawer_{i}"
        rows.append(
            dict(
                name=f"{stem or name}_gasket_{i}",
                type="Latch",
                bind=dict(door=joint, door_spring=joint),
                params=dict(magnet_torque=25.0, magnet_range=0.004),
            )
        )
    return rows

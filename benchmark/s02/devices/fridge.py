"""Integrated fridge-freezer electronics: seal state of every door and drawer, door-ajar alarm, cabinet temperatures, interior light,
display.

The doors and drawers are real joints; their magnetic gaskets are shared Latch behaviours (magnet_torque), which hold them shut once
they are pushed home. This behaviour reads the joints: a compartment is sealed only when its door (or drawer) is within seal_deg /
seal_m of shut. Any compartment unsealed for longer than alarm_s raises the alarm (DOOR on the display) until everything is
sealed again. Temperatures follow a first-order model: warming toward the room while unsealed, pulled back to the set point while
sealed.
"""
import math

from roboaide.behaviors.core import Behavior, In, Obs, Out, register


@register
class FridgeFreezer(Behavior):
    fields = ("sound",)
    contract = ("Door joints are hinges whose closed position is the limit nearest qpos0; drawer joints are slides closed at the limit "
                "nearest qpos0. The first `fridge_doors` bound doors belong to the fridge cabinet, every drawer to the freezer.")
    inputs = dict(doors=In("joint_pos", "fridge door hinges", many=True), drawers=In("joint_pos", "freezer drawer slides", many=True), t=In("time"))
    outputs = dict(light=Out("emission", "interior light (on while a fridge door is open)", required=False),
                   display=Out("text", "temperature pair or door alarm", required=False))
    params = dict(seal_deg=(1.5, "°", "a door further open than this is not sealed"), seal_m=(0.004, "m", "a drawer further out than this is not sealed"),
                  alarm_s=(60.0, "s", "unsealed this long sounds the alarm"), room_c=(22.0, "°C", "room temperature"),
                  fridge_set_c=(4.0, "°C", "fridge set point"), freezer_set_c=(-18.0, "°C", "freezer set point"),
                  warm_tau_s=(900.0, "s", "time constant of warming toward the room while unsealed (door open)"),
                  cool_tau_s=(1800.0, "s", "time constant of cooling back to the set point while sealed"))
    observables = dict(doors_open_deg=Obs("list", "°", "opening of each door"), drawers_out_m=Obs("list", "m", "travel of each drawer"),
                       sealed=Obs("bool", "", "every door and drawer is sealed"), fridge_sealed=Obs("bool", "", "fridge doors sealed"),
                       freezer_sealed=Obs("bool", "", "freezer drawers sealed"), ajar=Obs("bool", "", "something is unsealed but less than 10° / 3 cm open (looks shut, is not)"),
                       unsealed_s=Obs("float", "s", "time since something became unsealed"), alarm=Obs("bool", "", "door-ajar alarm sounding"),
                       alarm_count=Obs("int", "times", "alarms sounded"), fridge_c=Obs("float", "°C", "fridge cabinet temperature"),
                       freezer_c=Obs("float", "°C", "freezer temperature"), light=Obs("bool", "", "interior light on"),
                       display=Obs("str", "", "display text: fridge / freezer temperatures, or the alarm"))

    def setup(self, info):
        def closed_of(j):
            lo, hi = j["range"]
            return (lo, 1.0) if abs(j["qpos0"] - lo) <= abs(j["qpos0"] - hi) else (hi, -1.0)
        self.dref = [closed_of(j) for j in info["doors"]]
        self.wref = [closed_of(j) for j in info["drawers"]]
        p = self.p
        self.s.update(doors_open_deg=[0.0] * len(self.dref), drawers_out_m=[0.0] * len(self.wref), sealed=True, fridge_sealed=True,
                      freezer_sealed=True, ajar=False, unsealed_s=0.0, alarm=False, alarm_count=0, fridge_c=p["fridge_set_c"],
                      freezer_c=p["freezer_set_c"], light=False, display=self._text(p["fridge_set_c"], p["freezer_set_c"], False))

    @staticmethod
    def _text(fc, zc, alarm):
        return "DOOR" if alarm else f"{fc:.0f}°  {zc:.0f}°"

    def step(self, inp, dt):
        s, p = self.s, self.p
        dg = [math.degrees((q - c) * sg) for q, (c, sg) in zip(inp["doors"], self.dref)]
        dm = [(q - c) * sg for q, (c, sg) in zip(inp["drawers"], self.wref)]
        f_ok = all(a <= p["seal_deg"] for a in dg)
        z_ok = all(x <= p["seal_m"] for x in dm)
        sealed = f_ok and z_ok
        ajar = (not sealed) and all(a < 10.0 for a in dg) and all(x < 0.03 for x in dm)
        s["unsealed_s"] = 0.0 if sealed else s["unsealed_s"] + dt
        alarm = s["unsealed_s"] >= p["alarm_s"]
        if alarm and not s["alarm"]:
            s["alarm_count"] += 1
            self.f["sound"].emit(self.name, "door_alarm", time=inp["t"])
        fc, zc = s["fridge_c"], s["freezer_c"]
        fc += (dt / p["warm_tau_s"]) * (p["room_c"] - fc) if not f_ok else (dt / p["cool_tau_s"]) * (p["fridge_set_c"] - fc)
        zc += (dt / p["warm_tau_s"]) * (p["room_c"] - zc) if not z_ok else (dt / p["cool_tau_s"]) * (p["freezer_set_c"] - zc)
        light = any(a > p["seal_deg"] for a in dg)
        s.update(doors_open_deg=dg, drawers_out_m=dm, sealed=sealed, fridge_sealed=f_ok, freezer_sealed=z_ok, ajar=ajar, alarm=alarm,
                 fridge_c=fc, freezer_c=zc, light=light, display=self._text(fc, zc, alarm))
        return dict(light=[1.0, 0.97, 0.92, 1.0] if light else 0.0, display=s["display"])

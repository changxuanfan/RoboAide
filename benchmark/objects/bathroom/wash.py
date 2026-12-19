"""Wash basin of the redesigned room: the terrazzo vanity's basin (S04VanityBasin), metered on the vanity's own section table
(published object.json cavity)."""
import math

import numpy as np

from roboaide.behaviors.core import Behavior, In, Obs, Out, register


@register
class S04VanityBasin(Behavior):
    """The terrazzo vanity's basin with its single-lever tap (the legacy WashBasin metering on the new bowl).

    The tap: lift (0..22 deg) sets the flow, swivel (-55..+55 deg, tip to the user's left = hot) the hot share. The water falls from
    the tap's aerator and lands in whatever container is below (the bowl, or a cup held under it). The bowl keeps its water on the
    vanity's own section table (published object.json cavity: litres against height above the floor, fill mark); the press stopper
    (PushLatch on the same joint) seals at its closed end; open, the drain takes the pressure-loaded annular flow of WashBasin.
    Visual outputs: the bowl's water body (value: level as a fraction of the bowl depth; visible: water in the bowl) and the
    running jet for water_fx (render-only record, as Faucet fx)."""

    watch = ("swivel", "lift", "plug", "mouth", "outlet")
    every_s = 0.01
    fields = ("liquid",)
    contract = ("The vanity asset publishes cavity (heights_m, liters, mark_h_m, floor_z, rim_z, drain) and the frame opening; the tap "
                "asset has hinges swivel and lift and the frame outlet; the stopper is a slide joint, 0 = sealed.")
    inputs = dict(swivel=In("joint_pos", "tap swivel (temperature)"), lift=In("joint_pos", "tap lever lift (flow)"),
                  plug=In("joint_pos", "press stopper slide"), mouth=In("frame_pose", "bowl opening"), outlet=In("frame_pose", "tap aerator"))
    outputs = dict(load=Out("joint_force", "water column load on the sealed stopper", required=False),
                   level=Out("value", "water level as a fraction of the bowl depth (scale of the asset's water body)", required=False),
                   water=Out("visible", "water in the bowl", required=False))
    params = dict(asset=("vanity_terrazzo_accessible", "", "vanity asset whose cavity record is used"),
                  max_rate_lps=(0.12, "L/s", "tap fully open (7.2 L/min with aerator)"), hot_c=(45.0, "°C", "hot supply"),
                  cold_c=(15.0, "°C", "cold supply"), discharge=(0.62, "", "drain discharge coefficient"), open_frac=(0.06, "", "no water below this lift fraction"),
                  fx=(True, "", "publish the running jet for water_fx (pictures only)"), mark_tol_m=(0.002, "m", "at the mark within this"))
    observables = {
        "volume_l": Obs("float", "L", "water in the bowl"), "level_mm": Obs("float", "mm", "water depth above the bowl floor"),
        "at_mark": Obs("bool", "", "surface at the fill mark within mark_tol_m"), "above_mark": Obs("bool", "", "surface above the mark plus tolerance"),
        "flow_lps": Obs("float", "L/s", "tap flow now"), "tap_open": Obs("bool", "", "water is running from the tap"),
        "mix_c": Obs("float", "°C", "temperature the lever is set to"), "water_temp_c": Obs("float", "°C", "water in the bowl"),
        "sealed": Obs("bool", "", "stopper closed on the flange"), "drain_lps": Obs("float", "L/s", "flow into the waste"),
        "drained_l": Obs("float", "L", "water gone down the drain"), "supplied_l": Obs("float", "L", "water given by the tap"),
        "caught": Obs("str", "", "container that caught the tap water last"), "pressure_n": Obs("float", "N", "water load on the sealed cap"),
    }

    def setup(self, info):
        from roboaide.physics.asset import description
        cav = description(self.p["asset"])["cavity"]
        self.H, self.V = np.asarray(cav["heights_m"]), np.asarray(cav["liters"])
        self.depth, self.mark = float(cav["rim_z"] - cav["floor_z"]), float(cav["mark_h_m"])
        dr = cav["drain"]
        self.gasket, self.tol = float(dr["gasket_r"]), float(dr["sealed_tol_m"])
        self.bore = math.pi * (dr["hole_r"] ** 2 - dr["stem_r"] ** 2)
        lq = self.f["liquid"]
        r_eq = math.sqrt(float(cav["area_mark_m2"]) / math.pi)          # catch radius / level of the field's simple model
        lq.add_container(self.name, float(cav["capacity_l"]), r_eq, self.depth)
        lq.add_container(self.name + "_waste", 0.0, 0.02, 0.05, drain=True)
        lq.set_pose(self.name, info["mouth"]["pos"], info["mouth"]["mat"][:, 2])
        self.sw = info["swivel"]["range"]
        self.lf = info["lift"]["range"]
        self.s.update(volume_l=0.0, level_mm=0.0, at_mark=False, above_mark=False, flow_lps=0.0, tap_open=False, mix_c=0.0,
                      water_temp_c=lq.temp(self.name), sealed=True, drain_lps=0.0, drained_l=0.0, supplied_l=0.0, caught="", pressure_n=0.0)
        return dict(load=0.0, level=0.0, water=False)

    def _external_active(self):
        """A pour or thermal change can affect a stationary basin. Also run once after it empties."""
        return self.s["tap_open"] or self.s["volume_l"] > 0 or self.f["liquid"].volume(self.name) > 0

    _active = _external_active

    def step(self, inp, dt):
        p, s, lq = self.p, self.s, self.f["liquid"]
        mouth, R = inp["mouth"]
        lq.set_pose(self.name, mouth, R[:, 2])
        lift = (float(inp["lift"]) - self.lf[0]) / (self.lf[1] - self.lf[0])
        hot = min(max(0.5 - float(inp["swivel"]) / (self.sw[1] - self.sw[0]), 0.0), 1.0)
        mix = p["cold_c"] + hot * (p["hot_c"] - p["cold_c"])
        rate = p["max_rate_lps"] * min(max((lift - p["open_frac"]) / (1 - p["open_frac"]), 0.0), 1.0)
        lit = rate * dt
        caught = s["caught"]
        if lit > 0:
            # a cup held in the bowl under the aerator catches the water before the bowl does (the field picks the highest opening
            # below the outlet, and the bowl's opening is its rim): the bowl steps aside while something stands above its water
            out = inp["outlet"][0]
            me = lq.s["c"][self.name]
            h_now = float(np.interp(me["V"], self.V, self.H))
            z_water = mouth[2] - self.depth + h_now
            cups = [n for n, c in lq.s["c"].items() if n != self.name and c["pos"] is not None and not c["closed"] and c["axis"][2] >= 0.5
                    and (c["pos"][0] - out[0]) ** 2 + (c["pos"][1] - out[1]) ** 2 < lq.static[n]["r"] ** 2 and z_water < c["pos"][2] <= out[2] + 0.01]
            was = me["closed"]
            me["closed"] = bool(cups)
            caught = lq.stream(out, lit, mix) or ""
            me["closed"] = was
            s["supplied_l"] += lit
        if p["fx"]:
            jets = lq.__dict__.setdefault("jets", {})
            if lit > 0:
                jets[self.name] = dict(top=[float(x) for x in inp["outlet"][0]], rate_lps=rate, temp_c=mix, into=caught,
                                       pattern="laminar", radius=0.0088)
            else:
                jets.pop(self.name, None)
        v = lq.volume(self.name)
        h = float(np.interp(v, self.V, self.H))
        gap = float(inp["plug"])
        sealed = gap <= self.tol
        area = min(self.bore, 2.0 * math.pi * self.gasket * max(gap - self.tol, 0.0))
        moved = min(v, 1e3 * p["discharge"] * area * math.sqrt(2 * 9.81 * h) * dt) if area > 0 else 0.0
        if moved > 0:
            lq.add(self.name + "_waste", lq.remove(self.name, moved), lq.temp(self.name))
            s["drained_l"] += moved
        v = lq.volume(self.name)
        h = float(np.interp(v, self.V, self.H))
        pressure = 1000.0 * 9.81 * h * math.pi * self.gasket ** 2 if sealed else 0.0
        s.update(volume_l=v, level_mm=1000 * h, at_mark=v > 0 and abs(h - self.mark) <= p["mark_tol_m"], above_mark=h > self.mark + p["mark_tol_m"],
                 flow_lps=rate, tap_open=rate > 0, mix_c=mix, water_temp_c=lq.temp(self.name), sealed=sealed, drain_lps=moved / dt,
                 caught=caught, pressure_n=pressure)
        # -pressure is -0.0 with an empty bowl: a negative zero in qfrc_applied is not zero to the engine's sleep test (bytes), so the
        # stopper never slept (a sleep check found "1 tree awake on nothing"); write a true 0.0
        return dict(load=-pressure if pressure > 0.0 else 0.0, level=h / self.depth, water=v > 1e-4)

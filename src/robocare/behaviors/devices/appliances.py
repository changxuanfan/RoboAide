"""Appliances for physical devices."""

import math

import mujoco
import numpy as np

from ..core import (
    Behavior,
    BindingError,
    In,
    Obs,
    Out,
    _frac,
    need_stable,
    register,
    travel,
)
from .constants import TWO_PI


# Fan heater
@register
class FanHeater(Behavior):
    """Fan heater with a tip-over switch. Power chain: the tip-over switch plunger is pressed in by the floor -> overheat
    protection not tripped -> mode not "off"; only then the fan runs. The heating wire is powered only in low/high heat and while the
    room is colder than the thermostat knob's setting. Heat goes into the room air heat node.
    With scan_idle disabled, idle clearance_m, blocked_by, outlet_clear, blocked and exposed are unsampled (None).
    A bundle of rays is cast forward from the outlet to see what is in front: very close (within block_range) counts as a blocked
    outlet, and with the wire powered and the outlet blocked long enough the overheat protection trips (it resets after cooling down).
    Things within hot_range accumulate a "heat dose" while blown at (faster when closer); above scorch_dose it is logged as a risk. A
    dirty or badly seated filter also counts as poor airflow."""

    every_s = 0.05
    fields = ("heat",)
    contract = (
        "The asset needs: a mode knob (handled by StopDetent; its index is read here: 0 off, 1 fan, 2 low heat, 3 high heat), a "
        "thermostat knob joint (with limits), a slide joint of the tip-over switch plunger (0 is out, positive pushed in), a frame "
        "outlet (centre of the outlet, z axis the airflow direction). Optional: a slide joint of the filter (0 is seated)."
    )
    inputs = dict(
        mode=In("observable", "mode (index of the StopDetent)"),
        thermo=In("joint_pos", "thermostat knob joint"),
        tip=In("joint_pos", "tip-over switch plunger joint"),
        outlet=In("frame_pose", "outlet frame, z axis in the airflow direction"),
        filter=In("joint_pos", "slide joint of the intake filter", required=False),
        t=In("time"),
    )
    outputs = dict(
        glow=Out("emission", "heating wire"), lamp=Out("emission", "power indicator"), airflow=Out("visible", "airflow")
    )
    name_params = ("ignore",)
    params = dict(
        scan_idle=(True, "", "measure outlet clearance when the heating element is off"),
        watts=([0.0, 28.0, 1000.0, 2000.0], "W", "electric power of the four modes: off, fan, low heat, high heat"),
        node=("room_air", "", "heat node the heat goes to"),
        sense=("room_air", "", "heat node whose temperature the thermostat senses"),
        t_lo=(5.0, "°C", "temperature at the thermostat knob's lower limit"),
        t_hi=(35.0, "°C", "temperature at the thermostat knob's upper limit"),
        hyst=(1.0, "°C", "thermostat hysteresis"),
        tip_on=(0.0035, "m", "plunger pushed in beyond this closes the tip-over switch"),
        tip_off=(0.0025, "m", "back within this the tip-over switch opens"),
        hot_range=(0.5, "m", 'within this distance in front of the outlet counts as "too close"'),
        block_range=(0.10, "m", "how close counts as a blocked outlet"),
        cone_deg=(24.0, "°", "half angle of the ray bundle"),
        scorch_dose=(30.0, "s", "heat dose above this is logged as a risk (1 s at 0.3 m on high heat counts 1)"),
        overheat_s=(40.0, "s", "the overheat protection trips after the wire is powered with poor airflow this long"),
        cool_s=(120.0, "s", "after tripping it must cool this long before resetting itself"),
        clog0=(0.1, "", "initial clogging of the filter 0–1"),
        clog_per_h=(0.02, "1/h", "clogging added per hour of fan running"),
        clog_block=(0.7, "", "clogging above this counts as poor airflow"),
        heat_targets=(
            {},
            "",
            "{body name: heat node name}: when these are in the hot zone they get part of the heat by distance (towel, water in a foot bath)",
        ),
        target_frac=(0.25, "", "fraction of the power received right at the outlet"),
        ignore=(["world"], "", "bodies not counted as risks (walls and floor); they still block the outlet"),
    )
    observables = dict(
        level=Obs("int", "", "mode: 0 off, 1 fan, 2 low heat, 3 high heat"),
        level_name=Obs("str", "", "off / fan / low / high"),
        powered=Obs("bool", "", "always true: appliances are always powered"),
        tip_switch=Obs("bool", "", "whether the tip-over switch is closed (plunger pressed in by the floor)"),
        tip_mm=Obs("float", "mm", "how far the plunger is pushed in"),
        trip_count=Obs("int", "times", "times the tip-over switch opened while running (knocked over, lifted)"),
        fan_on=Obs("bool", "", "whether the fan runs"),
        heating=Obs("bool", "", "whether the heating wire is powered"),
        output_w=Obs("float", "W", "current heat output"),
        draw_w=Obs("float", "W", "current electric power"),
        setpoint_c=Obs("float", "°C", "temperature set on the thermostat knob"),
        room_c=Obs("float", "°C", "temperature the thermostat senses"),
        thermostat_on=Obs("bool", "", "whether the thermostat calls for heat"),
        clearance_m=Obs("float", "m", "distance to the nearest thing straight in front of the outlet (at most 2)"),
        blocked_by=Obs("str", "", "nearest thing in front of the outlet (body name), empty beyond hot_range"),
        outlet_clear=Obs("bool", "", "the outlet is not blocked (nothing within block_range)"),
        blocked=Obs("bool", "", "poor airflow: outlet blocked, or filter clogged or not seated"),
        overheat=Obs("bool", "", "whether the overheat protection is tripped"),
        overheat_count=Obs("int", "times", "times the overheat protection tripped"),
        exposed=Obs("list", "", "bodies in the hot zone being blown at now"),
        dose=Obs("dict", "s", "{body name: accumulated heat dose}"),
        risk=Obs("bool", "", "something's heat dose exceeded scorch_dose"),
        risk_bodies=Obs("list", "", "bodies whose heat dose exceeded the limit"),
        filter_seated=Obs("bool", "", "whether the filter is seated (always true when unbound)"),
        filter_clog=Obs("float", "", "filter clogging 0–1"),
        pitch_deg=Obs("float", "°", "elevation of the airflow direction"),
        energy_wh=Obs("float", "Wh", "total energy used"),
        heat_s=Obs("float", "s", "total time the heating wire was powered"),
    )
    NAMES = ("off", "fan", "low", "high")

    def setup(self, info):
        p = self.p
        if len(p["watts"]) != 4:
            raise BindingError(f"behaviour {self.name} (FanHeater): watts must give four modes")
        self.th = travel(info["thermo"], "lo", self.name)
        for n in [p["node"], p["sense"]] + list(p["heat_targets"].values()):
            if n and n not in self.f["heat"].s["T"]:
                raise BindingError(
                    f"behaviour {self.name} (FanHeater): the heat field has no node {n!r}; existing: {sorted(self.f['heat'].s['T'])}"
                )
        w = self.f["heat"].world
        self.m, self.d = w.model, w.data
        self.ex = int(self.m.body(info["outlet"]["body"]).id)
        c, s_ = math.cos(math.radians(p["cone_deg"])), math.sin(math.radians(p["cone_deg"]))
        c2, s2 = math.cos(math.radians(p["cone_deg"] / 2)), math.sin(math.radians(p["cone_deg"] / 2))
        self.rays = (
            [(0.0, 0.0, 1.0)]
            + [(s2 * math.cos(a), s2 * math.sin(a), c2) for a in np.arange(6) * math.pi / 3]
            + [(s_ * math.cos(a), s_ * math.sin(a), c) for a in (np.arange(8) + 0.5) * math.pi / 4]
        )
        self.offs = [
            (0.0, 0.0),
            (-0.07, 0.0),
            (0.07, 0.0),
            (0.0, 0.05),
            (0.0, -0.05),
        ]  # the outlet is a surface (about 180 × 130 mm): a few parallel rays straight ahead
        self.s.update(
            level=0,
            level_name="off",
            powered=False,
            tip_switch=False,
            tip_mm=0.0,
            trip_count=0,
            fan_on=False,
            heating=False,
            output_w=0.0,
            draw_w=0.0,
            setpoint_c=p["t_lo"],
            room_c=self.f["heat"].temp(p["sense"]),
            thermostat_on=False,
            clearance_m=2.0,
            blocked_by="",
            outlet_clear=True,
            blocked=False,
            overheat=False,
            overheat_count=0,
            exposed=[],
            dose={},
            risk=False,
            risk_bodies=[],
            filter_seated=True,
            filter_clog=float(p["clog0"]),
            pitch_deg=0.0,
            energy_wh=0.0,
            heat_s=0.0,
            _hot=0.0,
            _cool=0.0,
            _glow=0.0,
            _gq=-1.0,
            _lamp=-1.0,
            _air=None,
        )

        if not p["scan_idle"]:
            self.s.update(clearance_m=None, blocked_by=None, outlet_clear=None, blocked=None, exposed=None)

    def _scan(self, pos, R):
        """Cast rays forward from the outlet. Returns (nearest distance straight ahead, that body, {body name: nearest distance})."""
        m, d, p = self.m, self.d, self.p
        from robocare.physics.speed import worker_count

        hits, near, who = {}, 2.0, ""
        axis = np.ascontiguousarray(R[:, 2])
        rays = [(pos + R[:, 0] * ox + R[:, 1] * oy, axis) for ox, oy in self.offs]
        rays.extend((pos, np.ascontiguousarray(R @ np.array(v))) for v in self.rays[1:])

        def cast(ray):
            gid = np.empty(1, np.int32)
            dist = mujoco.mj_ray(m, d, *ray, None, 1, self.ex, gid)
            return float(dist), int(gid[0])

        # No concurrent stepping. BVH visualization and SDF plugins can write to
        # shared state, so keep their original serial execution order.
        count = min(4, worker_count(d))
        if (
            count > 1
            and m.ngeom >= 20000
            and not m.vis.global_.bvactive
            and not np.any(m.geom_type == int(mujoco.mjtGeom.mjGEOM_SDF))
        ):
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(count) as pool:
                results = list(pool.map(cast, rays))
        else:
            results = map(cast, rays)
        for i, (dist, gid) in enumerate(results):
            if dist < 0:
                continue
            name = m.body(int(m.geom_bodyid[gid])).name
            if i < len(self.offs) and dist < near:
                near, who = dist, name
            if dist < p["hot_range"]:
                hits[name] = min(hits.get(name, 9.0), dist)
        return near, who, hits

    def step(self, inp, dt):
        s, p, ht = self.s, self.p, self.f["heat"]
        lvl = int(min(max(int(inp["mode"]), 0), 3))
        x = inp["tip"]
        tip = x > p["tip_on"] if not s["tip_switch"] else x > p["tip_off"]
        pos, R = inp["outlet"]
        sp = p["t_lo"] + (p["t_hi"] - p["t_lo"]) * _frac(inp["thermo"], self.th[0], self.th[1])
        room = ht.temp(p["sense"])
        want = room < sp - p["hyst"] / 2 if not s["thermostat_on"] else room < sp + p["hyst"] / 2
        seated = True
        if "filter" in inp:
            seated = abs(inp["filter"]) < 0.004
        was_fan = s["fan_on"]
        fan = tip and lvl >= 1 and not s["overheat"]
        if was_fan and not tip and s["tip_switch"]:
            s["trip_count"] += 1
        heating = fan and lvl >= 2 and want
        # The outlet affects overheat and heat transfer on the first powered
        # sample. Inactive diagnostics are explicitly absent when disabled.
        if heating or p["scan_idle"]:
            near, who, hits = self._scan(pos, R)
            clear = near > p["block_range"]
            blocked = (not clear) or (not seated) or s["filter_clog"] >= p["clog_block"]
            if near >= p["hot_range"]:
                who = ""
            ignored = set(p["ignore"])
            exposed = sorted(n for n in hits if n not in ignored)
        else:
            near = who = clear = blocked = exposed = None
        # Overheat protection: wire powered with poor airflow makes the inside temperature rise; it trips at the limit and resets only after cooling
        if heating and blocked:
            s["_hot"] += dt
            if s["_hot"] >= p["overheat_s"]:
                s.update(overheat=True, overheat_count=s["overheat_count"] + 1, _cool=0.0, _hot=0.0)
                fan = heating = False
        else:
            s["_hot"] = max(0.0, s["_hot"] - 0.5 * dt)
        if s["overheat"]:
            s["_cool"] += dt
            if s["_cool"] >= p["cool_s"]:
                s["overheat"] = False
        w_el = (p["watts"][1] if fan else 0.0) + ((p["watts"][lvl] - p["watts"][1]) if heating else 0.0)
        w_heat = w_el if fan else 0.0
        # Things in the hot zone accumulate heat dose; those registered with a heat node take part of the power
        share = {}
        if heating:
            k = (p["watts"][lvl] - p["watts"][1]) / max(p["watts"][3] - p["watts"][1], 1.0)
            for n in exposed:
                dd = max(hits[n], 0.075)
                s["dose"][n] = round(s["dose"].get(n, 0.0) + dt * k * min((0.3 / dd) ** 2, 16.0), 3)
                node = p["heat_targets"].get(n)
                if node:
                    share[node] = max(
                        share.get(node, 0.0), w_heat * p["target_frac"] * (1.0 - hits[n] / p["hot_range"])
                    )
        for node in set(p["heat_targets"].values()):
            ht.set_power(node, share.get(node, 0.0), self.name)
        ht.set_power(p["node"], max(w_heat - sum(share.values()), 0.0), self.name)
        rb = sorted(n for n, v in s["dose"].items() if v > p["scorch_dose"])
        if fan:
            s["filter_clog"] = min(1.0, s["filter_clog"] + p["clog_per_h"] * dt / 3600.0)
        s.update(
            level=lvl,
            level_name=self.NAMES[lvl],
            powered=True,
            tip_switch=tip,
            tip_mm=x * 1000.0,
            fan_on=fan,
            heating=heating,
            output_w=w_heat,
            draw_w=w_el,
            setpoint_c=sp,
            room_c=room,
            thermostat_on=want,
            clearance_m=near,
            blocked_by=who,
            outlet_clear=clear,
            blocked=blocked,
            exposed=exposed,
            risk=bool(rb),
            risk_bodies=rb,
            filter_seated=seated,
            pitch_deg=math.degrees(math.asin(max(-1.0, min(1.0, float(R[2, 2]))))),
            energy_wh=s["energy_wh"] + w_el * dt / 3600.0,
            heat_s=s["heat_s"] + (dt if heating else 0.0),
        )
        # Red glow of the wire: glows red about 4 s after power on, fades about 8 s after power off; low heat powers only one of the two wire sets
        tgt = (0.55 if lvl == 2 else 1.0) if heating else 0.0
        s["_glow"] += (tgt - s["_glow"]) * min(dt / (1.5 if tgt > s["_glow"] else 3.0), 1.0)
        out = {}
        gq = round(s["_glow"] * 20) / 20
        if gq != s["_gq"]:
            s["_gq"] = gq
            out["glow"] = gq
        lamp = 1.0 if (lvl >= 1 and tip and not s["overheat"]) else 0.0
        if lamp != s["_lamp"]:
            s["_lamp"] = lamp
            out["lamp"] = lamp
        if fan != s["_air"]:
            s["_air"] = fan
            out["airflow"] = fan
        return out

    def command(self, verb, inp, **kw):
        if (
            verb == "clean_filter"
        ):  # the filter can be cleaned only when pulled out (80% or more); washing and brushing are not simulated
            if "filter" not in inp or inp["filter"] < 0.08:
                return dict(ok=False, reason="filter_in_place")
            before = self.s["filter_clog"]
            self.s["filter_clog"] = 0.0
            return dict(ok=True, removed=before)
        if verb == "reset_dose":
            self.s["dose"] = {}
            self.s.update(risk=False, risk_bodies=[])
            return dict(ok=True)
        return super().command(verb, inp)


@register
class Heater(Behavior):
    """Heater: valve opening or a switch sets the output power. With node it heats that heat node directly (radiator -> room air);
    with surface bound it is a heating surface (cup warmer, hot plate) whose heat goes to the containers whose bottom is on it.
    power_level (a number, e.g. an induction hob zone's 0-9 level) sets the output as power_level / level_max. A list observable
    (the hob's levels / active lists) is read at position index, for switch and power_level alike. The glow follows the output
    fraction (0-1)."""

    every_s = 0.05
    fields = ("heat",)
    contract = (
        "Valve joint with limits (closed position is the limit nearest qpos0); a heating surface needs a frame surface (centre of "
        "the surface, z up)."
    )
    inputs = dict(
        valve=In("joint_pos", "valve/knob joint", required=False),
        switch=In("observable", "switch state (bool, or a list read at index)", required=False),
        target=In("observable", "detected vessel node per induction zone", required=False),
        power_level=In(
            "observable", "power level (number, or a list read at index), scaled by level_max", required=False
        ),
        surface=In("frame_pose", "frame surface at the centre of the heating surface", required=False),
    )
    outputs = dict(glow=Out("emission", "indicator/heating element"))
    params = dict(
        watts=(1000.0, "W", "heat output fully open"),
        node=(None, "", "heat node heated directly (e.g. room_air)"),
        radius=(0.06, "m", "heating surface radius"),
        height=(0.04, "m", "a container bottom within this height above the surface counts as on it"),
        level_max=(9.0, "", "power_level at full output"),
        index=(None, "", "position to read in list observables (switch, power_level)"),
        min_level=(
            0.0,
            "",
            "dead band: a valve opening below this fraction counts as closed (a valve that creeps a hair does not "
            "switch the heater on)",
        ),
    )
    observables = dict(
        on=Obs("bool", "", "whether it gives heat"),
        level=Obs("float", "", "opening 0–1"),
        output_w=Obs("float", "W", "current heat output"),
    )

    def setup(self, info):
        p = self.p
        if ("surface" in self._bind) == bool(p["node"]):
            raise BindingError(
                f"behaviour {self.name} (Heater): either the parameter node or the binding surface, not both and not neither"
            )
        if not any(k in self._bind for k in ("valve", "switch", "power_level")):
            raise BindingError(f"behaviour {self.name} (Heater): bind at least one of valve, switch and power_level")
        self.v = travel(info["valve"], "auto", self.name) if "valve" in info else None
        self.s.update(on=False, level=0.0, output_w=0.0)

    def _pick(self, v):
        if isinstance(v, (list, tuple)):
            if self.p["index"] is None:
                raise BindingError(f"behaviour {self.name} (Heater): a list observable needs the parameter index")
            return v[int(self.p["index"])]
        return v

    def step(self, inp, dt):
        s, p = self.s, self.p
        lvl = min(max((inp["valve"] - self.v[0]) / (self.v[1] - self.v[0]), 0.0), 1.0) if self.v else 1.0
        if lvl < p["min_level"]:
            lvl = 0.0
        if "power_level" in inp:
            lvl *= min(max(float(self._pick(inp["power_level"]) or 0.0) / float(p["level_max"]), 0.0), 1.0)
        if "switch" in inp and not self._pick(inp["switch"]):
            lvl = 0.0
        w = p["watts"] * lvl
        if p["node"]:
            self.f["heat"].set_power(p["node"], w, self.name)
        else:
            self.f["heat"].set_surface(
                self.name, inp["surface"][0], p["radius"], p["height"], w, target=self._pick(inp.get("target"))
            )
        s.update(on=w > 0, level=lvl, output_w=w)
        return dict(glow=round(lvl, 2))


def _lens(d, r1, r2):
    """Overlap area of two circles (radii r1, r2, centre distance d)."""
    if d >= r1 + r2:
        return 0.0
    if d <= abs(r1 - r2):
        return math.pi * min(r1, r2) ** 2
    a = (d * d + r1 * r1 - r2 * r2) / (2 * d)
    b = d - a
    return (
        r1 * r1 * math.acos(max(-1.0, min(1.0, a / r1)))
        - a * math.sqrt(max(r1 * r1 - a * a, 0.0))
        + r2 * r2 * math.acos(max(-1.0, min(1.0, b / r2)))
        - b * math.sqrt(max(r2 * r2 - b * b, 0.0))
    )


@register
class SpinMop(Behavior):
    """Wetness of a spin mop head and its effects (all through the liquid field). wetness is a fraction 0–1, 1 = saturated (capacity_l
    litres of water); above 0.6 (sat) water comes out when squeezed by hand.
      soaking   the middle of the strands is below the water surface in the wash area: absorbs towards 1 with time constant soak_s,
                taking the water from the wash container.
      spinning  with the head faster than rpm_min, wetness approaches the equilibrium for that speed, w_eq = floor + (1 − floor)·exp(−speed/rpm_ref),
                closing per_rev of the gap per turn; with the head seated in the basket the water spun out goes into the sump
                container, otherwise it falls right below the head. Spinning too slowly or for too few turns does not dry it.
      dripping  out of the water with wetness above drip_above: it drips down (back into a bucket right below, otherwise forming a wet
                patch on the floor).
      mopping   strands pressed open (mean spread angle above floor_deg), head not spinning, neither in the basket nor in the water:
                it counts as pressed on a surface, and the radius of the contact circle follows from the strands' actual spread.
                Wetness below sat: wet patches covered by the contact circle are absorbed, up to sat (if it cannot take everything,
                it must go back and spin); above sat: the extra water is left on the floor along the distance mopped, and the wet
                patch grows instead.
    Wetness also sets the spread of the hanging strand bundles (dry ones fluff out, wet ones cling together): it writes the spring
    rest angle of the strand bundle joints."""

    every_s = 0.004
    fields = ("liquid",)
    contract = (
        "The mop needs: frames pad (centre of the head's underside, z towards the strands) and head (middle of the hanging strands); "
        "the head's spin joint; the strand bundle hinges (0 = vertical, positive = outward). Optional: frame seat on the head and frame "
        "basket_seat on the bucket (seated in the basket or not); frame wash on the bucket (centre of the wash area's inner bottom, "
        "z up) and the names of the two LiquidContainers of the wash and sump areas."
    )
    inputs = dict(
        pad=In("frame_pose", "centre of the head's underside"),
        head=In("frame_pose", "middle of the strands"),
        spin=In("joint_vel", "spin joint of the head"),
        strands=In("joint_pos", "strand bundle hinges (list)", many=True),
        seat=In("frame_pose", "frame seat on the head", required=False),
        basket=In("frame_pose", "frame basket_seat of the bucket", required=False),
        wash=In("frame_pose", "frame wash of the bucket", required=False),
        t=In("time"),
    )
    outputs = dict(
        springs=Out("joint_spring", "strand bundle hinges (the same joints as strands)", required=False, many=True),
        wet=Out("value", "strand wetness 0–1 (rendering: wetter is darker and shinier)"),
        drip=Out("visible", "strands dripping"),
    )
    name_params = ("wash", "sump")
    params = dict(
        capacity_l=(
            0.30,
            "L",
            "water in the strands when saturated (Φ160 microfibre head 0.25–0.4 L, common-sense estimate)",
        ),
        wetness0=(0.0, "", "initial wetness"),
        wash=("", "", "name of the wash container in the liquid field (no soaking without it)"),
        sump=("", "", "name of the sump container (without it water spun out falls right below the head)"),
        wash_half=([0.095, 0.115], "m", "half sizes of the wash area's horizontal extent (x, y in the wash frame)"),
        wash_area=(0.0497, "m²", "water surface area of the wash area (depth = volume ÷ area)"),
        wash_depth=(0.225, "m", "depth of the wash area (inner bottom to bucket rim)"),
        soak_s=(0.4, "s", "time constant to saturate when soaked"),
        sat=(0.6, "", 'above this counts as "too wet": mopping leaves water; below it absorbs water'),
        floor=(0.2, "", "spinning never dries below this"),
        rpm_ref=(150.0, "rpm", "scale of the equilibrium wetness drop with speed"),
        rpm_min=(60.0, "rpm", "below this does not count as spinning"),
        per_rev=(0.10, "", "fraction of the gap to equilibrium closed per turn"),
        seat_tol=(0.015, "m", "head seat this close to the basket's basket_seat counts as in the basket"),
        seated_tol=(0.004, "m", "this close counts as fully seated"),
        drip_above=(0.85, "", "drips above this wetness"),
        drip_s=(4.0, "s", "dripping time constant"),
        floor_deg=(20.0, "°", "mean strand spread above this counts as pressed on a surface"),
        absorb_s=(0.10, "s", "time constant for absorbing the water covered by the contact circle"),
        trail_m=(1.0, "m", "a too-wet mop leaves 63% of its extra water per this distance mopped"),
        press_s=(8.0, "s", "time constant of water seeping out of a too-wet mop pressed in place"),
        r_hinge=(0.040, "m", "radius of the strand hinges"),
        strand_len=(0.11, "m", "strand length"),
        k_spring=(0.004, "N·m/rad", "strand bundle spring stiffness"),
        ref_dry=(24.0, "°", "spring rest angle when dry (actual hanging angle about 4°)"),
        ref_wet=(14.0, "°", "when wet (actual hanging angle about 0°)"),
        dry_per_h=(0.15, "/h", "wetness lost per hour while hanging to dry"),
        half_dry=(0.45, "", "below this counts as half dry"),
    )
    observables = dict(
        wetness=Obs("float", "", "wetness 0–1"),
        water_l=Obs("float", "L", "water in the strands"),
        state=Obs("str", "", "dry / damp (half dry) / wet / soaked (dripping)"),
        half_dry=Obs("bool", "", "wetness below half_dry and not fully dry (right for mopping up water on the floor)"),
        too_wet=Obs("bool", "", "wetness above sat (mopping leaves water)"),
        in_wash=Obs("bool", "", "strands soaking in the water of the wash area"),
        in_basket=Obs(
            "bool",
            "",
            "mop head in the spin basket opening (within seat_tol of the seat; water spun out goes into the sump)",
        ),
        seated=Obs("bool", "", "mop head fully seated (within seated_tol of the seat)"),
        seat_offset_mm=Obs("float", "mm", "distance from the head's seat to the basket seat (-1 when unbound)"),
        spin_rpm=Obs("float", "rpm", "speed of the mop head (absolute)"),
        spin_revs=Obs("float", "turns", "turns spun in the basket since the last soaking"),
        spread=Obs("float", "", "mean spread of the strands 0 (hanging) – 1 (flat)"),
        on_surface=Obs("bool", "", "strands pressed open on a surface"),
        footprint_m=Obs("float", "m", "radius of the strands' contact circle"),
        absorbed_l=Obs("float", "L", "total water absorbed from the floor"),
        deposited_l=Obs("float", "L", "total water left on the floor (mop trails)"),
        dripped_l=Obs("float", "L", "total water dripped outside the bucket"),
        wrung_l=Obs("float", "L", "total water spun out"),
        soaked_l=Obs("float", "L", "total water absorbed from the wash area"),
        dunk_count=Obs("int", "times", "number of soakings"),
        wring_count=Obs("int", "times", "number of spins from too wet to half dry"),
        wiped_m=Obs("float", "m", "distance mopped while pressed on a surface"),
        log=Obs("list", "", "events: [time s, event name, wetness], at most 60"),
    )

    def setup(self, info):
        p, lq = self.p, self.f["liquid"]
        for k in ("wash", "sump"):
            if p[k] and p[k] not in lq.s["c"]:
                raise BindingError(
                    f"behaviour {self.name} (SpinMop): the liquid field has no container {p[k]!r}; the bucket's two LiquidContainers must come before "
                    f"this behaviour. Existing: {sorted(lq.s['c'])}"
                )
        if p["wash"] and "wash" not in info:
            raise BindingError(
                f"behaviour {self.name} (SpinMop): with a wash container {p['wash']!r} given, the wash frame must be bound"
            )
        if ("seat" in info) != ("basket" in info):
            raise BindingError(f"behaviour {self.name} (SpinMop): bind both seat and basket or neither")
        self.n = len(info["strands"])
        self.hi = max(max(j["range"]) for j in info["strands"])
        w = min(max(float(p["wetness0"]), 0.0), 1.0)
        ref = self._ref(w)
        if "springs" in info:
            for j in info["strands"]:
                need_stable(f"behaviour {self.name} (SpinMop)", j, p["k_spring"], info["dt"])
        self.s.update(
            wetness=w,
            water_l=w * p["capacity_l"],
            state=self._state(w),
            half_dry=False,
            too_wet=w > p["sat"],
            in_wash=False,
            in_basket=False,
            seated=False,
            seat_offset_mm=-1.0,
            spin_rpm=0.0,
            spin_revs=0.0,
            spread=0.0,
            on_surface=False,
            footprint_m=p["r_hinge"],
            absorbed_l=0.0,
            deposited_l=0.0,
            dripped_l=0.0,
            wrung_l=0.0,
            soaked_l=0.0,
            dunk_count=0,
            wring_count=0,
            wiped_m=0.0,
            log=[],
            _ref=ref,
            _xy=None,
            _wet_peak=w > p["sat"],
        )
        return dict(springs=[(p["k_spring"], ref)] * self.n, wet=round(w, 2), drip=False)

    def _ref(self, w):
        return math.radians(self.p["ref_dry"] + (self.p["ref_wet"] - self.p["ref_dry"]) * w)

    def _state(self, w):
        return (
            "dry"
            if w < 0.08
            else "damp"
            if w < self.p["half_dry"]
            else "wet"
            if w <= self.p["drip_above"]
            else "soaked"
        )

    def _log(self, t, what):
        self.s["log"].append([round(t, 2), what, round(self.s["wetness"], 3)])
        del self.s["log"][:-60]

    def step(self, inp, dt):
        s, p, lq = self.s, self.p, self.f["liquid"]
        cap, t = p["capacity_l"], inp["t"]
        w = s["wetness"]
        pad, padR = inp["pad"]
        head = inp["head"][0]
        rpm = abs(inp["spin"]) * 60.0 / TWO_PI
        ang = float(np.mean(inp["strands"]))
        s["spin_rpm"] = rpm
        s["spread"] = _frac(ang, 0.0, self.hi)
        foot = p["r_hinge"] + p["strand_len"] * math.sin(max(ang, 0.0))
        s["footprint_m"] = foot
        # ---- where it is
        in_basket = False
        if "seat" in inp:
            d = inp["seat"][0] - inp["basket"][0]
            off = float(np.linalg.norm(d))
            s["seat_offset_mm"] = off * 1e3
            in_basket = off < p["seat_tol"]
            s["seated"] = off < p["seated_tol"]
        in_wash = over_wash = False
        if p["wash"]:
            o, R = inp["wash"]
            loc = (head - o) @ R
            level = lq.volume(p["wash"]) * 1e-3 / p["wash_area"]
            inside = abs(loc[0]) < p["wash_half"][0] and abs(loc[1]) < p["wash_half"][1] and R[2, 2] > 0.7
            in_wash = inside and -0.01 < loc[2] < level
            over_wash = (
                inside and -0.01 < loc[2] < p["wash_depth"]
            )  # inside the wash area but not yet in the water (or just lifted out): drips go straight back
        if in_wash and not s["in_wash"]:
            s["dunk_count"] += 1
            s["spin_revs"] = 0.0
            self._log(t, "dunk")
        if in_basket != s["in_basket"]:
            self._log(t, "seated" if in_basket else "unseated")
        s["in_wash"], s["in_basket"] = in_wash, in_basket
        spinning = rpm > p["rpm_min"]
        on = (not in_wash) and (not in_basket) and (not spinning) and ang > math.radians(p["floor_deg"])
        s["on_surface"] = on
        dripping = False
        # ---- soaking
        if in_wash:
            want = (1.0 - w) * (1.0 - math.exp(-dt / p["soak_s"])) * cap
            got = lq.remove(p["wash"], want) if want > 0 else 0.0
            w += got / cap
            s["soaked_l"] += got
        # ---- spinning
        elif spinning:
            revs = rpm / 60.0 * dt
            if in_basket:
                s["spin_revs"] += revs
            weq = p["floor"] + (1.0 - p["floor"]) * math.exp(-rpm / p["rpm_ref"])
            if w > weq:
                out = (w - weq) * (1.0 - math.exp(-p["per_rev"] * revs)) * cap
                w -= out / cap
                s["wrung_l"] += out
                over = lq.add(p["sump"], out, 22.0) if (in_basket and p["sump"]) else out
                if over > 1e-9:
                    lq.stream(pad, over, 22.0)
        else:
            # ---- dripping
            if w > p["drip_above"]:
                out = (w - p["drip_above"]) * (1.0 - math.exp(-dt / p["drip_s"])) * cap
                w -= out / cap
                dripping = True
                if over_wash:
                    over = lq.add(p["wash"], out, 22.0)
                elif in_basket and p["sump"]:
                    over = lq.add(p["sump"], out, 22.0)
                else:
                    over = out
                if over > 1e-9 and lq.stream(head, over, 22.0) is None:
                    s["dripped_l"] += over
            # ---- mopping
            if on:
                xy = (float(pad[0]), float(pad[1]))
                ds = math.hypot(xy[0] - s["_xy"][0], xy[1] - s["_xy"][1]) if s["_xy"] else 0.0
                s["_xy"] = xy
                s["wiped_m"] += ds
                if w > p["sat"]:
                    out = (w - p["sat"]) * (1.0 - math.exp(-(ds / p["trail_m"] + dt / p["press_s"]))) * cap
                    if out > 1e-7:
                        w -= out / cap
                        s["deposited_l"] += out
                        lq.spill(pad, out)
                else:
                    room = (p["sat"] - w) * cap
                    fr = 1.0 - math.exp(-dt / p["absorb_s"])
                    for q in lq.s[
                        "patches"
                    ]:  # read only; absorbing goes through the liquid field's interface (contents shrink with it)
                        if room <= 1e-7:
                            break
                        if abs(q["z"] - pad[2]) > 0.12 or q["r"] <= 0:
                            continue
                        a = _lens(math.hypot(q["x"] - xy[0], q["y"] - xy[1]), q["r"], foot)
                        if a <= 0:
                            continue
                        take = min(q["l"] * a / (math.pi * q["r"] ** 2) * fr, room, q["l"])
                        if q["l"] - take < 3e-4:  # take along what would leave less than 0.3 mL
                            take = min(q["l"], room + 3e-4)
                        take = lq.absorb_patch(q, take)[0]
                        room -= take
                        w += take / cap
                        s["absorbed_l"] += take
                    lq.prune_patches()
            else:
                s["_xy"] = None
            if w > 0 and p["dry_per_h"] > 0 and not on:
                w = max(w - p["dry_per_h"] * dt / 3600.0, 0.0)
        w = min(max(w, 0.0), 1.0)
        # ---- bookkeeping
        if w > p["sat"]:
            s["_wet_peak"] = True
        elif s["_wet_peak"] and w < p["half_dry"]:
            s["_wet_peak"] = False
            s["wring_count"] += 1
            s["wetness"] = w
            self._log(t, "half_dry")
        st = self._state(w)
        if st != s["state"]:
            s["wetness"] = w
            self._log(t, st)
        s.update(wetness=w, water_l=w * cap, state=st, half_dry=0.08 <= w < p["half_dry"], too_wet=w > p["sat"])
        out = dict(wet=round(w, 2), drip=dripping)
        ref = self._ref(w)
        if abs(ref - s["_ref"]) > math.radians(0.5):
            s["_ref"] = ref
            out["springs"] = [(p["k_spring"], ref)] * self.n
        return out

    def command(self, verb, inp, **kw):
        if verb == "set_wetness":  # for scene setup (e.g. the mop starts wet)
            w = min(max(float(kw.get("value", 0.0)), 0.0), 1.0)
            self.s.update(
                wetness=w,
                water_l=w * self.p["capacity_l"],
                state=self._state(w),
                too_wet=w > self.p["sat"],
                _wet_peak=w > self.p["sat"],
            )
            self._log(inp.get("t", 0.0), "set")
            return dict(ok=True, wetness=w)
        return super().command(verb, inp)

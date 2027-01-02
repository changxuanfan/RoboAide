"""Liquids for physical devices."""

import copy
import math
from numbers import Real

import numpy as np

from ..core import (
    Behavior,
    BindingError,
    G,
    In,
    Obs,
    Out,
    _frac,
    need_stable,
    register,
    travel,
)


@register
class LiquidContainer(Behavior):
    """A container that holds water: registers a scalar volume in the liquid field and a temperature in the heat field. Reports the
    pose of its opening to the liquid field on each step; tilted, it pours.
    When covered (closed is true, or the lid joint is in its closed position) no water comes out and it loses heat more slowly. Command
    drink(liters) drinks some; fill(liters, temp_c, kind="water") adds water (kind is the kind of liquid added).
    What is inside (kind, mix_ml, attrs) follows the liquid field: tea poured in from another container is still tea."""

    every_s = 0.01
    fields = ("liquid", "heat")
    contract = (
        "The container needs a frame opening: origin at the centre of the opening, z axis pointing out of the opening (up when "
        "upright). The cavity is a straight cylinder whose radius and inner height are given in the parameters."
    )
    inputs = dict(
        opening=In("frame_pose", "frame opening at the mouth, z axis pointing out"),
        closed=In("observable", "whether the lid is on (bool, e.g. engaged of a threaded cap)", required=False),
        lid=In("joint_pos", "flip/lift lid joint; at its rest position the lid counts as on", required=False),
    )
    outputs = dict(
        level=Out("value", "liquid level fraction 0–1 (for rendering the surface)"), steam=Out("visible", "steam")
    )
    params = dict(
        capacity_l=(0.3, "L", "capacity"),
        radius=(0.035, "m", "cavity radius"),
        height=(0.09, "m", "cavity height"),
        volume_l=(0.0, "L", "initial volume"),
        initial_kind=("water", "", "initial liquid content label"),
        basin=(False, "", "fixed basin that catches overflow below nested containers"),
        temp_c=(22.0, "°C", "initial water temperature"),
        c_dry=(150.0, "J/K", "heat capacity of the empty container"),
        loss_w_per_k=(0.9, "W/K", "heat loss coefficient to the room air when open"),
        closed_loss_w_per_k=(0.3, "W/K", "heat loss coefficient when covered"),
        hot_c=(60.0, "°C", 'above this it is "too hot to drink"'),
        steam_c=(70.0, "°C", "above this it steams"),
        lid_tol=(0.05, "rad or m", "the lid counts as on when its joint is this close to the rest position"),
        q_max=(0.25, "L/s", "largest outflow (smaller for a smaller opening)"),
        drain=(False, "", "whether this is a drain (water entering is gone)"),
    )
    observables = dict(
        volume_l=Obs("float", "L", "current amount of water"),
        fill_frac=Obs("float", "", "amount of water as a fraction of capacity"),
        temp_c=Obs("float", "°C", "water temperature (container temperature when empty)"),
        too_hot=Obs("bool", "", "has water and the water is hotter than hot_c"),
        tilt_deg=Obs("float", "°", "angle of the opening from vertical up"),
        pouring=Obs("bool", "", "pouring out now"),
        closed=Obs("bool", "", "whether covered"),
        poured_out_l=Obs("float", "L", "total water poured out"),
        received_l=Obs("float", "L", "total water received"),
        drunk_l=Obs("float", "L", "total water drunk"),
        kind=Obs(
            "str",
            "",
            "what is mainly inside (largest component of mix_ml, e.g. water, tea; keeps its last value once emptied)",
        ),
        mix_ml=Obs("dict", "mL", "{kind: millilitres}, summing to the amount of water; {} when empty"),
        attrs=Obs(
            "dict",
            "",
            "{attribute: number}, volume weighted quantities (e.g. equivalent steeping seconds steep_s of tea); {} when empty",
        ),
    )

    def setup(self, info):
        p = self.p
        if math.pi * p["radius"] ** 2 * p["height"] * 1e3 < p["capacity_l"] * 0.999:
            raise BindingError(
                f"behaviour {self.name}: capacity {p['capacity_l']} L is larger than the cavity volume from radius/height "
                f"{math.pi * p['radius'] ** 2 * p['height'] * 1e3:.3f} L"
            )
        self.f["liquid"].add_container(
            self.name,
            p["capacity_l"],
            p["radius"],
            p["height"],
            p["volume_l"],
            p["temp_c"],
            p["c_dry"],
            p["loss_w_per_k"],
            p["q_max"],
            p["drain"],
            body=info["opening"]["body"],
            kind=p["initial_kind"],
            basin=p["basin"],
        )
        self.lid0 = travel(info["lid"], "auto", self.name)[0] if "lid" in info else None
        self.s.update(
            volume_l=p["volume_l"],
            fill_frac=p["volume_l"] / p["capacity_l"],
            temp_c=p["temp_c"],
            too_hot=p["volume_l"] > 0 and p["temp_c"] > p["hot_c"],
            tilt_deg=0.0,
            pouring=False,
            closed=False,
            poured_out_l=0.0,
            received_l=0.0,
            drunk_l=0.0,
        )
        self._mix()
        self.f["liquid"].set_pose(self.name, info["opening"]["pos"], info["opening"]["mat"][:, 2])

    def liquid_cavity(self):
        """Position and size of the cavity below the opening frame, used by the liquid field for the liquid's CoM and inertia: radius, inner
        height, and how far below the opening the cavity top is (the neck height of a narrow-necked bottle)."""
        p = self.p
        return dict(radius=p["radius"], height=p["height"], top=p.get("neck_height") or 0.0)

    def _mix(self):
        """Copy this container's contents from the liquid field to the public state (a new dict each time, never changed in place)."""
        c = self.f["liquid"].s["c"][self.name]
        self.s.update(
            kind=c["kind"],
            mix_ml={k: v * 1e3 for k, v in c["mix"].items()},
            attrs=dict(c["attrs"]) if c["V"] > 0 else {},
        )

    def _publish_liquid(self):
        liquid = self.f["liquid"]
        volume, temp = liquid.volume(self.name), liquid.temp(self.name)
        self.s.update(
            volume_l=volume,
            fill_frac=volume / self.p["capacity_l"],
            temp_c=temp,
            too_hot=volume > 1e-4 and temp > self.p["hot_c"],
            received_l=liquid.s["c"][self.name]["in_l"],
        )
        self._mix()

    def _sync_liquid(self):
        self._publish_liquid()
        self.f["liquid"].sync_mass()

    def set_initial_liquid(self, liters, temp_c, kind="water"):
        """Set the starting liquid and the container temperature, keeping the running totals of filling, pouring and drinking."""
        if not 0.0 <= liters <= self.p["capacity_l"] or not math.isfinite(temp_c) or not kind:
            raise ValueError(f"{self.name}: invalid starting liquid amount, temperature or kind")
        liquid = self.f["liquid"]
        contents = liquid.s["c"][self.name]
        received = contents["in_l"]
        liquid.remove(self.name, contents["V"])
        contents.update(kind=kind, mix={}, attrs={}, last_mix={})
        liquid.add(self.name, liters, temp_c, kind=kind)
        contents["in_l"] = received
        self.f["heat"].set_temp(self.name, temp_c)
        self._sync_liquid()

    def prepare_tea_leaves(self, steep_s):
        """Tea leaves are already in this cup; steeping time starts counting once hot water is in."""
        self.s.update(_tea_steep_s=0.0, _tea_target_s=float(steep_s))

    def restore_state(self, st):
        self.s.clear()
        self.s.update(copy.deepcopy(st))
        self.s.setdefault(
            "kind", "water"
        )  # snapshots saved before contents existed lack these three; the next step refreshes them from the liquid field
        self.s.setdefault("mix_ml", {})
        self.s.setdefault("attrs", {})

    def _closed(self, inp):
        c = bool(inp.get("closed", False))
        if self.lid0 is not None:
            c = c or abs(inp["lid"] - self.lid0) < self.p["lid_tol"]
        return c

    def step(self, inp, dt):
        s, p, lq = self.s, self.p, self.f["liquid"]
        pos, R = inp["opening"]
        lq.set_pose(self.name, pos, R[:, 2])
        closed = self._closed(inp)
        if closed != s["closed"]:
            lq.set_closed(self.name, closed)
            self.f["heat"].link(
                self.name, self.f["heat"].p["ambient"], p["closed_loss_w_per_k"] if closed else p["loss_w_per_k"]
            )
        c = lq.s["c"][self.name]
        T = lq.temp(self.name)
        if "_tea_target_s" in s and c["mix"].get("water", 0.0) > 0 and T >= 55.0:
            s["_tea_steep_s"] += dt
            if s["_tea_steep_s"] >= s["_tea_target_s"]:
                mix, attrs = lq.contents(self.name)
                mix["tea"] = mix.get("tea", 0.0) + mix.pop("water")
                attrs["steep_s"] = s["_tea_steep_s"]
                lq.set_contents(self.name, mix, attrs)
        s.update(
            volume_l=c["V"],
            fill_frac=c["V"] / p["capacity_l"],
            temp_c=T,
            too_hot=c["V"] > 1e-4 and T > p["hot_c"],
            tilt_deg=math.degrees(c["tilt"]),
            pouring=c["pouring"],
            closed=closed,
            poured_out_l=c["out_l"],
            received_l=c["in_l"],
        )
        self._mix()
        return dict(level=round(s["fill_frac"], 2), steam=c["V"] > 1e-3 and T > p["steam_c"] and not closed)

    def command(self, verb, inp, liters=0.05, temp_c=22.0, kind="water", **kw):
        s, lq = self.s, self.f["liquid"]
        if verb in ("fill", "drink") and (
            isinstance(liters, bool) or not isinstance(liters, Real) or not math.isfinite(liters) or liters < 0
        ):
            return dict(ok=False, reason="invalid_amount", liters=0.0)
        if verb == "fill":
            if isinstance(temp_c, bool) or not isinstance(temp_c, Real) or not math.isfinite(temp_c):
                return dict(ok=False, reason="invalid_temperature", added_l=0.0)
            if not isinstance(kind, str) or not kind:
                return dict(ok=False, reason="invalid_kind", added_l=0.0)
            over = lq.add(self.name, liters, temp_c, kind=kind)
            self._sync_liquid()
            return dict(ok=True, added_l=liters - over, overflow_l=over)
        if verb == "drink":
            T = lq.temp(self.name)
            if s["closed"]:
                return dict(ok=False, reason="closed", liters=0.0, temp_c=T)
            got = lq.remove(self.name, liters)
            s["drunk_l"] += got
            self._sync_liquid()
            return dict(
                ok=got > 0, reason="" if got > 0 else "empty", liters=got, temp_c=T, too_hot=T > self.p["hot_c"]
            )
        return super().command(verb, inp)


# Infrared forehead thermometer that reads the target it is aimed at
def below_plane(r, h, top, axis, z, n=32):
    """Volume (m3) below the horizontal plane at height z inside a straight cylinder of radius r and height h (mouth centre `top`,
    axis pointing out of the mouth, world frame). Cut into n slices along the axis; each is a circle cut by the plane into a
    segment of area r^2 (pi - acos(d/r)) + d sqrt(r^2 - d^2), d the signed distance from the centre to the cut."""
    az = float(axis[2])
    b0 = float(top[2]) - h * az  # height of the bottom centre
    s = math.sqrt(max(1.0 - az * az, 0.0))  # sine of the axis' angle to the vertical
    if s < 1e-4:  # upright or upside down: the surface is parallel to the bottom
        lo = min(b0, float(top[2]))
        return math.pi * r * r * min(max(z - lo, 0.0), h)
    t = (np.arange(n) + 0.5) * (h / n)
    d = np.clip((z - (b0 + t * az)) / s, -r, r)
    return float(np.sum(r * r * (math.pi - np.arccos(d / r)) + d * np.sqrt(r * r - d * d)) * (h / n))


def surface_z(r, h, top, axis, vol, n=32, iters=20):
    """World height of the water surface when the cylinder holds vol (m3). Bisection."""
    az = float(axis[2])
    b0 = float(top[2]) - h * az
    s = math.sqrt(max(1.0 - az * az, 0.0))
    lo, hi = min(b0, float(top[2])) - r * s, max(b0, float(top[2])) + r * s
    for _ in range(iters):
        mid = (lo + hi) / 2
        if below_plane(r, h, top, axis, mid, n) < vol:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


class SpoutPour:
    """The way out through a spout, for any water vessel (a LiquidContainer) whose asset has a spout: frames `spout` (the spout's
    lower lip, where water leaves) and preferably `root` (the inlet at the spout root in the body wall). Spout and body are
    communicating vessels: when the water surface (the horizontal plane of the equivalent cylinder in its current pose) is above
    both the spout's lower lip and the inlet at the spout root, water leaves over the lip at min(the amount that brings the
    surface down to the lip, Cd A sqrt(2 g head), spout_q_max). It carries the vessel's contents and temperature and the liquid
    field takes it on (into the container below, or a spill). The lid closes the rim (LiquidContainer's closed), not the spout.
    Tipped the other way (spout up) the spout pours nothing. Filled above the lip while upright, the excess runs out of the spout
    too. A vessel bound without a spout pours over its rim only."""

    SPOUT_INPUTS = dict(
        spout=In("frame_pose", "frame at the spout's lower lip (spout_tip)", required=False),
        root=In("frame_pose", "frame at the spout-root inlet (spout_root)", required=False),
    )
    SPOUT_PARAMS = dict(
        spout_bore=(0.009, "m", "spout bore radius"),
        spout_cd=(0.6, "", "discharge coefficient"),
        spout_q_max=(0.10, "L/s", "largest spout flow"),
        spout_start=(
            0.001,
            "m",
            "surface must be this far above the lip to flow (surface tension; no dripping at the boundary)",
        ),
    )
    SPOUT_OBS = dict(
        spout_pouring=Obs("bool", "", "the spout is pouring"),
        spout_out_l=Obs("float", "L", "total poured from the spout"),
        rim_out_l=Obs("float", "L", "total poured over the rim"),
        head_mm=Obs("float", "mm", "surface above the spout lip (negative: below; 0 when empty)"),
        spout_into=Obs("str", "", "container the spout's water goes into now (empty when not caught)"),
    )

    def _spout_setup(self):
        self.s.update(spout_pouring=False, spout_out_l=0.0, rim_out_l=0.0, head_mm=0.0, spout_into="")
        self._key, self._zw = None, 0.0

    def _spout_step(self, inp, dt, out):
        s, p, lq = self.s, self.p, self.f["liquid"]
        c = lq.s["c"][self.name]
        pouring, into, head = False, "", 0.0
        if "spout" in inp:
            top, axis = inp["opening"][0], inp["opening"][1][:, 2]
            tip = inp["spout"][0]
            gate = max(float(tip[2]), float(inp["root"][0][2])) if "root" in inp else float(tip[2])
            V = c["V"]
            if V > 1e-6:
                key = (V, float(axis[0]), float(axis[1]), float(axis[2]), float(top[2]))
                if (
                    key != self._key
                ):  # the same volume and pose exactly (a resting vessel): not computed again. Exact, so
                    #                                        the result does not depend on when it was last computed (restore -> replay is bit-identical)
                    self._key, self._zw = key, surface_z(p["radius"], p["height"], top, axis, V * 1e-3)
                head = self._zw - gate
                if head > p["spout_start"]:
                    keep = below_plane(p["radius"], p["height"], top, axis, gate) * 1e3
                    q = min(
                        max(V - keep, 0.0),
                        p["spout_cd"] * math.pi * p["spout_bore"] ** 2 * math.sqrt(2 * G * head) * 1e3 * dt,
                        p["spout_q_max"] * dt,
                    )
                    if q > 1e-9:
                        T = lq.temp(self.name)
                        got = lq.remove(self.name, q)
                        s["spout_out_l"] += got
                        into = lq.stream([float(tip[0]), float(tip[1]), float(tip[2])], got, T, source=self.name) or ""
                        pouring = True
                        self._key = None
        v = lq.volume(self.name)
        s.update(
            spout_pouring=pouring,
            spout_into=into,
            head_mm=head * 1e3,
            rim_out_l=c["out_l"],
            poured_out_l=c["out_l"] + s["spout_out_l"],
            pouring=bool(c["pouring"] or pouring),
            volume_l=v,
            fill_frac=v / p["capacity_l"],
        )
        if "level" in out:
            out["level"] = round(s["fill_frac"], 2)
        if pouring:
            self._mix()
            s["too_hot"] = v > 1e-4 and s["temp_c"] > p["hot_c"]
            if v <= 1e-3 and "steam" in out:
                out["steam"] = False
        out["stream"] = pouring

    def restore_state(self, st):
        super().restore_state(st)
        self._key = None


@register
class DrainValve(Behavior):
    """Push-pull drain valve: with the plug pulled out beyond open_frac, water from the source container falls vertically from outlet at
    q_l_s (into a container or drain right below, otherwise forming a wet patch on the floor)."""

    every_s = 0.01
    fields = ("liquid",)
    contract = (
        "The plug is a slide (or hinge) joint with limits whose rest position is closed; frame outlet is the outlet. source is a "
        "container name in the liquid field (it must come before this behaviour)."
    )
    inputs = dict(plug=In("joint_pos", "plug joint"), outlet=In("frame_pose", "outlet"), t=In("time"))
    outputs = dict(stream=Out("visible", "water stream at the outlet"))
    name_params = ("source",)
    params = dict(
        source=(None, "", "container to drain (required)"),
        q_l_s=(0.08, "L/s", "flow when fully open (Φ14 opening with 5 cm head about 0.08–0.1 L/s)"),
        open_frac=(0.5, "", "travel fraction above this counts as open"),
    )
    observables = dict(
        open=Obs("bool", "", "valve open"),
        frac=Obs("float", "", "plug travel fraction"),
        flowing=Obs("bool", "", "water flowing out"),
        drained_l=Obs("float", "L", "total water drained"),
        into=Obs("str", "", "container the latest stream fell into, empty when it fell on the floor"),
        open_count=Obs("int", "times", "number of openings"),
    )

    def setup(self, info):
        if not self.p["source"] or self.p["source"] not in self.f["liquid"].s["c"]:
            raise BindingError(
                f"behaviour {self.name} (DrainValve): parameter source is required and must be a container already in the liquid field; "
                f"existing: {sorted(self.f['liquid'].s['c'])}"
            )
        self.rest, self.end = travel(info["plug"], "auto", self.name)
        self.s.update(open=False, frac=0.0, flowing=False, drained_l=0.0, into="", open_count=0)

    def step(self, inp, dt):
        s, p, lq = self.s, self.p, self.f["liquid"]
        f = _frac(inp["plug"], self.rest, self.end)
        op = f > p["open_frac"]
        if op and not s["open"]:
            s["open_count"] += 1
        s["frac"], s["open"] = f, op
        lit = lq.remove(p["source"], p["q_l_s"] * dt) if op else 0.0
        if lit > 0:
            got = lq.stream(inp["outlet"][0], lit, lq.temp(p["source"]), source=p["source"])
            s["drained_l"] += lit
            s["into"] = got or ""
        s["flowing"] = lit > 0
        return dict(stream=lit > 0)


@register
class ElectricKettle(SpoutPour, LiquidContainer):
    """Electric kettle: itself a water container. The switch lever is bistable; it heats (power into the kettle's node in the heat field)
    only when the lever is down, the kettle sits on its base and there is water.
    When the water boils (reaches boil_c and stays boil_hold_s), boils dry (water below min_l) or the kettle is lifted off the base, the
    lever springs back and heating stops. Steams when the water is hot enough.
    Every move of the switch makes a "click" sound event (sound field) at the opening: switched on, switched off by hand, and the
    automatic switch-off (boil / dry / lifted), so a task can check that the kettle was heard to click off."""

    fields = ("liquid", "heat", "sound")
    contract = (
        "The kettle body needs a frame opening (the mouth under the lid, z outward; radius / height are the body's equivalent "
        'cylinder below it) and a switch lever joint (with limits; the end far from qpos0 is "on"). With a frame spout (and '
        "root) it pours from the spout (SpoutPour). To tell whether it sits on the base, kettle body and base must be two bodies "
        "(base_contact binds [body, base]); unbound, it always counts as on the base."
    )
    inputs = dict(
        LiquidContainer.inputs,
        **SpoutPour.SPOUT_INPUTS,
        lever=In("joint_pos", "switch lever joint"),
        base_contact=In("contact_force", "[kettle body, base body]", required=False),
        t=In("time"),
    )
    outputs = dict(
        LiquidContainer.outputs,
        stream=Out("visible", "the stream from the spout", required=False),
        lever_spring=Out("joint_spring", "lever joint (bistable and spring-back)"),
        led=Out("emission", "heating indicator"),
        lever_damping=Out(
            "joint_damping",
            "overrides the lever joint damping (for a lever of a few grams whose asset damping cannot hold "
            "the spring), bound to the same joint",
            required=False,
        ),
    )
    params = dict(
        LiquidContainer.params,
        capacity_l=(1.5, "L", "capacity"),
        radius=(0.07, "m", "cavity radius"),
        height=(0.18, "m", "cavity height"),
        c_dry=(400.0, "J/K", "heat capacity of the empty kettle"),
        loss_w_per_k=(1.5, "W/K", "heat loss coefficient"),
        closed_loss_w_per_k=(1.2, "W/K", "heat loss coefficient when covered"),
        q_max=(0.08, "L/s", "largest spout flow"),
        watts=(1500.0, "W", "heating power"),
        boil_c=(99.5, "°C", "water counts as boiling at this temperature"),
        boil_hold_s=(2.0, "s", "trips this long after boiling"),
        min_l=(0.05, "L", "water below this counts as boiling dry"),
        dry_s=(1.0, "s", "trips after boiling dry this long"),
        lever_torque=(0.08, "N·m", "torque to overcome to flip the lever"),
        contact_min=(0.2, "N", "contact force between kettle and base above this counts as on the base"),
        click_db=(55.0, "dB(A)", "loudness of the switch click at 1 m (empty kind: none)"),
        **SpoutPour.SPOUT_PARAMS,
    )
    observables = dict(
        LiquidContainer.observables,
        **SpoutPour.SPOUT_OBS,
        heating=Obs("bool", "", "whether heating"),
        lever_down=Obs("bool", "", 'whether the lever is in the "on" position'),
        on_base=Obs("bool", "", "whether it sits on the base"),
        powered=Obs("bool", "", "always true: appliances are always powered"),
        boil_count=Obs("int", "times", "times it boiled and switched off by itself"),
        off_reason=Obs("str", "", "reason of the latest automatic switch-off: boil / dry / lifted, empty if none"),
        last_off_time=Obs("float", "s", "time of the latest automatic switch-off, -1 if none"),
    )

    def setup(self, info):
        super().setup(info)
        p = self.p
        self.l0, self.l1 = travel(info["lever"], "auto", self.name)
        self.half = (self.l1 - self.l0) / 2
        self.k = p["lever_torque"] / abs(self.half)
        self.s.update(
            heating=False,
            lever_down=False,
            on_base=True,
            powered=False,
            boil_count=0,
            off_reason="",
            last_off_time=-1.0,
            _hold=0.0,
            _dry=0.0,
            _pop=0.0,
        )
        self._spout_setup()
        c = (
            3.0 * 4.0 * self.k * info["dt"] if "lever_damping" in self._bind else None
        )  # 1.5 × the stability floor 2·k·dt, for the stiffer spring-back
        need_stable(f"behaviour {self.name} (ElectricKettle)", info["lever"], 4.0 * self.k, info["dt"], c)
        return dict(lever_spring=self._spring(False), **({"lever_damping": c} if c is not None else {}))

    def _spring(self, down, pop=False):
        mid = (self.l0 + self.l1) / 2
        return (
            self.k * (4.0 if pop else 1.0),
            mid + (1.0 if down else -1.0) * self.half,
        )  # equilibrium on the limit, not pressed into the soft limit

    def _click(self, inp):
        self.f["sound"].emit(
            self.name,
            "click",
            position=list(inp["opening"][0]) if "opening" in inp else None,
            loudness_db=self.p["click_db"],
        )

    def step(self, inp, dt):
        out = super().step(inp, dt)
        self._spout_step(inp, dt, out)
        s, p = self.s, self.p
        x = (inp["lever"] - (self.l0 + self.l1) / 2) / self.half
        down = s["lever_down"]
        if s["_pop"] > 0:  # just sprung back: for a while the spring is stiffer and "down" is ignored
            s["_pop"] -= dt
            new = False
            if s["_pop"] <= 0:
                out["lever_spring"] = self._spring(False)
        else:
            new = x > 0.1 if not down else x >= -0.1
            if new != down:
                out["lever_spring"] = self._spring(new)
                self._click(inp)
        s["lever_down"] = down = new
        s["on_base"] = on_base = inp["base_contact"] > p["contact_min"] if "base_contact" in inp else True
        s["powered"] = True
        reason = ""
        if down:
            if not on_base:
                reason = "lifted"
            else:
                s["_dry"] = s["_dry"] + dt if s["volume_l"] < p["min_l"] else 0.0
                s["_hold"] = s["_hold"] + dt if s["temp_c"] >= p["boil_c"] else 0.0
                reason = "dry" if s["_dry"] >= p["dry_s"] else "boil" if s["_hold"] >= p["boil_hold_s"] else ""
        else:
            # Protection timers require uninterrupted operation.
            s["_hold"] = s["_dry"] = 0.0
        if reason:
            s.update(
                lever_down=False,
                off_reason=reason,
                last_off_time=inp["t"],
                _pop=0.3,
                _hold=0.0,
                _dry=0.0,
                boil_count=s["boil_count"] + (reason == "boil"),
            )
            out["lever_spring"] = self._spring(False, pop=True)
            down = False
            self._click(inp)
        heating = down and on_base and s["volume_l"] > 0
        if heating != s["heating"]:
            s["heating"] = heating
            self.f["heat"].set_power(self.name, p["watts"] if heating else 0.0, self.name)
        out["led"] = [1.0, 1.0, 0.3, 0.1] if heating else 0.0
        return out


# Finger-clip pulse oximeter
@register
class Faucet(Behavior):
    """Tap, water dispenser or press pump. The opening of the valve joint (or a button) sets the flow; the water falls straight down
    from the outlet frame into the container below, or onto the surface it reaches. With dose_l > 0 it is a press pump: one dose per
    press. With from_container the water is drawn from that container and has its temperature."""

    every_s = 0.01
    fields = ("liquid",)
    contract = (
        "A frame `outlet`; a valve or handle joint with limits (closed is the limit nearest to qpos0), or a button."
    )
    inputs = dict(
        outlet=In("frame_pose", "frame of the outlet"),
        valve=In("joint_pos", "valve or handle joint", required=False),
        button=In("observable", "`pressed` of the button", required=False),
    )
    outputs = dict(stream=Out("visible", "the water jet"))
    name_params = ("from_container",)
    params = dict(
        max_rate_lps=(0.1, "L/s", "flow fully open (6 L/min)"),
        temp_c=(15.0, "°C", "water temperature"),
        open_frac=(0.05, "", "no water below this fraction of the valve travel"),
        supply_l=(None, "L", "total supply, None for unlimited"),
        dose_l=(0.0, "L", "water per press of a press pump; 0: water while the button is held"),
        from_container=(None, "", "container the water is drawn from (its name in the liquid field)"),
        fx=(
            False,
            "",
            "publish the running jet to the liquid field for the water_fx render effect (pictures only; off: unchanged)",
        ),
        fx_pattern=(
            "laminar",
            "",
            "water_fx look of the jet: laminar (aerated tap), spray (shower head), bundle (overhead rain)",
        ),
        fx_radius=(0.011, "m", "water_fx outlet radius (aerator or spray face)"),
    )
    observables = dict(
        flowing=Obs("bool", "", "water is coming out"),
        rate_lps=Obs("float", "L/s", "present flow"),
        dispensed_l=Obs("float", "L", "water given so far"),
        supply_l=Obs("float", "L", "supply left, -1 for unlimited"),
        into=Obs("str", "", "container the water falls into, empty when none"),
    )

    watch = ("valve", "button", "outlet")

    def _active(self):
        # Keep sampling an open tap even if it ran dry. A refill need not
        # change the valve. A latched dose can outlive the button press.
        if self.s["flowing"] or self.s["_dose"] > 0 or self.s["_prev"]:
            return True
        return self.v is not None and (self._inp["valve"] - self.v[0]) / (self.v[1] - self.v[0]) > self.p["open_frac"]

    def setup(self, info):
        p = self.p
        if "valve" not in self._bind and "button" not in self._bind:
            raise BindingError(f"behaviour {self.name} (Faucet): bind valve or button")
        self._outlet_body = info["outlet"].get("body")
        self.v = travel(info["valve"], "auto", self.name) if "valve" in info else None
        self.s.update(
            flowing=False,
            rate_lps=0.0,
            dispensed_l=0.0,
            supply_l=-1.0 if p["supply_l"] is None else float(p["supply_l"]),
            into="",
            _dose=0.0,
            _prev=False,
        )

    def step(self, inp, dt):
        s, p, lq = self.s, self.p, self.f["liquid"]
        rate = 0.0
        if self.v:
            f = (inp["valve"] - self.v[0]) / (self.v[1] - self.v[0])
            if f > p["open_frac"]:
                rate = p["max_rate_lps"] * min((f - p["open_frac"]) / (1 - p["open_frac"]), 1.0)
        if "button" in inp:
            b = bool(inp["button"])
            if p["dose_l"] > 0:
                if b and not s["_prev"]:
                    s["_dose"] += p["dose_l"]
            elif b:
                rate = p["max_rate_lps"]
            s["_prev"] = b
        lit = rate * dt
        if s["_dose"] > 0:
            lit = min(s["_dose"], p["max_rate_lps"] * dt)
            s["_dose"] -= lit
        if s["supply_l"] >= 0:
            lit = min(lit, s["supply_l"])
        temp = p["temp_c"]
        if p["from_container"] and lit > 0:
            temp = lq.temp(p["from_container"])
            lit = lq.remove(p["from_container"], lit)
        if lit > 0:
            if s["supply_l"] >= 0:
                s["supply_l"] -= lit
            s["dispensed_l"] += lit
            s["into"] = (
                lq.stream(inp["outlet"][0], lit, temp, source=p["from_container"], outlet_body=self._outlet_body) or ""
            )
        s["flowing"], s["rate_lps"] = lit > 0, lit / dt
        if p["fx"]:  # render-only record for water_fx; not part of the physical state
            jets = lq.__dict__.setdefault("jets", {})
            if lit > 0:
                jets[self.name] = dict(
                    top=[float(x) for x in inp["outlet"][0]],
                    rate_lps=lit / dt,
                    temp_c=float(temp),
                    into=s["into"],
                    pattern=p["fx_pattern"],
                    radius=float(p["fx_radius"]),
                )
            else:
                jets.pop(self.name, None)
        return dict(stream=lit > 0)


def necked_retained(R, H, r_m, h_n, tilt, n=48):
    """Largest volume (m³) the body of a narrow-necked bottle still holds at tilt (rad, 0 is opening up). The body is a straight cylinder
    of radius R and inner height H; the mouth is on the axis, its rim h_n above the top of the body, mouth radius r_m. The surface is
    the horizontal plane through the lowest point of the rim; water in the neck and shoulder is not counted (1–3% conservative).
    Body coordinates: z along the axis from the bottom, x towards the side the mouth tilts down to. The height of point (x, z) is
    z·cosθ − x·sinθ and the lowest rim point is (r_m, H + h_n), so the wet part of each cross section is the circular segment
    x > x0(z) = (z·cosθ − h0) / sinθ, integrated numerically along z (midpoint rule with n slices; error below 0.2% for n=48)."""
    if tilt <= 1e-4:
        return math.pi * R * R * H
    st, ct = math.sin(tilt), math.cos(tilt)
    if st < 1e-6:
        return 0.0
    h0 = (H + h_n) * ct - r_m * st
    dz = H / n
    v = 0.0
    for i in range(n):
        x0 = ((i + 0.5) * dz * ct - h0) / st
        if x0 <= -R:
            v += math.pi * R * R
        elif x0 < R:
            v += R * R * math.acos(x0 / R) - x0 * math.sqrt(R * R - x0 * x0)
    return v * dz


@register
class NeckedFlask(LiquidContainer):
    """Narrow-necked bottle (vacuum flask liner): holding, keeping warm and pouring go through the liquid and heat fields as in
    LiquidContainer; only the geometry differs:
    · how much it holds follows "straight body + narrow mouth on the axis" (necked_retained): half a bottle pours only when tilted nearly
      horizontal, where the straight-cylinder model pours at 60°;
    · water falls vertically from the lowest point of the rim (mouth radius mouth_radius), and water poured into it from another
      container is caught only within the mouth radius;
    · the flow limit q_max is the average of the glugging pour from a narrow mouth.
    Stoppered (closed true) no water comes out and heat loss uses closed_loss_w_per_k; open it uses loss_w_per_k. Water poured out
    carries the bottle's contents and temperature (the liquid field's stream)."""

    contract = (
        "The container needs a frame opening: origin at the centre of the rim, z axis pointing out of the mouth. The cavity is "
        '"straight body (radius, height) + narrow neck (mouth_radius, neck_height)"; the distance from the top of the body to the '
        "rim is neck_height. The stopper connects through the closed port (seated of SeatedLid / PressFitPlug, engaged of ThreadedCap)."
    )
    params = dict(
        LiquidContainer.params,
        capacity_l=(2.0, "L", "capacity (of the body, the neck not counted)"),
        radius=(0.052, "m", "inner radius of the body"),
        height=(0.236, "m", "inner height of the body"),
        mouth_radius=(0.019, "m", "inner radius of the mouth"),
        neck_height=(0.056, "m", "height from the top of the body to the rim"),
        c_dry=(380.0, "J/K", "heat capacity of the empty liner"),
        loss_w_per_k=(0.6, "W/K", "heat loss coefficient with the mouth open"),
        closed_loss_w_per_k=(0.058, "W/K", "heat loss coefficient when stoppered"),
        q_max=(0.06, "L/s", "largest outflow"),
    )
    observables = dict(
        LiquidContainer.observables,
        pour_start_deg=Obs("float", "°", "tilt at which water starts to pour for the current amount (180 when empty)"),
    )
    FIELD_TILT = math.radians(80.0)  # upper limit of the tilt reported to the liquid field: see the note in setup

    def setup(self, info):
        p = self.p
        if math.pi * p["radius"] ** 2 * p["height"] * 1e3 < p["capacity_l"] * 0.999:
            raise BindingError(
                f"behaviour {self.name}: capacity {p['capacity_l']} L is larger than the body volume from radius/height "
                f"{math.pi * p['radius'] ** 2 * p['height'] * 1e3:.3f} L"
            )
        if not 0 < p["mouth_radius"] <= p["radius"]:
            raise BindingError(f"behaviour {self.name}: mouth_radius must be between 0 and radius")
        # The container is registered in the liquid field by its mouth: the radius is the mouth's (catching and pouring points use it), and
        # the inner height is a very large fake value so the liquid field's own straight-cylinder pouring never triggers (it thinks the
        # container holds 3 times its capacity); all pouring is computed here with the necked-bottle geometry. The tilt reported to the
        # liquid field is capped at 80° (beyond 89° its formula would pour everything out).
        h_fake = 3.0 * p["capacity_l"] * 1e-3 / (math.pi * p["mouth_radius"] ** 2)
        self.f["liquid"].add_container(
            self.name,
            p["capacity_l"],
            p["mouth_radius"],
            h_fake,
            p["volume_l"],
            p["temp_c"],
            p["c_dry"],
            p["loss_w_per_k"],
            p["q_max"],
            p["drain"],
            body=info["opening"]["body"],
        )
        self.f["liquid"].static[self.name]["external_pour"] = True
        self.lid0 = travel(info["lid"], "auto", self.name)[0] if "lid" in info else None
        self.s.update(
            volume_l=p["volume_l"],
            fill_frac=p["volume_l"] / p["capacity_l"],
            temp_c=p["temp_c"],
            too_hot=p["volume_l"] > 0 and p["temp_c"] > p["hot_c"],
            tilt_deg=0.0,
            pouring=False,
            closed=False,
            poured_out_l=0.0,
            received_l=0.0,
            drunk_l=0.0,
            pour_start_deg=180.0,
            _pv=-1.0,
        )
        self._mix()
        self._pose(info["opening"]["pos"], info["opening"]["mat"][:, 2])

    def _pose(self, pos, ax):
        """Report the mouth pose to the liquid field (tilt capped) and to the heat field (position of the bottom). Returns the real tilt (rad)."""
        p = self.p
        tilt = math.acos(max(-1.0, min(1.0, float(ax[2]))))
        axf = ax
        if tilt > self.FIELD_TILT:
            hn = math.hypot(ax[0], ax[1])
            s, c = math.sin(self.FIELD_TILT), math.cos(self.FIELD_TILT)
            axf = (ax[0] / hn * s, ax[1] / hn * s, c) if hn > 1e-9 else (s, 0.0, c)
        self.f["liquid"].set_pose(self.name, pos, axf)
        d = p["height"] + p["neck_height"]
        self.f["heat"].set_pos(self.name, [pos[0] - d * ax[0], pos[1] - d * ax[1], pos[2] - d * ax[2]])
        return tilt

    def _pour_start(self, v):
        """Tilt (degrees) at which water starts to pour for amount v (L): bisection on necked_retained."""
        p = self.p
        if v <= 1e-6:
            return 180.0
        lo, hi = 0.0, math.pi
        for _ in range(18):
            mid = (lo + hi) / 2
            if necked_retained(p["radius"], p["height"], p["mouth_radius"], p["neck_height"], mid, 24) * 1e3 < v:
                hi = mid
            else:
                lo = mid
        return math.degrees(hi)

    def step(self, inp, dt):
        s, p, lq = self.s, self.p, self.f["liquid"]
        pos, R = inp["opening"]
        ax = R[:, 2]
        tilt = self._pose(pos, ax)
        closed = self._closed(inp)
        if closed != s["closed"]:
            lq.set_closed(self.name, closed)
            self.f["heat"].link(
                self.name, self.f["heat"].p["ambient"], p["closed_loss_w_per_k"] if closed else p["loss_w_per_k"]
            )
        c = lq.s["c"][self.name]
        pouring = False
        if c["V"] > 0 and not closed and tilt > 0.05:
            excess = c["V"] - necked_retained(p["radius"], p["height"], p["mouth_radius"], p["neck_height"], tilt) * 1e3
            if excess > 1e-7:
                q = min(excess, max(excess * dt / lq.p["tau"], 1e-5), p["q_max"] * dt)
                hn = math.hypot(ax[0], ax[1])
                e = (
                    p["mouth_radius"] + 0.005
                )  # 5 mm beyond the lowest rim point (same convention as the liquid field's straight-cylinder pouring)
                pp = (
                    pos
                    if hn < 1e-6
                    else [pos[0] + ax[0] / hn * e * ax[2], pos[1] + ax[1] / hn * e * ax[2], pos[2] - e * hn]
                )
                T = lq.temp(self.name)
                lq.remove(self.name, q)
                c["out_l"] += q
                lq.stream(pp, q, T, source=self.name)
                pouring = True
        c["pouring"] = pouring
        T = lq.temp(self.name)
        if (
            abs(c["V"] - s["_pv"]) > 2e-3
        ):  # recompute the pour start angle only after the amount changed by more than 2 mL
            s["_pv"] = c["V"]
            s["pour_start_deg"] = round(self._pour_start(c["V"]), 1)
        s.update(
            volume_l=c["V"],
            fill_frac=c["V"] / p["capacity_l"],
            temp_c=T,
            too_hot=c["V"] > 1e-4 and T > p["hot_c"],
            tilt_deg=math.degrees(tilt),
            pouring=pouring,
            closed=closed,
            poured_out_l=c["out_l"],
            received_l=c["in_l"],
        )
        self._mix()
        return dict(level=round(s["fill_frac"], 2), steam=c["V"] > 1e-3 and T > p["steam_c"] and not closed)

"""Care for physical devices."""

import copy
import math

import numpy as np

from ..core import (
    Behavior,
    BindingError,
    G,
    In,
    Obs,
    Out,
    _deg,
    _frac,
    _init,
    _local,
    _tilt,
    register,
    travel,
)
from .constants import _BLISTER_IGNORE_N


@register
class AimThermometer(Behavior):
    """Infrared forehead thermometer: pull the trigger and after measure_s the screen shows the temperature of the target the probe is
    aimed at.
    "Aimed" is a geometric condition: the origin of the target frame lies on the probe's optical axis (off by at most spot_r), the
    distance along the axis is between dist_min and dist_max, and the angle between the axis and the target normal (z axis of the target
    frame, pointing out) is below max_angle_deg.
    Two modes (mode joint; body mode when unbound):
        body: when the target is a person (body in kinds) it shows the body temperature; display range body_lo–body_hi, Lo below and
        Hi above. Not aimed at any target, or too far away, it reads the ambient temperature and shows Lo.
        object: shows the target's surface temperature (a person's forehead surface = body temperature − skin_offset_c), range 0–100.
    Target temperature: if sources binds a public state quantity of the same name (temp_c of a cup) it is read; otherwise the number in
    values, which the command set(target=name, value=temperature) changes. The resident's body temperature is set this way by the resident side
    (the same convention as Display's set).
    The screen switches off hold_s seconds after a reading. Backlight: in body mode normally green, orange from fever_c, red from high_c;
    white in object mode."""

    every_s = 0.01
    contract = (
        "The gun needs a trigger joint (with limits and return spring) and a frame probe (origin at the front face of the probe, z "
        "axis the measuring direction). Targets are a set of frames {name: frame}: origin on the measured surface, z axis its outward "
        "normal (the resident's forehead, the water surface in a cup). Optional: a mode slide joint (the end far from qpos0 is object "
        "mode), and seat frames on the gun and the dock (public docked)."
    )
    inputs = dict(
        trigger=In("joint_pos", "trigger joint"),
        probe=In("frame_pose", "probe frame, z axis is the optical axis"),
        targets=In("frame_pose", "{target name: frame of the measured surface}", many=True),
        covers=In(
            "mesh_ray_distance",
            "distance from the measured surface along its outward normal to an obstruction",
            required=False,
            many=True,
        ),
        sources=In(
            "observable", "{target name: public state quantity giving its temperature}", required=False, many=True
        ),
        mode=In("joint_pos", "mode slide joint", required=False),
        seat=In("frame_pose", "seat frame on the gun", required=False),
        dock=In("frame_pose", "seat frame on the dock", required=False),
        t=In("time"),
    )
    outputs = dict(
        screen=Out("text", "text on the LCD"),
        backlight=Out("emission", "screen backlight [brightness, r, g, b]"),
        screen_image=Out(
            "image",
            "LCD picture (seven-segment digits with body/object and battery icons): the output is the path of a "
            "freshly drawn image, relative to the repository; not output when parameter lcd_images is false",
        ),
    )
    params = dict(
        values=(
            {},
            "°C",
            "{target name: temperature}: body temperature for a person, surface temperature for an object; used for targets without sources",
        ),
        kinds=({}, "", "{target name: body / object}, body if not given"),
        dist_min=(0.01, "m", "nearest measuring distance"),
        dist_max=(0.05, "m", "farthest measuring distance (forehead thermometer manuals usually say 1–5 cm)"),
        max_angle_deg=(20.0, "°", "largest angle between optical axis and surface normal"),
        spot_r=(0.015, "m", "largest distance of the optical axis from the target point"),
        measure_s=(0.5, "s", "time from pulling the trigger to the reading"),
        hold_s=(15.0, "s", "how long a reading is shown before the screen switches off"),
        pull_frac=(0.7, "", "trigger travel above this counts as pulled"),
        release_frac=(0.3, "", "below this counts as released"),
        body_lo=(32.0, "°C", "lower display limit in body mode"),
        body_hi=(42.9, "°C", "upper display limit in body mode"),
        fever_c=(37.3, "°C", "from this the backlight turns orange (low fever)"),
        high_c=(38.0, "°C", "from this the backlight turns red"),
        skin_offset_c=(
            2.4,
            "°C",
            "how much lower the forehead surface is than body temperature (object mode aimed at a person)",
        ),
        ambient_c=(24.0, "°C", "temperature read when not aimed at any target"),
        lcd_images=(
            True,
            "",
            "whether to output the seven-segment picture (needs PIL; pictures are cached with the run-time files)",
        ),
        far_m=(
            0.30,
            "m",
            'only targets within this distance along the optical axis count as "aimed at" (to give reasons such as too_far)',
        ),
    )
    observables = dict(
        text=Obs("str", "", "text shown on the screen now, empty when off"),
        on=Obs("bool", "", "whether the screen is lit"),
        measuring=Obs("bool", "", "whether a measurement is in progress"),
        mode=Obs("str", "", "body or object"),
        last_reading=Obs("float", "°C", "most recent valid reading, 0 if none"),
        last_mode=Obs("str", "", "mode when the most recent measurement finished"),
        last_target=Obs("str", "", "target of the most recent measurement, empty if not aimed at any"),
        last_error=Obs(
            "str",
            "",
            "why the most recent measurement was invalid: empty (valid) / no_target / too_far / too_close / off_axis / angle / covered / lo / hi",
        ),
        reading_count=Obs("int", "times", "number of valid readings"),
        miss_count=Obs("int", "times", "number of invalid measurements"),
        pull_count=Obs("int", "times", "number of trigger pulls"),
        fever=Obs("bool", "", "whether the most recent valid body reading reached fever_c"),
        docked=Obs("bool", "", "whether the gun sits in its dock (always false without seat/dock bindings)"),
        aim_target=Obs("str", "", "target the optical axis points at now (regardless of distance), empty if none"),
        aim_dist_mm=Obs("float", "mm", "current distance to it, -1 if none"),
        aim_ok=Obs("bool", "", "whether pulling the trigger now gives a valid reading"),
        readings=Obs(
            "list", "", "each measurement: [time s, target, mode, reading °C (None if invalid), screen text, reason]"
        ),
    )

    def setup(self, info):
        p = self.p
        if not isinstance(info["targets"], dict):
            raise BindingError(f"behaviour {self.name} (AimThermometer): targets must be a dict {{target name: frame}}")
        self.names = list(info["targets"])
        bad = (set(p["values"]) | set(p["kinds"]) | set(info.get("sources", {})) | set(info.get("covers", {}))) - set(
            self.names
        )
        if bad:
            raise BindingError(
                f"behaviour {self.name} (AimThermometer): {sorted(bad)} in values/kinds/sources are not in targets; existing targets: {self.names}"
            )
        self.rest, self.end = travel(info["trigger"], "auto", self.name)
        self._lcd_key, self._lcd_path = (
            None,
            None,
        )  # cache of the picture file (determined by text and mode, not snapshotted)
        self.mode = travel(info["mode"], "auto", self.name) if "mode" in info else None
        if ("seat" in info) != ("dock" in info):
            raise BindingError(f"behaviour {self.name} (AimThermometer): bind both seat and dock or neither")
        self.s.update(
            text="",
            on=False,
            measuring=False,
            mode="body",
            last_reading=0.0,
            last_mode="",
            last_target="",
            last_error="",
            reading_count=0,
            miss_count=0,
            pull_count=0,
            fever=False,
            docked=False,
            aim_target="",
            aim_dist_mm=-1.0,
            aim_ok=False,
            readings=[],
            _vals={k: float(v) for k, v in p["values"].items()},
            _pulled=False,
            _done=-1.0,
            _off=-1.0,
            _light=[0.0, 0.0, 0.0, 0.0],
        )

    # A ray is irrelevant until the probe has a geometrically valid
    # target. Once aimed, sample it on every deadline, even at rest:
    # an occluder can move independently of the probe and target.
    watch = ("trigger", "probe", "targets", "sources", "mode", "seat", "dock")

    def _active(self):
        return self.s["on"] or self.s["measuring"] or self._inp.get("covers") is not None

    def _needs_cover(self, inp):
        # Only the best geometrically valid target can be occluded. Ignore
        # the last sample's cover result when deciding whether to trace.
        return not self._aim({"probe": inp["probe"], "targets": inp["targets"]})[2]

    _read_if = {"covers": (("probe", "targets"), _needs_cover)}

    # ---- geometry
    def _aim(self, inp):
        """Who the optical axis points at: returns (target name or '', distance along the axis, reason). An empty reason means a valid
        reading is possible at this moment."""
        p = self.p
        o, R = inp["probe"]
        b = R[:, 2]
        best = None
        for name, (q, Rq) in inp["targets"].items():
            v = q - o
            along = float(v @ b)
            if along <= 0 or along > p["far_m"]:
                continue
            lat = float(np.linalg.norm(v - along * b))
            if lat > max(3 * p["spot_r"], 0.35 * along):  # not pointing at it at all
                continue
            if best is None or along < best[1]:
                ang = math.degrees(math.acos(max(-1.0, min(1.0, float(-(b @ Rq[:, 2]))))))
                best = (name, along, lat, ang)
        if best is None:
            return "", -1.0, "no_target"
        name, along, lat, ang = best
        why = (
            "too_far"
            if along > p["dist_max"]
            else "too_close"
            if along < p["dist_min"]
            else "off_axis"
            if lat > p["spot_r"]
            else "angle"
            if ang > p["max_angle_deg"]
            else ""
        )
        if not why and 0 <= inp.get("covers", {}).get(name, -1.0) <= p["dist_max"]:
            why = "covered"
        return name, along, why

    def _temp(self, name, inp):
        if "sources" in inp and name in inp["sources"]:
            return float(inp["sources"][name])
        return self.s["_vals"].get(name)

    def _finish(self, inp, t):
        s, p = self.s, self.p
        name, along, why = self._aim(inp)
        mode = s["mode"]
        val = None
        if not why:
            raw = self._temp(name, inp)
            if raw is None:
                why = "no_target"  # the target gives no temperature
            else:
                kind = p["kinds"].get(name, "body")
                val = raw - p["skin_offset_c"] if (mode == "object" and kind == "body") else raw
        if why:
            val_show = p["ambient_c"]  # no target measured: it reads the surroundings
        else:
            val_show = val
        lo, hi = (p["body_lo"], p["body_hi"]) if mode == "body" else (0.0, 100.0)
        if val_show < lo:
            text, why = "Lo", why or "lo"
        elif val_show > hi:
            text, why = "Hi", why or "hi"
        elif why:  # object mode not aimed: shows the ambient temperature, but it is not a valid reading
            text = f"{val_show:.1f}"
        else:
            text = f"{val_show:.1f}"
        ok = not why
        s.update(
            text=text, on=True, measuring=False, last_mode=mode, last_target=name, last_error=why, _off=t + p["hold_s"]
        )
        if ok:
            s["last_reading"] = round(float(val_show), 1)
            s["reading_count"] += 1
            if mode == "body":
                s["fever"] = val_show >= p["fever_c"]
        else:
            s["miss_count"] += 1
        if mode == "body" and ok:
            col = (
                (0.95, 0.15, 0.10)
                if val_show >= p["high_c"]
                else (1.0, 0.55, 0.10)
                if val_show >= p["fever_c"]
                else (0.30, 0.95, 0.45)
            )
        else:
            col = (0.85, 0.90, 0.95)
        s["_light"] = [1.0, *col]
        s["readings"].append([round(t, 3), name, mode, round(float(val_show), 1) if ok else None, text, why])
        del s["readings"][:-60]

    def step(self, inp, dt):
        s, p, t = self.s, self.p, inp["t"]
        if self.mode:
            s["mode"] = "object" if _frac(inp["mode"], self.mode[0], self.mode[1]) > 0.5 else "body"
        if "seat" in inp:
            (a, Ra), (b, _) = inp["seat"], inp["dock"]
            s["docked"] = bool(np.linalg.norm(a - b) < 0.004 and Ra[2, 2] > 0.97)
        name, along, why = self._aim(inp)
        s.update(
            aim_target=name,
            aim_dist_mm=round(along * 1000, 1) if name else -1.0,
            aim_ok=not why and self._temp(name, inp) is not None,
        )
        f = _frac(inp["trigger"], self.rest, self.end)
        if f > p["pull_frac"] and not s["_pulled"]:
            s["_pulled"] = True
            s["pull_count"] += 1
            if not s["measuring"]:
                s.update(measuring=True, on=True, text="---", _done=t + p["measure_s"], _light=[0.6, 0.85, 0.90, 0.95])
        elif f < p["release_frac"]:
            s["_pulled"] = False
        if s["measuring"] and t >= s["_done"]:
            self._finish(inp, t)
        elif s["on"] and not s["measuring"] and t >= s["_off"]:
            s.update(on=False, text="", _light=[0.0, 0.0, 0.0, 0.0])
        out = dict(screen=s["text"], backlight=list(s["_light"]))
        if p["lcd_images"]:
            key = (s["text"], s["mode"] if s["text"] else "")
            if key != self._lcd_key:
                self._lcd_key = key
                try:
                    from robocare.render.device_screens import thermometer_screen_file

                    self._lcd_path = thermometer_screen_file(*key) if key[0] else thermometer_screen_file("")
                except Exception:  # no PIL or font: only the text output remains
                    self._lcd_path = None
            if self._lcd_path:
                out["screen_image"] = self._lcd_path
        return out

    def command(self, verb, inp, target=None, value=None, **kw):
        if verb == "set":  # the resident side (or a scene script) sets a target's temperature
            if target is None and len(self.names) == 1:
                target = self.names[0]
            if target not in self.names:
                return dict(ok=False, reason=f"no target {target!r}; existing: {self.names}")
            self.s["_vals"][target] = float(value)
            return dict(ok=True)
        return super().command(verb, inp)


@register
class AirPump(Behavior):
    """The air pump of a pump-action thermos. As the button travels down, water is pressed out of the `source` container in proportion
    (one full stroke gives dose_l); it falls straight down from `outlet` into the container below, or is spilt when nothing catches it,
    at the temperature of the source. Nothing comes out on the return stroke. It works only with the top lid closed, the inner stopper
    seated and the water above the end of the dip tube. The lock ring has no effect here: when locked, its lug really blocks the button."""

    every_s = 0.004
    fields = ("liquid",)
    contract = (
        "A slide joint for the pump button (with limits and a return spring) and a frame `outlet` at the spout; `source` names a container "
        "of the liquid field. Optional: the lid joint (not closed: air leaks, no water), the frames of the stopper and its seat (further "
        "apart than seat_tol: not seated), the lock ring joint (only to report `locked`)."
    )
    inputs = dict(
        pump=In("joint_pos", "pump button joint"),
        outlet=In("frame_pose", "frame of the spout"),
        lid=In("joint_pos", "top lid joint", required=False),
        stopper=In("frame_pose", "frame `seat` on the stopper", required=False),
        seat=In("frame_pose", "frame `stopper_seat` on the neck", required=False),
        lock=In("joint_pos", "lock ring joint", required=False),
        t=In("time"),
    )
    outputs = dict(
        stream=Out("visible", "water from the spout"), steam=Out("visible", "steam while hot water comes out")
    )
    name_params = ("source",)
    params = dict(
        source=(None, "", "container the water is drawn from (its name in the liquid field; required)"),
        jet_radius=(0.0, "m", "spout inner radius for a visible water jet, zero disables it"),
        dose_l=(0.07, "L", "water per full stroke (60 to 100 mL on a real 3 L pump thermos)"),
        dead_frac=(0.1, "", "the first part of the stroke only compresses air"),
        min_l=(0.05, "L", "below this the dip tube does not reach the water"),
        press_frac=(0.9, "", "stroke fraction counted as a full press"),
        release_frac=(0.1, "", "below this the button counts as released"),
        lid_tol=(0.05, "rad", "the lid counts as closed within this of its closed position"),
        seat_tol=(0.008, "m", "the stopper counts as seated within this of its seat"),
        lock_open_frac=(0.5, "", "the lock ring counts as open beyond this fraction of its travel"),
        steam_c=(70.0, "°C", "steam shows above this temperature"),
    )
    observables = dict(
        stroke_frac=Obs("float", "", "present stroke fraction, 0 to 1"),
        press_count=Obs("int", "times", "full presses"),
        dispensed_l=Obs("float", "L", "water pressed out so far"),
        last_dose_l=Obs("float", "L", "water of the last press (down to release)"),
        caught_l=Obs("float", "L", "water that fell into a container"),
        missed_l=Obs("float", "L", "water that was spilt"),
        flowing=Obs("bool", "", "water is coming out now"),
        into=Obs("str", "", "container the last water fell into, empty when spilt"),
        temp_c=Obs("float", "°C", "temperature of the last water"),
        sealed=Obs("bool", "", "lid closed and stopper seated (pressure can build)"),
        locked=Obs("bool", "", "lock ring in the locked position (always false without a lock ring)"),
        dry_count=Obs("int", "times", "full presses that gave no water (empty, or not sealed)"),
        log=Obs("list", "", "per press: [release time s, water L, container it fell into, temperature °C]"),
    )

    watch = tuple(role for role in inputs if role != "t")

    def _active(self):
        # A steady pump cannot dispense a second dose. Finish the stream on its next tick.
        return self.s["flowing"] or self.s.get("_jet") is not None

    def setup(self, info):
        p = self.p
        if not p["source"]:
            raise BindingError(
                f"behaviour {self.name} (AirPump): parameter source is required (the name of the thermos's LiquidContainer)"
            )
        if p["source"] not in self.f["liquid"].s["c"]:
            raise BindingError(
                f"behaviour {self.name} (AirPump): the liquid field has no container {p['source']!r}; its LiquidContainer must come before "
                f"this behaviour. Known: {sorted(self.f['liquid'].s['c'])}"
            )
        if ("stopper" in info) != ("seat" in info):
            raise BindingError(f"behaviour {self.name} (AirPump): bind both stopper and seat, or neither")
        self.rest, self.end = travel(info["pump"], "auto", self.name)
        self.lid0 = travel(info["lid"], "auto", self.name)[0] if "lid" in info else None
        self.lock = travel(info["lock"], "auto", self.name) if "lock" in info else None
        self.s.update(
            _jet=None,
            stroke_frac=0.0,
            press_count=0,
            dispensed_l=0.0,
            last_dose_l=0.0,
            caught_l=0.0,
            missed_l=0.0,
            flowing=False,
            into="",
            temp_c=0.0,
            sealed=True,
            locked=self.lock is not None,
            dry_count=0,
            log=[],
            _peak=0.0,
            _stroke=0.0,
            _full=False,
            _busy=False,
            _into="",
        )

    def _publish_jet(self, jet):
        # The renderer consumes the field's jets. Save the same instantaneous
        # flow in the behaviour so restoring a mid-stroke snapshot redraws it.
        jets = self.f["liquid"].__dict__.setdefault("jets", {})
        self.s["_jet"] = jet
        if jet is None:
            jets.pop(self.name, None)
        else:
            jets[self.name] = jet

    def restore_state(self, st):
        self.s.clear()
        self.s.update(copy.deepcopy(st))
        if self.p["jet_radius"] > 0:
            self._publish_jet(self.s.get("_jet"))

    def step(self, inp, dt):
        s, p, lq = self.s, self.p, self.f["liquid"]
        f = _frac(inp["pump"], self.rest, self.end)
        s["stroke_frac"] = f
        sealed = True
        if self.lid0 is not None:
            sealed = abs(inp["lid"] - self.lid0) < p["lid_tol"]
        if "stopper" in inp:
            sealed = sealed and float(np.linalg.norm(inp["stopper"][0] - inp["seat"][0])) < p["seat_tol"]
        s["sealed"] = sealed
        if self.lock:
            s["locked"] = _frac(inp["lock"], self.lock[0], self.lock[1]) < p["lock_open_frac"]
        lit = 0.0
        if not s["_busy"]:
            s["_peak"] = min(s["_peak"], f)  # between presses the peak follows the button back
        if f > s["_peak"]:
            a, b = max(s["_peak"], p["dead_frac"]), max(f, p["dead_frac"])
            s["_peak"] = f
            s["_busy"] = True
            want = p["dose_l"] * (b - a) / (1.0 - p["dead_frac"])
            if want > 0 and sealed:
                lit = lq.remove(p["source"], min(want, max(lq.volume(p["source"]) - p["min_l"], 0.0)))
        if lit > 0:
            T = lq.temp(p["source"])
            got, accepted = lq.transfer(inp["outlet"][0], lit, T, source=p["source"])
            s["dispensed_l"] += lit
            s["_stroke"] += lit
            s["temp_c"] = T
            s["into"] = s["_into"] = got or ""
            s["caught_l"] += accepted
            s["missed_l"] += lit - accepted
        if f > p["press_frac"] and not s["_full"]:
            s["_full"] = True
            s["press_count"] += 1
        if f < p["release_frac"] and s["_busy"]:
            if s["_full"] and s["_stroke"] < 1e-6:
                s["dry_count"] += 1
            if s["_full"] or s["_stroke"] > 0:
                s["last_dose_l"] = s["_stroke"]
                s["log"].append([round(inp["t"], 3), round(s["_stroke"], 5), s["_into"], round(s["temp_c"], 1)])
                del s["log"][:-50]
            # On release the peak is set to the present stroke, not to 0: with release_frac above dead_frac every step of the return
            # stroke would otherwise count as a new press from 0 and give water again (one press gave 154 mL instead of 70 mL).
            s.update(_peak=f, _stroke=0.0, _full=False, _busy=False, _into="")
        s["flowing"] = lit > 0
        if p["jet_radius"] > 0 and lit > 0:
            self._publish_jet(
                dict(
                    top=[float(x) for x in inp["outlet"][0]], into=s["into"], rate_lps=lit / dt, radius=p["jet_radius"]
                )
            )
        elif s.get("_jet") is not None:
            self._publish_jet(None)
        return dict(stream=lit > 0, steam=lit > 0 and s["temp_c"] > p["steam_c"])


@register
class BedHandset(Behavior):
    """Electric bed handset: while a key is held, the matching bed section moves that way at a fixed speed and stops on release (it
    changes the target of the position actuator the bed already has); it stops at the limits."""

    every_s = 0.01
    contract = (
        "Each key of the handset needs its own button joint (each with a SpringReturnButton), key names written <axis>_up / "
        "<axis>_down; each adjustable axis of the bed needs a joint and a position actuator holding it (<prefix>_<joint>_hold added by S.hold)."
    )
    inputs = dict(
        buttons=In("observable", "{'<axis>_up' or '<axis>_down': pressed of the button}", many=True),
        joints=In("joint_pos", "{axis: bed joint}", many=True),
        presets=In("observable", "flat and chair keys on the eight-key handset", many=True, required=False),
    )
    outputs = dict(actuators=Out("actuator_target", "{axis: position actuator holding that joint}", many=True))
    params = dict(
        speeds=(
            {"backrest": 0.05, "knee": 0.04, "height": 0.017},
            "rad/s or m/s",
            "speed of each axis (backrest about 2.9°/s, knee about 2.3°/s, height 1.7 cm/s)",
        ),
        default_speed=(0.04, "rad/s or m/s", "used for axes not in speeds"),
        limits=({}, "rad or m", "{axis: [lower, upper]}, joint limits if not given"),
        lead=(
            0.03,
            "rad or m",
            "how far the target may lead the actual position at most (so it does not pile up when a section is blocked)",
        ),
    )
    observables = dict(
        moving=Obs("str", "", "action in progress (such as backrest_up), empty if none"),
        targets=Obs("dict", "rad or m", "target position of each axis"),
        positions=Obs("dict", "rad or m", "actual position of each axis"),
        powered=Obs("bool", "", "always true: appliances are always powered"),
        travel_s=Obs("float", "s", "total running time"),
    )

    watch = ("buttons", "joints", "presets")

    def _active(self):
        # Holding a key integrates the target even if the bed has not moved.
        return any(self._inp["buttons"].values()) or any((self._inp.get("presets") or {}).values())

    def setup(self, info):
        p = self.p
        b, j, a = self._bind["buttons"], self._bind["joints"], self._bind["actuators"]
        if not all(isinstance(x, dict) for x in (b, j, a)) or set(j) != set(a):
            raise BindingError(
                f"behaviour {self.name} (BedHandset): buttons, joints and actuators must all be dicts, with the same axis names in joints and actuators"
            )
        self.fn = {}
        for k in b:
            ax, _, d = k.rpartition("_")
            if ax not in j or d not in ("up", "down"):
                raise BindingError(
                    f"behaviour {self.name} (BedHandset): key name {k!r} must be <axis>_up or <axis>_down (axis: one of {sorted(j)})"
                )
            self.fn[k] = (ax, 1.0 if d == "up" else -1.0)
        self.lim = {ax: tuple(p["limits"].get(ax, info["joints"][ax]["range"])) for ax in j}
        self.s.update(
            moving="",
            targets={ax: info["actuators"][ax]["ctrl"] for ax in j},
            positions={ax: info["joints"][ax]["pos"] for ax in j},
            powered=False,
            travel_s=0.0,
        )

    def step(self, inp, dt):
        s, p = self.s, self.p
        s["positions"] = pos = inp["joints"]
        s["powered"] = True
        out, moving = {}, ""
        buttons = inp["buttons"]
        held = [name for name, on in (inp.get("presets") or {}).items() if on]
        if held:
            # The chair glyph bends both sections at unchanged lift height.
            # Use the room's semi-reclined back angle and half knee travel.
            buttons = {}
            if len(held) == 1 and not any(inp["buttons"].values()):
                for ax in ("backrest", "knee"):
                    if ax not in self.lim:
                        continue
                    lo, hi = self.lim[ax]
                    chair = math.radians(45) if ax == "backrest" else (lo + hi) / 2
                    goal = max(lo, min(hi, chair if held[0] == "chair" else 0.0))
                    delta = goal - s["targets"][ax]
                    speed = p["speeds"].get(ax, p["default_speed"])
                    if abs(delta) > speed * dt / 2:
                        buttons[ax + ("_up" if delta > 0 else "_down")] = True
        for k, v in buttons.items():
            if not v:
                continue
            ax, d = self.fn[k]
            lo, hi = self.lim[ax]
            t = s["targets"][ax] + d * p["speeds"].get(ax, p["default_speed"]) * dt
            t = min(max(t, lo, pos[ax] - p["lead"]), hi, pos[ax] + p["lead"])
            if t != s["targets"][ax]:
                s["targets"][ax] = out[ax] = t
                moving = held[0] if held else k
        if moving:
            s["travel_s"] += dt
        s["moving"] = moving
        return dict(actuators=out) if out else None


def _needs_blister_poses(pressure):
    # Use the same comparison as the per-presser loop, even for NaN or no pressers.
    return not all(force <= _BLISTER_IGNORE_N for force in pressure.values())


@register
class BlisterPop(Behavior):
    """A blister card: each cell holds one pill welded to the card. When something (the pick tool's pin, a finger) presses on the dome
    of a cell with a contact force above force_n for hold_s, that cell's foil breaks: the pill's weld switches off (the pill falls
    through the hole in the card by gravity) and the look changes to a crushed dome and torn foil. Breaking is permanent (kept in
    snapshots)."""

    every_s = 0.0
    contract = (
        "One dome frame cell<i> per cell on the card (present in the card asset); one weld per pill (body1 the card, body2 the "
        "pill). Pressers: contact force {name: [its body, card body]}, plus its tip frame (to tell which cell is pressed)."
    )
    inputs = dict(
        press=In("contact_force", "{presser: [its body, card body]}", many=True),
        tips=In("frame_pose", "{presser: tip frame}", many=True),
        cells=In("frame_pose", "dome frame of each cell (list, by cell index)", many=True),
        t=In("time"),
    )
    # Pressure and time remain live even at rest; command("pop") needs only the time.
    _demand_frames = dict.fromkeys(("tips", "cells"), ("press", _needs_blister_poses))
    outputs = dict(
        welds=Out("equality_active", "weld of each cell's pill (list, by cell index)", many=True),
        domes=Out("visible", "intact domes", many=True, required=False),
        dents=Out("visible", "crushed domes", many=True, required=False),
        foils=Out("visible", "intact foil", many=True, required=False),
        torns=Out("visible", "torn foil", many=True, required=False),
    )
    params = dict(
        force_n=(18.0, "N", "force to break the foil (15–30 N for real cards, a common-sense estimate)"),
        hold_s=(0.02, "s", "how long the force must exceed force_n"),
        radius=(0.0045, "m", "how close the tip must be to the dome centre (in the card plane) to press that cell"),
        z_win=(0.008, "m", "how high above the dome the tip may be and still press it"),
    )
    observables = dict(
        popped=Obs("list", "", "whether each cell is broken"),
        remaining=Obs("int", "pills", "number of cells not broken yet"),
        pop_count=Obs("int", "times", "number of breaks"),
        last_cell=Obs("int", "", "index of the latest broken cell, -1 if none"),
        last_time=Obs("float", "s", "time of the latest break, -1 if none"),
        pressing=Obs("str", "", "cell being pressed now ('cell:presser'), empty if none"),
        peak_force_n=Obs("float", "N", "largest contact force seen on a dome"),
        log=Obs("list", "", "[time s, cell, who pressed (or command)]"),
    )

    def setup(self, info):
        self.n = len(info["cells"])
        act = [bool(w["active"]) for w in info["welds"]]
        if len(act) != self.n:
            raise BindingError(
                f"behaviour {self.name} (BlisterPop): there are {len(act)} welds and {self.n} cells; they must match"
            )
        if set(info["press"]) != set(info["tips"]):
            raise BindingError(
                f"behaviour {self.name} (BlisterPop): press and tips must have the same keys ({sorted(info['press'])} / {sorted(info['tips'])})"
            )
        self.s.update(
            popped=[not a for a in act],
            remaining=act.count(True),
            pop_count=0,
            last_cell=-1,
            last_time=-1.0,
            pressing="",
            peak_force_n=0.0,
            log=[],
            _over=0.0,
            _cell=-1,
            _dirty=False,
        )
        return self._out()

    def _out(self):
        pp = self.s["popped"]
        return dict(
            welds=[not x for x in pp],
            domes=[not x for x in pp],
            dents=list(pp),
            foils=[not x for x in pp],
            torns=list(pp),
        )

    def _pop(self, i, t, who):
        s = self.s
        s["popped"][i] = True
        s.update(
            remaining=s["popped"].count(False), pop_count=s["pop_count"] + 1, last_cell=i, last_time=round(float(t), 4)
        )
        s["log"].append([round(float(t), 3), i, who])
        del s["log"][:-40]

    def step(self, inp, dt):
        out = self._step(inp, dt)
        if self.s.get("_dirty"):
            self.s["_dirty"] = False
            out = self._out()
        return out

    def _step(self, inp, dt):
        s, p, t = self.s, self.p, inp["t"]
        best = None
        for who, F in inp["press"].items():
            if F <= _BLISTER_IGNORE_N:
                continue
            tip = inp["tips"][who][0]
            for i, (c, R) in enumerate(inp["cells"]):
                if s["popped"][i]:
                    continue
                l = R.T @ (tip - c)
                if math.hypot(l[0], l[1]) < p["radius"] and -0.002 < l[2] < p["z_win"]:
                    if best is None or F > best[0]:
                        best = (F, i, who)
        if best is None:
            s.update(pressing="", _over=0.0, _cell=-1)
            return None
        F, i, who = best
        s["pressing"] = f"{i}:{who}"
        s["peak_force_n"] = round(max(s["peak_force_n"], float(F)), 2)
        if F >= p["force_n"]:
            s["_over"] = s["_over"] + dt if s["_cell"] == i else dt
            s["_cell"] = i
            if s["_over"] >= p["hold_s"]:
                self._pop(i, t, who)
                s.update(_over=0.0, _cell=-1)
                return self._out()
        else:
            s.update(_over=0.0, _cell=i)
        return None

    def command(self, verb, inp, cell=None, **kw):
        if verb == "pop":  # resident scripts, tests: break a cell directly (as with a thumb)
            i = int(cell)
            if not 0 <= i < self.n:
                return dict(ok=False, reason=f"cell {i} is not in 0–{self.n - 1}")
            if self.s["popped"][i]:
                return dict(ok=False, reason=f"cell {i} is already empty")
            self._pop(i, inp["t"], "command")
            self.s["_dirty"] = True
            return dict(ok=True)
        return super().command(verb, inp)


def _tilt_deg(R, axis=2):
    return math.degrees(math.acos(max(-1.0, min(1.0, float(R[2][axis])))))


@register
class CommodeChair(Behavior):
    """State of a bedside commode chair. Every mechanism is real; this only reads them and combines the scattered joint values into the
    few judgements tasks and the resident's motions need:
      · safe_to_sit = chair upright + seat ring down + the pins of all four legs engaged at the same height + all four feet pressing on
        the floor. The arms need not all be down (one side is flipped up for a sideways transfer), but an arm that is down must be locked.
      · ready_to_use = safe_to_sit + seat lid flipped open + pail in place + pail lid removed.
      · Arms: down with the pin out counts as locked; flipped beyond up_deg counts as up; down with the pin not in its hole is
        arm_unlatched (not pushed home; it comes up when lifted)."""

    every_s = 0.004
    contract = (
        "Hinge joints of the seat ring and seat lid (0 is flat/closed, positive flips up); the frame body; per arm one hinge joint "
        "(0 is down) and its lock pin slide joint (0 is out); per foot one contact force [foot body, body the floor belongs to]; per "
        "leg one bound PinLatch behaviour (reads pin_engaged and height_idx). Optional: a frame base on the pail and a frame "
        "pail_seat on the frame (coinciding means the pail is in place); SeatedLid.seated of the pail lid."
    )
    inputs = dict(
        seat=In("joint_pos", "seat ring joint"),
        lid=In("joint_pos", "seat lid joint"),
        body=In("body_pose", "frame body (reads tilt and height)"),
        arms=In("joint_pos", "arm joints, order [left, right]", many=True),
        arm_pins=In("joint_pos", "arm lock pin joints, same order", many=True),
        feet=In(
            "contact_force", "contact force between each foot and the floor: [[foot body, floor body], …]", many=True
        ),
        pins=In("observable", "PinLatch.pin_engaged of each leg", many=True),
        idx=In("observable", "PinLatch.height_idx of each leg", many=True),
        pail=In("frame_pose", "frame base on the pail", required=False),
        pail_seat=In("frame_pose", "frame pail_seat on the chair frame", required=False),
        pail_lid=In("observable", "SeatedLid.seated of the pail lid", required=False),
        t=In("time"),
    )
    params = dict(
        seat_down_deg=(3.0, "°", "seat ring angle below this counts as flat"),
        up_deg=(88.0, "°", "seat ring, lid and arms beyond this angle count as flipped up"),
        lid_closed_deg=(4.0, "°", "lid angle below this counts as closed"),
        arm_down_deg=(1.0, "°", "arm angle below this counts as down"),
        pin_out_frac=(0.3, "", "arm lock pin travel fraction below this counts as out"),
        pin_travel=(0.0058, "m", "lock pin travel"),
        upright_deg=(5.0, "°", "frame tilt from vertical within this counts as upright"),
        foot_force_min=(
            3.0,
            "N",
            "a foot pressing on the floor harder than this counts as on the floor (empty chair about 19 N per foot)",
        ),
        seat_height0=(0.420, "m", "seat height at step 0"),
        pitch=(0.0254, "m", "height per step"),
        pail_tol=(0.012, "m", "pail this close to its seat counts as in place"),
        pail_tol_deg=(8.0, "°", "pail tilted no more than this counts as in place"),
    )
    observables = dict(
        seat_deg=Obs("float", "°", "seat ring angle: 0 flat"),
        seat_down=Obs("bool", "", "seat ring flat"),
        seat_up=Obs("bool", "", "seat ring flipped up"),
        lid_deg=Obs("float", "°", "seat lid angle: 0 closed"),
        lid_open=Obs("bool", "", "seat lid flipped open (resting on the backrest)"),
        lid_closed=Obs("bool", "", "seat lid closed"),
        arm_l_deg=Obs("float", "°", "left arm angle: 0 down"),
        arm_r_deg=Obs("float", "°", "right arm angle"),
        arm_l_locked=Obs("bool", "", "left arm down and locked"),
        arm_r_locked=Obs("bool", "", "right arm down and locked"),
        arm_l_up=Obs("bool", "", "left arm flipped up"),
        arm_r_up=Obs("bool", "", "right arm flipped up"),
        arm_unlatched=Obs("bool", "", "an arm is down but its pin is not in the hole"),
        height_idx=Obs("int", "", "common height step of the four legs 0…4; -1 if they differ or a pin is not engaged"),
        seat_height_m=Obs("float", "m", "seat height (from the step; 0 when the step is invalid)"),
        legs_locked=Obs("bool", "", "the pins of all four legs are in their holes"),
        legs_even=Obs("bool", "", "all four legs at the same step"),
        feet_on_floor=Obs("bool", "", "all four feet pressing on the floor"),
        feet_force_n=Obs(
            "float", "N", "sum of the four feet's forces on the floor (empty chair about 78 N, with pail about 85 N)"
        ),
        tilt_deg=Obs("float", "°", "tilt of the frame from vertical"),
        upright=Obs("bool", "", "chair upright"),
        pail_seated=Obs("bool", "", "pail hanging on its rails (false when no pail is bound)"),
        pail_covered=Obs("bool", "", "pail lid still on (false when unbound)"),
        safe_to_sit=Obs("bool", "", "safe to sit on"),
        ready_to_use=Obs("bool", "", "ready for toileting: safe to sit, lid open, pail in place and pail lid removed"),
        lid_open_count=Obs("int", "times", "times the seat lid was flipped fully open"),
        arm_flip_count=Obs("int", "times", "times an arm was flipped fully up (both sides together)"),
    )

    def setup(self, info):
        self.s.update(
            seat_deg=0.0,
            seat_down=True,
            seat_up=False,
            lid_deg=0.0,
            lid_open=False,
            lid_closed=True,
            arm_l_deg=0.0,
            arm_r_deg=0.0,
            arm_l_locked=True,
            arm_r_locked=True,
            arm_l_up=False,
            arm_r_up=False,
            arm_unlatched=False,
            height_idx=0,
            seat_height_m=self.p["seat_height0"],
            legs_locked=True,
            legs_even=True,
            feet_on_floor=False,
            feet_force_n=0.0,
            tilt_deg=0.0,
            upright=True,
            pail_seated=False,
            pail_covered=False,
            safe_to_sit=False,
            ready_to_use=False,
            lid_open_count=0,
            arm_flip_count=0,
            _first=True,
            _lid_was=False,
            _arm_was=[False, False],
        )

    def step(self, inp, dt):
        s, p = self.s, self.p
        sd, ld = math.degrees(inp["seat"]), math.degrees(inp["lid"])
        arms = [math.degrees(a) for a in inp["arms"]]
        pout = [q / p["pin_travel"] < p["pin_out_frac"] for q in inp["arm_pins"]]
        down = [a < p["arm_down_deg"] for a in arms]
        locked = [d and o for d, o in zip(down, pout)]
        up = [a > p["up_deg"] for a in arms]
        ff = [float(f) for f in inp["feet"]]
        on = all(f > p["foot_force_min"] for f in ff)
        pins = all(bool(v) for v in inp["pins"])
        idx = [int(v) for v in inp["idx"]]
        even = len(set(idx)) == 1 and idx[0] >= 0
        tilt = _tilt_deg(inp["body"][1])
        upright = tilt < p["upright_deg"]
        seat_down = sd < p["seat_down_deg"]
        lid_open = ld > p["up_deg"]
        pail_ok = False
        if "pail" in inp and "pail_seat" in inp:
            (pa, Ra), (pb, Rb) = inp["pail"], inp["pail_seat"]
            dist = math.sqrt(sum((float(a) - float(b)) ** 2 for a, b in zip(pa, pb)))
            ang = math.degrees(math.acos(max(-1.0, min(1.0, sum(float(Ra[i][2]) * float(Rb[i][2]) for i in range(3))))))
            pail_ok = dist < p["pail_tol"] and ang < p["pail_tol_deg"]
        covered = bool(inp["pail_lid"]) if "pail_lid" in inp else False
        arms_ok = all(
            l or u for l, u in zip(locked, up)
        )  # each arm either locked or flipped fully up (halfway does not count)
        safe = upright and seat_down and pins and even and on and arms_ok
        if s["_first"]:
            s["_first"] = False
        else:
            if lid_open and not s["_lid_was"]:
                s["lid_open_count"] += 1
            s["arm_flip_count"] += sum(1 for u, w in zip(up, s["_arm_was"]) if u and not w)
        s.update(
            seat_deg=sd,
            seat_down=seat_down,
            seat_up=sd > p["up_deg"],
            lid_deg=ld,
            lid_open=lid_open,
            lid_closed=ld < p["lid_closed_deg"],
            arm_l_deg=arms[0],
            arm_r_deg=arms[1],
            arm_l_locked=locked[0],
            arm_r_locked=locked[1],
            arm_l_up=up[0],
            arm_r_up=up[1],
            arm_unlatched=any(d and not o for d, o in zip(down, pout)),
            height_idx=idx[0] if (even and pins) else -1,
            seat_height_m=(p["seat_height0"] + idx[0] * p["pitch"]) if (even and pins) else 0.0,
            legs_locked=pins,
            legs_even=even,
            feet_on_floor=on,
            feet_force_n=sum(ff),
            tilt_deg=tilt,
            upright=upright,
            pail_seated=pail_ok,
            pail_covered=covered,
            safe_to_sit=safe,
            ready_to_use=safe and lid_open and pail_ok and not covered,
            _lid_was=lid_open,
            _arm_was=up,
        )


@register
class FingerOximeter(Behavior):
    """Finger-clip oximeter: the power key switches it on and the screen shows "--" while searching for a signal; when the resident's
    fingertip frame is in the clamp region and the upper shell presses on the finger (opening angle within clamp_deg) for measure_s
    seconds in a row, it shows that person's SpO2 and pulse rate; off_s seconds after the finger is removed it switches off. Readings come
    from values (the resident's profile) and can be changed with the command set."""

    every_s = 0.01
    contract = (
        "The asset needs a hinge joint of the upper shell (0 is closed), a power key joint and a clamp frame mouth (z axis the "
        "direction the finger goes in). The resident side supplies fingertip frames (origin at the middle of the finger pad)."
    )
    inputs = dict(
        lid=In("joint_pos", "upper shell hinge"),
        button=In("joint_pos", "power key"),
        mouth=In("frame_pose", "clamp frame"),
        fingers=In("frame_pose", "{person: fingertip frame}", many=True, required=False),
        t=In("time"),
    )
    outputs = dict(
        screen=Out(
            "image", "OLED picture (path of a freshly drawn image, relative to the repository; off when switched off)"
        ),
        backlight=Out("emission", "screen brightness"),
        text=Out("text", "text on the screen (timeline only)"),
    )
    params = dict(
        values=({}, "", "{person: [SpO2 %, pulse rate beats/min]}"),
        measure_s=(8.0, "s", "time from clamping to the reading"),
        off_s=(8.0, "s", "time after the finger is removed until it switches off"),
        idle_off_s=(16.0, "s", "time until it switches off when no finger is clamped after power on"),
        region=([0.007, 0.006, 0.013], "m", "half sizes of the clamp region in the mouth frame"),
        clamp_deg=(
            [2.5, 22.0],
            "°",
            "opening angle range with the shell pressing on a finger (below: clamping air; above: forced open)",
        ),
        press_frac=(0.6, "", "power key travel beyond this fraction counts as pressed"),
        low_spo2=(90, "%", "alarm below this"),
        images=(True, "", "whether to output screen pictures (needs PIL)"),
    )
    observables = dict(
        on=Obs("bool", "", "whether it is on"),
        on_finger=Obs("bool", "", "whether it is clamped on someone's finger now"),
        who=Obs("str", "", "whose finger it clamps, empty if none"),
        measuring=Obs("bool", "", "clamped and waiting for the reading"),
        spo2=Obs("int", "%", "SpO2 on the screen, 0 if none"),
        pulse=Obs("int", "beats/min", "pulse rate on the screen, 0 if none"),
        text=Obs("str", "", "screen text: empty (off), '--' (searching), '97 72'"),
        alarm=Obs("bool", "", "reading below low_spo2 (it beeps)"),
        lid_deg=Obs("float", "°", "opening angle of the upper shell"),
        reading_count=Obs("int", "times", "number of valid readings shown"),
        readings=Obs("list", "", "each reading: [time s, person, SpO2, pulse rate]"),
        press_count=Obs("int", "times", "number of power key presses"),
    )

    watch = ("lid", "button", "mouth", "fingers")

    def _active(self):
        return self.s["on"]

    def setup(self, info):
        self.rest, self.end = travel(info["button"], "auto", self.name)
        self.names = list(info.get("fingers", {}) or {})
        bad = set(self.p["values"]) - set(self.names)
        if bad and self.names:
            raise BindingError(
                f"behaviour {self.name} (FingerOximeter): {sorted(bad)} in values are not in fingers ({self.names})"
            )
        self._img_key, self._img = None, None
        self.s.update(
            on=False,
            on_finger=False,
            who="",
            measuring=False,
            spo2=0,
            pulse=0,
            text="",
            alarm=False,
            lid_deg=0.0,
            reading_count=0,
            readings=[],
            press_count=0,
            _vals={k: [int(v[0]), int(v[1])] for k, v in self.p["values"].items()},
            _pressed=False,
            _since=-1.0,
            _gone=-1.0,
            _on_t=-1.0,
        )
        return dict(screen="off", backlight=0.0, text="")

    def _finger(self, inp):
        hx, hy, hz = self.p["region"]
        for n, fp in (inp.get("fingers") or {}).items():
            l = _local(inp["mouth"], fp[0])
            if abs(l[0]) < hx and abs(l[1]) < hy and abs(l[2]) < hz:
                return n
        return ""

    def step(self, inp, dt):
        s, p, t = self.s, self.p, inp["t"]
        s["lid_deg"] = round(math.degrees(inp["lid"]), 2)
        f = _frac(inp["button"], self.rest, self.end)
        if f > p["press_frac"] and not s["_pressed"]:
            s["_pressed"] = True
            s["press_count"] += 1
            if not s["on"]:
                s.update(on=True, _on_t=t, _gone=t, text="--")
        elif f < 0.3:
            s["_pressed"] = False
        who = self._finger(inp)
        clamped = p["clamp_deg"][0] <= s["lid_deg"] <= p["clamp_deg"][1]
        on_f = bool(who) and clamped
        s.update(on_finger=on_f, who=who if on_f else "")
        if s["on"]:
            if on_f:
                if s["_since"] < 0:
                    s["_since"] = t
                s["_gone"] = -1.0
                if s["spo2"] == 0:
                    s["measuring"] = True
                    if t - s["_since"] >= p["measure_s"]:
                        v = s["_vals"].get(who)
                        if v:
                            s.update(
                                spo2=v[0],
                                pulse=v[1],
                                measuring=False,
                                text=f"{v[0]} {v[1]}",
                                alarm=v[0] < p["low_spo2"],
                            )
                            s["reading_count"] += 1
                            s["readings"].append([round(t, 2), who, v[0], v[1]])
                            del s["readings"][:-60]
            else:
                if s["_gone"] < 0:
                    s["_gone"] = t
                s.update(_since=-1.0, measuring=False, spo2=0, pulse=0, alarm=False, text="--")
                lim = p["off_s"] if s["reading_count"] or s["_on_t"] < s["_gone"] else p["idle_off_s"]
                if t - s["_gone"] >= lim:
                    s.update(on=False, text="", _gone=-1.0)
        out = dict(backlight=1.0 if s["on"] else 0.0, text=s["text"])
        if p["images"]:
            key = (s["text"], s["alarm"])
            if key != self._img_key:
                self._img_key = key
                try:
                    from robocare.render.device_screens import oximeter_screen_file

                    self._img = oximeter_screen_file(s["spo2"], s["pulse"], on=s["on"], alarm=s["alarm"])
                except Exception:
                    self._img = None
            out["screen"] = self._img or ("off" if not s["on"] else "")
        return out

    def command(self, verb, inp, target=None, spo2=None, pulse=None, **kw):
        if verb == "set":
            if target is None and len(self.names) == 1:
                target = self.names[0]
            if target not in self.names:
                return dict(ok=False, reason=f"no such person {target!r}; existing: {self.names}")
            old = self.s["_vals"].get(target, [97, 72])
            self.s["_vals"][target] = [
                int(spo2 if spo2 is not None else old[0]),
                int(pulse if pulse is not None else old[1]),
            ]
            return dict(ok=True)
        return super().command(verb, inp)


# Oxygen concentrator
@register
class OxygenConcentrator(Behavior):
    """Household molecular-sieve oxygen concentrator. It runs when switched on: the flow is set by the opening of the needle
    valve knob, and the gas lifts the ball in the flowmeter. The ball is a real body; on every step this only applies the gas's lift to
    its joint, F = m·g·(Q / Q_eq(h))², Q_eq(h) = q_fs·(h + h0)/(H + h0) (the tapered tube widens upwards, so the same flow lifts less);
    the height where the lift balances the ball's weight (real gravity, which changes if the machine tilts) is the reading. After
    power on the tank takes a few seconds to build pressure (the ball rises slowly), and each sieve tower switch every cycle_s makes the
    flow falter slightly (the ball dips with it).
    Oxygen passes the humidifier bottle (which must be seated, water between the two lines) to the nasal cannula. Waste heat goes to
    the heat field, and the humidifier water slowly decreases with the gas delivered."""

    every_s = 0.0
    fields = ("heat", "liquid")
    contract = (
        "The asset needs: a power rocker (handled by BistableRocker; its on is read here), a flow knob joint (with limits, the lower "
        "limit closed), a slide joint of the ball (with limits, axis up, lower limit at the ball seat). To judge the humidifier: frames "
        "cup_seat on the machine and seat on the cup (coinciding with x axes aligned when seated). For water use, parameter bottle "
        "names the cup's LiquidContainer."
    )
    inputs = dict(
        switch=In("observable", "on of the power rocker"),
        knob=In("joint_pos", "flow knob joint"),
        ball=In("joint_pos", "ball joint"),
        body=In("body_pose", "machine body (for tilt)", required=False),
        seat=In("frame_pose", "cup_seat on the machine", required=False),
        bottle=In("frame_pose", "seat on the humidifier cup", required=False),
        tube=In("observable", "whether the nasal cannula is connected to the oxygen outlet (bool)", required=False),
        t=In("time"),
    )
    outputs = dict(
        lift=Out("joint_force", "gas lift on the ball, bound to the ball joint"),
        led_power=Out("emission", "power indicator"),
        led_low=Out("emission", "low water / low concentration indicator"),
        led_alarm=Out("emission", "alarm indicator"),
        rocker_lamp=Out("emission", "illuminated rocker"),
        lcd=Out("text", "hour meter"),
        bubbles=Out("visible", "bubbles in the humidifier"),
    )
    name_params = ("bottle",)
    params = dict(
        watts=(350.0, "W", "input power while running (320–400 W for a 5 L machine)"),
        heat_node=("room_air", "", "heat node the waste heat goes to; None for none"),
        heat_frac=(0.9, "", "fraction of input power that becomes waste heat in the room"),
        q_max=(5.5, "L/min", "flow with the knob fully open"),
        q_fs=(5.5, "L/min", "flow at which the ball reaches the top of its travel"),
        h0=(
            0.008,
            "m",
            "how far below the ball seat the virtual zero of the tapered tube lies (sets the smallest readable flow)",
        ),
        ball_mass=(0.001, "kg", "ball mass (same as in the asset)"),
        lift_cap=(
            4.0,
            "",
            "the lift is at most this many times the ball's weight (capped when the ball is far from equilibrium, so it is not shot away numerically)",
        ),
        rise_s=(1.5, "s", "time constant of pressure build-up after power on"),
        fall_s=(0.8, "s", "time constant of pressure release after power off"),
        cycle_s=(6.0, "s", "sieve tower switching period"),
        dip=(0.04, "", "fraction by which the flow dips at a switch"),
        warm_s=(
            60.0,
            "s",
            "time constant of the oxygen concentration rise (real machines take 3–5 minutes to 90%; 60 s here, adjustable)",
        ),
        purity=(93.0, "%", "steady oxygen concentration"),
        bottle=(
            None,
            "",
            "name of the humidifier cup's LiquidContainer (container name in the liquid field); None ignores water",
        ),
        min_l=(0.09, "L", "minimum water line"),
        max_l=(0.18, "L", "maximum water line"),
        evap_ml_per_l=(0.042, "mL/L", "water carried away per litre of gas (about 5 mL/h at 2 L/min)"),
        seat_tol=(0.003, "m", "cup rim centre within this distance of the seat counts as aligned"),
        seat_z=([-0.0012, 0.0016], "m", "allowed height of the cup rim relative to the seat"),
        seat_turn=(-10.0, "°", "the cup counts as screwed tight only beyond this angle (0 is fully home)"),
        period=(120.0, "°", "repeat period of the bayonet (120° for three starts)"),
        turn_lo=(-102.5, "°", "the angle is normalised to [turn_lo, turn_lo + period)"),
        hours0=(0.0, "h", "initial value of the hour meter"),
        slow=(25, "steps", "logic other than the flow runs once every this many physics steps"),
        tilt_max=(30.0, "°", "body tilted beyond this counts as not standing straight"),
    )
    observables = dict(
        on=Obs("bool", "", "whether the power switch is on"),
        powered=Obs("bool", "", "always true: appliances are always powered"),
        running=Obs("bool", "", "whether the compressor runs (switched on)"),
        flow_set_lpm=Obs("float", "L/min", "flow set by the knob opening (whether running or not)"),
        flow_lpm=Obs("float", "L/min", "flow actually passing the flowmeter now"),
        reading_lpm=Obs("float", "L/min", "scale reading at the ball's height (the number people and cameras see)"),
        ball_mm=Obs("float", "mm", "height of the ball above its seat"),
        bottle_seated=Obs(
            "bool",
            "",
            "whether the humidifier cup is screwed tight on its cap (always true without a humidifier bound)",
        ),
        bottle_turn_deg=Obs(
            "float", "°", "angle of the cup from the screwed-tight position (-999 when not near the seat)"
        ),
        water_l=Obs("float", "L", "amount of water in the humidifier (-1 when unbound)"),
        water_level=Obs("str", "", "none / empty / low / ok / over"),
        bubbling=Obs("bool", "", "whether gas is passing through the water (seated, water, flow)"),
        tube_connected=Obs("bool", "", "whether the nasal cannula is connected (always true when unbound)"),
        delivering=Obs(
            "bool",
            "",
            "whether oxygen goes to the nasal cannula: running, flow ≥ 0.4, humidifier screwed tight, tube connected",
        ),
        delivered_l=Obs("float", "L", "total gas delivered to the nasal cannula"),
        purity_pct=Obs("float", "%", "oxygen concentration of the output"),
        alarm=Obs("str", "", "the most important alarm: '' / no_bottle / low_water / no_tube / over_fill / warming"),
        alarms=Obs("list", "", "all current alarms"),
        hours=Obs("float", "h", "total running time"),
        run_s=Obs("float", "s", "how long it has run since this power on"),
        tilt_deg=Obs("float", "°", "body tilt"),
        tilted=Obs("bool", "", "tilt beyond tilt_max"),
        start_count=Obs("int", "times", "total power-ons"),
        log=Obs("list", "", "events: [time s, event name] (start / stop / alarm name / clear)"),
    )

    def setup(self, info):
        p = self.p
        self.k0, self.k1 = info["knob"]["range"]
        if not info["knob"]["limited"]:
            raise BindingError(
                f"behaviour {self.name} (OxygenConcentrator): flow knob joint {info['knob']['name']!r} needs limits"
            )
        self.b0, self.b1 = info["ball"]["range"]
        self.H = self.b1 - self.b0
        if ("seat" in info) != ("bottle" in info):
            raise BindingError(f"behaviour {self.name} (OxygenConcentrator): bind both seat and bottle or neither")
        self.s.update(
            on=False,
            powered=False,
            running=False,
            flow_set_lpm=0.0,
            flow_lpm=0.0,
            reading_lpm=0.0,
            ball_mm=0.0,
            bottle_seated="seat" not in info,
            bottle_turn_deg=-999.0,
            water_l=-1.0,
            water_level="none",
            bubbling=False,
            tube_connected=True,
            delivering=False,
            delivered_l=0.0,
            purity_pct=21.0,
            alarm="",
            alarms=[],
            hours=float(p["hours0"]),
            run_s=0.0,
            tilt_deg=0.0,
            tilted=False,
            start_count=0,
            log=[],
            _p=0.0,
            _k=0,
            _led=[-1.0, -1.0, -1.0, -1.0],
            _lcd="",
            _bub=None,
        )

    def _sample_ports(self, readers):
        """Use the existing control cadence. Pressure and the physical meter run every tick."""
        meter = [(name, read) for name, read in readers if name in ("ball", "t")]

        def select():
            k = self.s["_k"] + 1
            if k == 1 or k % self.p["slow"] == 0 or "_slow" in vars(self):
                return readers
            return meter

        return select

    # ---- ball reading and lift
    def _reading(self, h):
        p = self.p
        q = p["q_fs"] * (h + p["h0"]) / (self.H + p["h0"])
        return q if h > 2e-4 else 0.0

    def _seated(self, inp):
        p = self.p
        ps, Rs = inp["seat"]
        pb, Rb = inp["bottle"]
        d = Rs.T @ (pb - ps)
        if d[0] * d[0] + d[1] * d[1] > 0.02**2 or abs(d[2]) > 0.03:
            return False, -999.0
        Rr = Rs.T @ Rb
        yaw = math.degrees(math.atan2(Rr[1, 0], Rr[0, 0]))
        yaw = (yaw - p["turn_lo"]) % p["period"] + p["turn_lo"]
        ok = (
            d[0] * d[0] + d[1] * d[1] < p["seat_tol"] ** 2
            and p["seat_z"][0] < d[2] < p["seat_z"][1]
            and Rr[2, 2] > 0.996
            and yaw >= p["seat_turn"]
        )
        return bool(ok), float(yaw)

    def step(self, inp, dt):
        s, p = self.s, self.p
        s["_k"] += 1
        slow = s["_k"] % p["slow"] == 0 or s["_k"] == 1
        out = {}
        if slow:
            out = self._slow(inp, dt * p["slow"])
        # Pressure (0–1): first-order build-up and release; flow = valve opening × pressure × dip at tower switch
        tgt = 1.0 if s["running"] else 0.0
        s["_p"] += (tgt - s["_p"]) * min(dt / (p["rise_s"] if tgt else p["fall_s"]), 1.0)
        q = s["flow_set_lpm"] * s["_p"]
        if q:
            ph = (inp["t"] % p["cycle_s"]) / p["cycle_s"]
            q *= 1.0 - p["dip"] * math.exp(-(((ph - 0.5) / 0.035) ** 2))
        if q < 1e-3:
            q = 0.0
        s["flow_lpm"] = q
        h = inp["ball"] - self.b0
        mg = p["ball_mass"] * G
        f = 0.0
        if q > 0:
            qe = p["q_fs"] * (max(h, 0.0) + p["h0"]) / (self.H + p["h0"])
            f = min(mg * (q / qe) ** 2, p["lift_cap"] * mg)
        s["ball_mm"] = h * 1000.0
        s["reading_lpm"] = self._reading(h)
        out["lift"] = f
        return out

    def _slow(self, inp, dt):
        s, p = self.s, self.p
        t = inp["t"]
        on = bool(inp["switch"])
        running = on
        if running != s["running"]:
            s["log"].append([round(t, 2), "start" if running else "stop"])
            if running:
                s["start_count"] += 1
                s["run_s"] = 0.0
        s.update(on=on, powered=True, running=running)
        s["flow_set_lpm"] = p["q_max"] * _frac(inp["knob"], self.k0, self.k1)
        if p["heat_node"]:
            self.f["heat"].set_power(p["heat_node"], p["watts"] * p["heat_frac"] if running else 0.0, self.name)
        if running:
            s["run_s"] += dt
            s["hours"] += dt / 3600.0
        # Oxygen concentration: rises towards purity while running, returns to air's 21% after stopping
        tgt = p["purity"] - 2.0 * max(s["flow_lpm"] - 5.0, 0.0) if running else 21.0
        s["purity_pct"] += (tgt - s["purity_pct"]) * min(dt / (p["warm_s"] if running else 2 * p["warm_s"]), 1.0)
        if "body" in inp:
            s["tilt_deg"] = math.degrees(math.acos(max(-1.0, min(1.0, float(inp["body"][1][2, 2])))))
            s["tilted"] = s["tilt_deg"] > p["tilt_max"]
        if "seat" in inp:
            s["bottle_seated"], s["bottle_turn_deg"] = self._seated(inp)
        if "tube" in inp:
            s["tube_connected"] = bool(inp["tube"])
        # Humidifier water
        flowing = running and s["flow_lpm"] >= 0.2
        if p["bottle"]:
            lq = self.f["liquid"]
            v = lq.volume(p["bottle"])
            bub = flowing and s["bottle_seated"] and v > 0.01
            if bub:
                lq.remove(p["bottle"], min(v, s["flow_lpm"] * dt / 60.0 * p["evap_ml_per_l"] * 1e-3))
                v = lq.volume(p["bottle"])
            s["water_l"] = v
            s["water_level"] = (
                "empty" if v < 0.005 else "low" if v < p["min_l"] else "over" if v > p["max_l"] + 1e-6 else "ok"
            )
        else:
            bub = flowing and s["bottle_seated"]
        s["bubbling"] = bub
        s["delivering"] = bool(flowing and s["flow_lpm"] >= 0.4 and s["bottle_seated"] and s["tube_connected"])
        if s["delivering"]:
            s["delivered_l"] += s["flow_lpm"] * dt / 60.0
        # Alarms (ordered by importance)
        al = []
        if running and not s["bottle_seated"]:
            al.append("no_bottle")
        if running and s["water_level"] in ("empty", "low"):
            al.append("low_water")
        if running and not s["tube_connected"]:
            al.append("no_tube")
        if running and s["water_level"] == "over":
            al.append("over_fill")
        if running and s["purity_pct"] < 82.0:
            al.append("warming")
        if al != s["alarms"]:
            for a in al:
                if a not in s["alarms"]:
                    s["log"].append([round(t, 2), a])
            if not al:
                s["log"].append([round(t, 2), "clear"])
            del s["log"][:-60]
            s["alarms"] = al
        s["alarm"] = al[0] if al else ""
        # Indicators: green = running; yellow = low water / not seated / no tube / concentration not up yet; red (power failure) stays
        # dark: appliances are always powered
        led = [
            1.0 if running else 0.0,
            1.0 if any(a in al for a in ("no_bottle", "low_water", "no_tube", "over_fill", "warming")) else 0.0,
            0.0,
            1.0 if running else 0.0,
        ]
        out = {}
        for i, key in enumerate(("led_power", "led_low", "led_alarm", "rocker_lamp")):
            if led[i] != s["_led"][i]:
                s["_led"][i] = led[i]
                out[key] = led[i]
        txt = f"{s['hours']:07.1f}" if s["on"] else ""  # dark while switched off
        if txt != s["_lcd"]:
            s["_lcd"] = txt
            out["lcd"] = txt
        if bub != s["_bub"]:
            s["_bub"] = bub
            out["bubbles"] = bub
        return out


@register
class WheelchairState(Behavior):
    """State summary of a manual folding wheelchair. Every mechanism is real; this only reads joint angles and the cushion position.
    "Safe to transfer" (transfer_ready) = both brakes locked + cushion in place + the armrest on the transfer side flipped up + both
    footplates flipped up or both hangers swung aside + not folded."""

    every_s = 0.01
    contract = (
        "Hinge joints of the two brake push levers (0 released, positive pushes to lock); hinge joints of the two armrests, two "
        "footrest hangers, two footplates and two anti-tip bars; the push-button lock plungers (slide) of the two anti-tip bars; "
        "the folding slide joint; poses of the right side frame body (root) and the cushion body."
    )
    inputs = dict(
        brake_l=In("joint_pos", "left brake lever"),
        brake_r=In("joint_pos", "right brake lever"),
        arm_l=In("joint_pos", "left armrest"),
        arm_r=In("joint_pos", "right armrest"),
        hanger_l=In("joint_pos", "left footrest hanger"),
        hanger_r=In("joint_pos", "right footrest hanger"),
        plate_l=In("joint_pos", "left footplate"),
        plate_r=In("joint_pos", "right footplate"),
        antitip_l=In("joint_pos", "left anti-tip bar"),
        antitip_r=In("joint_pos", "right anti-tip bar"),
        fold=In("joint_pos", "folding slide joint"),
        frame=In("body_pose", "right side frame (root body)"),
        cushion=In("body_pose", "cushion body", required=False),
        wheel_l=In("joint_vel", "left rear wheel", required=False),
        wheel_r=In("joint_vel", "right rear wheel", required=False),
        t=In("time"),
    )
    params = dict(
        brake_on_deg=(
            50.0,
            "°",
            "lever pushed beyond this angle counts as locked (travel 53°, over centre at about 48°)",
        ),
        arm_up_deg=(60.0, "°", "armrest flipped beyond this angle counts as up"),
        plate_up_deg=(60.0, "°", "footplate flipped beyond this angle counts as up"),
        hanger_out_deg=(45.0, "°", "hanger swung out beyond this angle counts as clear"),
        antitip_down_deg=(3.0, "°", "anti-tip bar within this angle counts as down"),
        open_m=(0.004, "m", "fold travel below this counts as unfolded"),
        folded_m=(0.20, "m", "above this counts as folded"),
        cushion_tol=(0.025, "m", "cushion this close to the seat centre counts as in place"),
        transfer_side=("either", "", "transfer side: l, r or either (an armrest up on either side is enough)"),
        wheel_r_m=(0.305, "m", "rear wheel radius (only to turn wheel speed into speed)"),
    )
    observables = dict(
        brake_l=Obs("bool", "", "left brake locked"),
        brake_r=Obs("bool", "", "right brake locked"),
        brakes_locked=Obs("bool", "", "both brakes locked"),
        armrest_l=Obs("bool", "", "left armrest up"),
        armrest_r=Obs("bool", "", "right armrest up"),
        footplate_l=Obs(
            "str", "", "left footrest: down (feet can rest on it) / up (flipped up) / swung (hanger swung aside)"
        ),
        footplate_r=Obs("str", "", "right footrest"),
        feet_clear=Obs(
            "bool",
            "",
            "both footrests up or swung aside (nothing in front of the feet when standing up or sitting down)",
        ),
        antitip_down=Obs("bool", "", "both anti-tip bars down"),
        folded=Obs("bool", "", "folded"),
        unfolded=Obs("bool", "", "fully unfolded"),
        fold_m=Obs("float", "m", "fold travel (how far the two side frames have moved together)"),
        cushion_seated=Obs("bool", "", "cushion on the seat"),
        transfer_ready=Obs("bool", "", "safe to transfer (see the class description)"),
        tilt_deg=Obs("float", "°", "angle of the frame's vertical axis from vertical"),
        speed=Obs("float", "m/s", "mean linear speed of the two rear wheels"),
        brake_l_deg=Obs("float", "°", ""),
        brake_r_deg=Obs("float", "°", ""),
    )

    # The readout is a pure function of the hinges, frame poses and
    # wheel speeds. A stationary chair does not need repeated transforms.
    watch = tuple(name for name in inputs if name != "t")

    def setup(self, info):
        _init(self, footplate_l="down", footplate_r="down", unfolded=True)

    def step(self, inp, dt):
        s, p = self.s, self.p
        bl, br = _deg(inp["brake_l"]) > p["brake_on_deg"], _deg(inp["brake_r"]) > p["brake_on_deg"]
        al, ar = _deg(inp["arm_l"]) > p["arm_up_deg"], _deg(inp["arm_r"]) > p["arm_up_deg"]

        def foot(sd):
            if _deg(inp[f"hanger_{sd}"]) > p["hanger_out_deg"]:
                return "swung"
            return "up" if _deg(inp[f"plate_{sd}"]) > p["plate_up_deg"] else "down"

        fl, fr = foot("l"), foot("r")
        fold = inp["fold"]
        pos, R = inp["frame"]
        seated = False
        if "cushion" in inp:
            cp, cR = inp["cushion"]
            rel = R.T @ (np.asarray(cp) - np.asarray(pos))
            seated = bool(np.linalg.norm(rel) < p["cushion_tol"] and (R.T @ cR)[2, 2] > 0.97)
        side = p["transfer_side"]
        arm_ok = (al or ar) if side == "either" else (al if side == "l" else ar)
        clear = fl != "down" and fr != "down"
        sp = 0.0
        if "wheel_l" in inp and "wheel_r" in inp:
            sp = 0.5 * (inp["wheel_l"] + inp["wheel_r"]) * p["wheel_r_m"]
        s.update(
            brake_l=bl,
            brake_r=br,
            brakes_locked=bl and br,
            armrest_l=al,
            armrest_r=ar,
            footplate_l=fl,
            footplate_r=fr,
            feet_clear=clear,
            antitip_down=abs(_deg(inp["antitip_l"])) < p["antitip_down_deg"]
            and abs(_deg(inp["antitip_r"])) < p["antitip_down_deg"],
            folded=fold > p["folded_m"],
            unfolded=fold < p["open_m"],
            fold_m=float(fold),
            cushion_seated=seated,
            transfer_ready=bool(bl and br and seated and arm_ok and clear and fold < p["open_m"]),
            tilt_deg=_tilt(R),
            speed=float(sp),
            brake_l_deg=_deg(inp["brake_l"]),
            brake_r_deg=_deg(inp["brake_r"]),
        )

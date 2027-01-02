"""Behaviour types of S05 that the engine's library does not have. Each reads real joints and poses only (the mechanism is real
contact and joints); none moves a body by script.

  S05TwoBayFeeder   one tray opens per full plunger stroke; a portion counts
                    when its grains have physically passed the port and dropped below the waterline.
"""

import math

import numpy as np

from robocare.behaviors.core import Behavior, In, Obs, Out, geometry_key, register


@register
class S05TwoBayFeeder(Behavior):
    """Two-bay dry feeder: each full plunger stroke (past `pressed`, re-armed below `returned`) opens the next tray; three grains per
    tray fall through the side port into the tank. A portion counts only when all its grains crossed the port box and went below
    the waterline (tank frame coordinates)."""

    inputs = dict(
        button=In("joint_pos", "spring plunger travel"),
        tank=In("frame_pose", "tank frame: origin at the tank centre on its floor, axes along the tank"),
        grains=In("body_pose", "three grains per tray, tray 0 first", many=True),
    )
    outputs = dict(gates=Out("actuator_target", "position actuators of the two trays", many=True))
    observables = dict(
        portions=Obs("int", "portions", "trays whose grains all reached the water"),
        strokes=Obs("int", "strokes", "full plunger strokes that opened a tray"),
        presses=Obs("int", "presses", "full plunger strokes, including those with no tray left"),
    )
    params = dict(
        pressed=(0.024, "m", "travel that counts as a full press"),
        returned=(0.0025, "m", "travel that re-arms"),
        open=(0.027, "m", "tray opening target"),
        port=([[0.28, 0.33], [-0.035, 0.035], [0.25, 0.32]], "m", "port box in tank frame"),
        waterline=(0.27, "m", "water surface height in the tank frame"),
        half=([0.315, 0.147], "m", "tank inner half size x, y"),
    )

    def setup(self, info):
        if len(info["grains"]) != 6:
            raise ValueError("the two-bay feeder needs six grains")
        self.s.update(
            armed=True, portions=0, strokes=0, presses=0, crossed=[False] * 6, arrived=[False] * 6, gates=[0.0, 0.0]
        )
        return {"gates": [0.0, 0.0]}

    def step(self, inp, dt):
        s, p = self.s, self.p
        travel = float(inp["button"])
        old = list(s["gates"])
        if travel <= p["returned"]:
            s["armed"] = True
        if s["armed"] and travel >= p["pressed"]:
            s["armed"] = False
            s["presses"] += 1
            if s["strokes"] < 2:
                s["gates"][s["strokes"]] = p["open"]
                s["strokes"] += 1
        origin, axes = inp["tank"]
        (x0, x1), (y0, y1), (z0, z1) = p["port"]
        for i in range(3 * s["strokes"]):
            if s["arrived"][i]:
                continue
            pos, _ = inp["grains"][i]
            x, y, z = (np.asarray(pos) - origin) @ axes
            if x0 < x < x1 and y0 < y < y1 and z0 < z < z1:
                s["crossed"][i] = True
            if s["crossed"][i] and abs(x) < p["half"][0] and abs(y) < p["half"][1] and z < p["waterline"]:
                s["arrived"][i] = True
        trays = [all(s["arrived"][3 * i : 3 * i + 3]) for i in range(2)]
        s["portions"] = sum(trays)
        for i, done in enumerate(trays):
            if done:
                s["gates"][i] = 0.0
        return {"gates": list(s["gates"])} if s["gates"] != old else None


@register
class S05BoltLatch(Behavior):
    """Craft drawer crossbolt: the bolt is a real slide on the drawer; thrown, its tip slides behind a keeper bar on the carcass
    (outside the drawer's width), and a pull on the drawer is stopped by the bolt's contact with that bar. This only reads the
    state. latched: drawer shut and the bolt's tip in the keeper by at least `engaged`, which the binding sets from the asset's
    keeper geometry (benchmark/objects/children/mechanisms.py bolt_engaged); there is no default."""

    inputs = dict(
        drawer=In("joint_pos", "drawer slide (0 shut, travel outwards)"),
        bolt=In("joint_pos", "bolt slide (0 retracted)"),
    )
    outputs = {}
    observables = dict(
        closed=Obs("bool", "", "drawer shut"),
        latched=Obs("bool", "", "bolt pin in the keeper with the drawer shut"),
        open_mm=Obs("float", "mm", "drawer opening"),
        bolt_mm=Obs("float", "mm", "bolt travel"),
    )
    params = dict(
        closed_tol=(0.0028, "m", "shut within this"),
        engaged=(None, "m", "bolt travel that puts the tip in the keeper (from the keeper geometry)"),
    )

    def setup(self, info):
        if self.p["engaged"] is None:
            raise ValueError(
                f"{self.name}: engaged is not set; bind it from the keeper geometry (mechanisms.bolt_engaged)"
            )
        self.s.update(closed=True, latched=False, open_mm=0.0, bolt_mm=0.0)

    def step(self, inp, dt):
        x, b = abs(float(inp["drawer"])), float(inp["bolt"])
        closed = x <= self.p["closed_tol"]
        self.s.update(
            closed=closed,
            latched=bool(closed and b >= self.p["engaged"]),
            open_mm=round(x * 1e3, 2),
            bolt_mm=round(b * 1e3, 2),
        )


@register
class S05SlotIndex(Behavior):
    """Which groove of a grooved frame each loose plate rests in (the adjustable study chair: seat and footrest boards slid into
    one of sixteen groove pairs). A plate counts as in groove k when its underside is within `tol` of that groove's floor, it lies
    level (tilt below `tilt_deg`) and between the side frames; otherwise its slot is -1 (out, being moved, or jammed between
    grooves)."""

    inputs = dict(frame=In("body_pose", "the chair frame"), plates=In("body_pose", "{plate name: body}", many=True))
    outputs = {}
    observables = dict(
        slots=Obs("dict", "", "{plate: groove index 0.. (bottom up) or -1}"),
        heights=Obs("dict", "m", "{plate: height of the plate underside above the frame origin}"),
    )
    params = dict(
        grooves=([], "m", "groove floor heights in the frame (bottom up)"),
        tol=(0.006, "m", "height tolerance"),
        tilt_deg=(6.0, "deg", "largest tilt that counts as seated"),
        half_width=(0.25, "m", "|x| limit (between the side frames)"),
        under=({}, "m", "{plate: underside height in the plate body frame}"),
    )

    def setup(self, info):
        if not self.p["grooves"]:
            raise ValueError(f"behaviour {self.name} (S05SlotIndex): grooves must not be empty")
        self.s.update(slots={}, heights={})

    def step(self, inp, dt):
        p, s = self.p, self.s
        o, Rf = inp["frame"]
        plates = inp["plates"]
        items = tuple(plates.items() if isinstance(plates, dict) else enumerate(plates))
        # Poses are mutable MuJoCo views. Include both rotations, the groove
        # layout and per-plate offsets, including for same-tick adjustments.
        key = (
            geometry_key(o),
            geometry_key(Rf),
            tuple(p["grooves"]),
            p["tol"],
            p["tilt_deg"],
            p["half_width"],
            tuple((name, geometry_key(pos), geometry_key(R), p["under"].get(name, 0.0)) for name, (pos, R) in items),
        )
        cached = getattr(self, "_slot_result", None)
        if cached is not None and cached[0] == key:
            s["slots"].update(cached[1])
            s["heights"].update(cached[2])
            return None
        for name, (pos, R) in items:
            rel = (np.asarray(pos) - np.asarray(o)) @ np.asarray(Rf)
            zu = float(rel[2]) + float(p["under"].get(name, 0.0))
            tilt = math.degrees(math.acos(max(-1.0, min(1.0, float(np.asarray(Rf)[:, 2] @ np.asarray(R)[:, 2])))))
            k = -1
            if abs(rel[0]) < p["half_width"] and tilt < p["tilt_deg"]:
                d = [abs(zu - g) for g in p["grooves"]]
                j = int(np.argmin(d))
                if d[j] <= p["tol"]:
                    k = j
            s["slots"][name] = k
            s["heights"][name] = round(zu, 4)
        self._slot_result = (key, {n: s["slots"][n] for n, _ in items}, {n: s["heights"][n] for n, _ in items})
        return None


@register
class S05Radio(Behavior):
    """The bedside radio's state, minimal. Always powered (switch-only rule): the volume knob's first stop is "off"
    (its click switch), any other stop is on at that volume. While on it plays the station of the band and tuning knobs and emits a
    "radio" sound event every period_s (no audio; the sound field carries the event). Knob forces are the StopDetents'."""

    every_s = 0.05
    fields = ("sound",)
    outputs = dict(indicator=Out("emission", "Tuning lens while a station is playing"))
    inputs = dict(
        volume=In("observable", "volume detent index (0 = off)"),
        band=In("observable", "band label (FM / AM)"),
        station=In("observable", "tuning detent label (frequency)"),
        t=In("time"),
    )
    params = dict(
        period_s=(5.0, "s", "interval of the radio sound events while playing"),
        db_max=(65.0, "dB(A)", "loudness at full volume, 1 m"),
        steps=(10, "", "volume stops above off"),
    )
    observables = dict(
        on=Obs("bool", "", "switched on (volume above off)"),
        volume=Obs("int", "", "volume step 0-10"),
        band=Obs("str", "", "FM / AM"),
        station=Obs("str", "", "tuned frequency label"),
        playing=Obs("bool", "", "sound is playing now"),
        sound_count=Obs("int", "times", "radio sound events emitted"),
    )

    def setup(self, info):
        self.s.update(on=False, volume=0, band="", station="", playing=False, sound_count=0, _next=-1.0)

    def step(self, inp, dt):
        s, p = self.s, self.p
        vol = int(inp["volume"] or 0)
        s.update(
            on=vol > 0, volume=vol, band=str(inp["band"] or ""), station=str(inp["station"] or ""), playing=vol > 0
        )
        t = float(inp["t"])
        if vol <= 0:
            s["_next"] = -1.0
            return {"indicator": [0.0, 1.0, 0.08, 0.02]}
        if s["_next"] < 0 or t >= s["_next"]:
            db = p["db_max"] - 30.0 * (1.0 - vol / float(p["steps"]))
            self.f["sound"].emit(self.name, "radio", time=t, loudness_db=round(db, 1))
            s["sound_count"] += 1
            s["_next"] = t + p["period_s"]
        return {"indicator": [1.0, 1.0, 0.08, 0.02]}

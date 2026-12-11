"""Behaviour types of S05 that the engine's library does not have. Each reads real joints and poses only (the mechanism is real
contact and joints); none moves a body by script.

  S05TwoBayFeeder   one tray opens per full plunger stroke; a portion counts
                    when its grains have physically passed the port and dropped below the waterline.
  S05Scoop          a dipper (a LiquidContainer) dipped into another container's water fills from it.
  S05TeachingClock  reads the two free hands of a teaching clock as a time.
  S05GlobeFacing    reads the globe's spin as the longitude facing a given direction.
  S05CrankCounter   counts crank turns made while a pencil sits in the sharpener's seat.
"""
import math

import numpy as np

from roboaide.behaviors.core import Behavior, In, Obs, Out, register


@register
class S05TwoBayFeeder(Behavior):
    """Two-bay dry feeder: each full plunger stroke (past `pressed`, re-armed below `returned`) opens the next tray; three grains per
    tray fall through the side port into the tank. A portion counts only when all its grains crossed the port box and went below
    the waterline (tank frame coordinates)."""
    inputs = dict(button=In("joint_pos", "spring plunger travel"),
                  tank=In("frame_pose", "tank frame: origin at the tank centre on its floor, axes along the tank"),
                  grains=In("body_pose", "three grains per tray, tray 0 first", many=True))
    outputs = dict(gates=Out("actuator_target", "position actuators of the two trays", many=True))
    observables = dict(portions=Obs("int", "portions", "trays whose grains all reached the water"),
                       strokes=Obs("int", "strokes", "full plunger strokes that opened a tray"),
                       presses=Obs("int", "presses", "full plunger strokes, including those with no tray left"))
    params = dict(pressed=(0.024, "m", "travel that counts as a full press"), returned=(0.0025, "m", "travel that re-arms"),
                  open=(0.027, "m", "tray opening target"), port=([[0.28, 0.33], [-0.035, 0.035], [0.25, 0.32]], "m", "port box in tank frame"),
                  waterline=(0.27, "m", "water surface height in the tank frame"), half=([0.315, 0.147], "m", "tank inner half size x, y"))

    def setup(self, info):
        if len(info["grains"]) != 6:
            raise ValueError("the two-bay feeder needs six grains")
        self.s.update(armed=True, portions=0, strokes=0, presses=0, crossed=[False] * 6, arrived=[False] * 6, gates=[0.0, 0.0])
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
        trays = [all(s["arrived"][3 * i:3 * i + 3]) for i in range(2)]
        s["portions"] = sum(trays)
        for i, done in enumerate(trays):
            if done:
                s["gates"][i] = 0.0
        return {"gates": list(s["gates"])} if s["gates"] != old else None


@register
class S05Scoop(Behavior):
    """A dipper fills from the water of another container when its opening is inside that container's cavity footprint, below its
    water surface, and points up. Volume moves between the two liquid-field containers (no new water is made)."""
    inputs = dict(opening=In("frame_pose", "the dipper's opening frame (z out of the mouth)"), t=In("time", ""))
    outputs = {}
    observables = dict(scooping=Obs("bool", "", "filling right now"), scooped_l=Obs("float", "L", "total taken from sources"))
    params = dict(dipper=("", "", "the dipper's name in the liquid field"), sources=([], "", "containers it can dip into"),
                  rate_l_s=(0.8, "L/s", "filling rate when submerged"), margin=(0.005, "m", "how far below the surface the mouth must be"))
    fields = ("liquid",)

    def setup(self, info):
        self.s.update(scooping=False, scooped_l=0.0)

    def step(self, inp, dt):
        L, p, s = self.f["liquid"], self.p, self.s
        pos, R = inp["opening"]
        s["scooping"] = False
        if R[2, 2] < 0.5:
            return None
        cd, sd = L.s["c"][p["dipper"]], L.static[p["dipper"]]
        room = sd["cap"] - cd["V"]
        if room <= 1e-6:
            return None
        for src in p["sources"]:
            c, st = L.s["c"][src], L.static[src]
            if c["pos"] is None or c["V"] <= 0:
                continue
            level = min(c["V"] * 1e-3 / (math.pi * st["r"] ** 2), st["h"])
            surface = c["pos"][2] - st["h"] + level
            if math.hypot(pos[0] - c["pos"][0], pos[1] - c["pos"][1]) < st["r"] - 0.01 and pos[2] < surface - p["margin"]:
                q = min(p["rate_l_s"] * dt, room, c["V"])
                got = L.remove(src, q)
                L.add(p["dipper"], got, L.temp(src), kind=c["kind"])
                s["scooped_l"] += got
                s["scooping"] = True
                break
        return None


def _deg(a):
    return math.degrees(a) % 360.0


@register
class S05TeachingClock(Behavior):
    """Teaching clock with two independent hands (hinges, 0 at twelve, positive clockwise seen from the front)."""
    inputs = dict(hour=In("joint_pos", "hour hand hinge"), minute=In("joint_pos", "minute hand hinge"))
    outputs = {}
    observables = dict(time_text=Obs("str", "", "HH:MM read from the hands"), hour=Obs("int", "", "1-12"), minute=Obs("int", "", "0-59"),
                       consistent=Obs("bool", "", "hour hand within 5 deg of where the minute hand puts it"))

    def setup(self, info):
        self.s.update(time_text="12:00", hour=12, minute=0, consistent=True)

    def step(self, inp, dt):
        ha, ma = _deg(inp["hour"]), _deg(inp["minute"])
        minute = int(round(ma / 6.0)) % 60
        hour = int(((ha - minute * 0.5) % 360.0 + 15.0) // 30.0) % 12
        hour = 12 if hour == 0 else hour
        ideal = ((hour % 12) * 30.0 + minute * 0.5) % 360.0
        self.s.update(hour=hour, minute=minute, time_text=f"{hour}:{minute:02d}",
                      consistent=abs((ha - ideal + 180.0) % 360.0 - 180.0) <= 5.0)


@register
class S05GlobeFacing(Behavior):
    """Desk globe: the spin hinge angle gives the longitude that faces the reference direction (lon0 at angle 0; turning the globe
    eastward-forward by +a brings lon0 - a to the front)."""
    inputs = dict(spin=In("joint_pos", "globe spin hinge"))
    outputs = {}
    observables = dict(facing_lon=Obs("float", "deg", "longitude facing the reference direction"), region=Obs("str", "", "named region in front"))
    params = dict(lon0=(0.0, "deg", "longitude in front at angle 0"),
                  regions=({"China": [75.0, 135.0], "Africa": [-15.0, 50.0], "Americas": [-125.0, -40.0], "Pacific": [150.0, -150.0]}, "",
                           "longitude ranges [west, east]"))

    def setup(self, info):
        self.s.update(facing_lon=0.0, region="")

    def step(self, inp, dt):
        lon = (self.p["lon0"] - math.degrees(inp["spin"]) + 180.0) % 360.0 - 180.0
        region = ""
        for name, (w, e) in self.p["regions"].items():
            if (w <= lon <= e) if w <= e else (lon >= w or lon <= e):
                region = name
                break
        self.s.update(facing_lon=round(lon, 2), region=region)


@register
class S05CrankCounter(Behavior):
    """Crank pencil sharpener: turns of the crank hinge are counted per pencil while that pencil sits in the seat (its tip frame within
    `tol` of the seat frame)."""
    inputs = dict(crank=In("joint_pos", "crank hinge"), seat=In("frame_pose", "seat frame at the blade"),
                  pencils=In("frame_pose", "tip frames of the pencils", many=True))
    outputs = {}
    observables = dict(turns=Obs("float", "turns", "total crank turns"), seated=Obs("str", "", "pencil in the seat"),
                       sharpened=Obs("dict", "turns", "turns made on each pencil while seated"))
    params = dict(tol=(0.012, "m", "seat capture distance"), names=([], "", "pencil names, in the order of the pencils binding"))

    def setup(self, info):
        self.s.update(turns=0.0, seated="", sharpened={}, last=None)

    def step(self, inp, dt):
        s = self.s
        a = float(inp["crank"])
        d = 0.0 if s["last"] is None else abs(a - s["last"])
        s["last"] = a
        s["turns"] += d / (2 * math.pi)
        seat, _ = inp["seat"]
        names = self.p["names"] or [f"p{i}" for i in range(len(inp["pencils"]))]
        s["seated"] = ""
        for n, (tip, _) in zip(names, inp["pencils"]):
            if np.linalg.norm(np.asarray(tip) - seat) < self.p["tol"]:
                s["seated"] = n
                s["sharpened"][n] = round(s["sharpened"].get(n, 0.0) + d / (2 * math.pi), 4)
                break


@register
class S05BoltLatch(Behavior):
    """Craft drawer crossbolt: the bolt is a real slide with a real pin that
    stops against a real keeper; this only reads the state. latched: drawer shut and the bolt thrown far enough that its pin is in
    the keeper."""
    inputs = dict(drawer=In("joint_pos", "drawer slide (0 shut, travel outwards)"), bolt=In("joint_pos", "bolt slide (0 retracted)"))
    outputs = {}
    observables = dict(closed=Obs("bool", "", "drawer shut"), latched=Obs("bool", "", "bolt pin in the keeper with the drawer shut"),
                       open_mm=Obs("float", "mm", "drawer opening"), bolt_mm=Obs("float", "mm", "bolt travel"))
    params = dict(closed_tol=(0.0028, "m", "shut within this"), engaged=(0.012, "m", "bolt travel that puts the pin in the keeper"))

    def setup(self, info):
        self.s.update(closed=True, latched=False, open_mm=0.0, bolt_mm=0.0)

    def step(self, inp, dt):
        x, b = abs(float(inp["drawer"])), float(inp["bolt"])
        closed = x <= self.p["closed_tol"]
        self.s.update(closed=closed, latched=bool(closed and b >= self.p["engaged"]), open_mm=round(x * 1e3, 2), bolt_mm=round(b * 1e3, 2))


@register
class S05SlotIndex(Behavior):
    """Which groove of a grooved frame each loose plate rests in (the adjustable study chair: seat and footrest boards slid into
    one of sixteen groove pairs). A plate counts as in groove k when its underside is within `tol` of that groove's floor, it lies
    level (tilt below `tilt_deg`) and between the side frames; otherwise its slot is -1 (out, being moved, or jammed between
    grooves)."""
    inputs = dict(frame=In("body_pose", "the chair frame"), plates=In("body_pose", "{plate name: body}", many=True))
    outputs = {}
    observables = dict(slots=Obs("dict", "", "{plate: groove index 0.. (bottom up) or -1}"),
                       heights=Obs("dict", "m", "{plate: height of the plate underside above the frame origin}"))
    params = dict(grooves=([], "m", "groove floor heights in the frame (bottom up)"), tol=(0.006, "m", "height tolerance"),
                  tilt_deg=(6.0, "deg", "largest tilt that counts as seated"), half_width=(0.25, "m", "|x| limit (between the side frames)"),
                  under=({}, "m", "{plate: underside height in the plate body frame}"))

    def setup(self, info):
        if not self.p["grooves"]:
            raise ValueError(f"behaviour {self.name} (S05SlotIndex): grooves must not be empty")
        self.s.update(slots={}, heights={})

    def step(self, inp, dt):
        p, s = self.p, self.s
        o, Rf = inp["frame"]
        plates = inp["plates"]
        items = plates.items() if isinstance(plates, dict) else enumerate(plates)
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
        return None


@register
class S05Radio(Behavior):
    """The bedside radio's state, minimal. Battery powered (switch-only rule): the volume knob's first stop is "off"
    (its click switch), any other stop is on at that volume. While on it plays the station of the band and tuning knobs and emits a
    "radio" sound event every period_s (no audio; the sound field carries the event). Knob forces are the StopDetents'."""
    every = 25
    fields = ("sound",)
    inputs = dict(volume=In("observable", "volume detent index (0 = off)"), band=In("observable", "band label (FM / AM)"),
                  station=In("observable", "tuning detent label (frequency)"), t=In("time"))
    params = dict(period_s=(5.0, "s", "interval of the radio sound events while playing"), db_max=(65.0, "dB(A)", "loudness at full volume, 1 m"),
                  steps=(10, "", "volume stops above off"))
    observables = dict(on=Obs("bool", "", "switched on (volume above off)"), volume=Obs("int", "", "volume step 0-10"),
                       band=Obs("str", "", "FM / AM"), station=Obs("str", "", "tuned frequency label"),
                       playing=Obs("bool", "", "sound is playing now"), sound_count=Obs("int", "times", "radio sound events emitted"))

    def setup(self, info):
        self.s.update(on=False, volume=0, band="", station="", playing=False, sound_count=0, _next=-1.0)

    def step(self, inp, dt):
        s, p = self.s, self.p
        vol = int(inp["volume"] or 0)
        s.update(on=vol > 0, volume=vol, band=str(inp["band"] or ""), station=str(inp["station"] or ""), playing=vol > 0)
        t = float(inp["t"])
        if vol <= 0:
            s["_next"] = -1.0
            return None
        if s["_next"] < 0 or t >= s["_next"]:
            db = p["db_max"] - 30.0 * (1.0 - vol / float(p["steps"]))
            self.f["sound"].emit(self.name, "radio", time=t, loudness_db=round(db, 1))
            s["sound_count"] += 1
            s["_next"] = t + p["period_s"]
        return None

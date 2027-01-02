"""Vital signs: upper-arm blood-pressure monitor with tubed cuff, dial bathroom scale, dial grip dynamometer.

What is real physics and what is computed:
    BPMonitor    real: the travel of the two keys, the cuff clamshell opening and closing, the tube links, the plug being pulled out
                 (the pull on its weld) and the place it is pushed back to. Computed: whether the cuff is closed round someone's upper
                 arm, the inflate / deflate cycle and the reading, error codes, memory, the plug latching and letting go (weld on/off).
    GripDyno     real: the spring travel of the pull-bar carriage, the rack driving the main pointer, the main pointer's pin pushing
                 the peak follower (contact), the follower held at the maximum by friction, the reset knob turning it back, the
                 locating pin in the span holes. Computed: the resident's grip force (her hand is kinematic; the force from her role
                 card is put on the carriage joint here), the reading and the record.
The bathroom scale's reading is DialScale (kitchen_aids); the pill catch box of the blister press (not ported here) used RegionCount.
"""

import math

import numpy as np

from robocare.behaviors.core import Behavior, G, In, Obs, Out, _frac, register, travel

# grip dynamometer spec (as built into grip_dynamometer_dial's meta "dyno")
GRIP_SPEC = dict(full_kg=100.0, arc_deg=300.0, stops=[-0.0075, 0.0, 0.0075, 0.015, 0.0225], span0=0.0425)
LCD_BASE = (
    "prints/fx_o/bpm_lcd_base_{}.png"  # static screen backgrounds (legend, ghost segments, battery) baked at port time
)


def bp_screen(phase="off", sys_=0, dia=0, pulse=0, pressure=0.0, error="", heart=False):
    """The monitor's segment LCD (56 x 44 mm at 24 px/mm). The fixed legend, the ghost segments and the battery are a print baked at
    port time (assets LCD_BASE, on / off); this draws only what changes: the digits, MEM, the heart and the grade arrow."""
    import os

    from PIL import Image, ImageDraw

    from robocare import paths
    from robocare.render import device_screens

    ppm = 24
    on = phase != "off"
    bg = (168, 184, 166) if on else (122, 132, 120)
    im = Image.open(os.path.join(paths.ASSETS, LCD_BASE.format("on" if on else "off"))).convert("RGB")
    d = ImageDraw.Draw(im, "RGBA")
    ink = (22, 28, 24)
    fb, fm, fs = (device_screens._truetype(device_screens.SEVEN_SEGMENT_FONT, s * ppm) for s in (14.0, 11.0, 6.4))
    xr = 41.0 * ppm
    rows = [(fb, 16.5), (fm, 30.5), (fs, 41.0)]
    vals = ["", "", ""]
    if phase == "selftest":
        vals = ["888", "888", "888"]
    elif phase in ("inflate", "deflate"):
        vals = [f"{pressure:.0f}", "", ""]
    elif phase in ("result", "memory"):
        vals = [f"{sys_}" if sys_ else "---", f"{dia}" if dia else "---", f"{pulse}" if pulse else "---"]
    elif phase == "error":
        vals = [error, "", ""]
    for (f, yb), v in zip(rows, vals):
        if f and v and on:
            d.text((xr, yb * ppm), v, font=f, fill=ink, anchor="rs")
    if on and phase == "memory":
        device_screens.rounded_rect(d, (44.5 * ppm, 30.0 * ppm, 53.5 * ppm, 35.0 * ppm), 0.8 * ppm, fill=ink)
        device_screens.draw_text(im, (49 * ppm, 32.5 * ppm), "MEM", 2.4 * ppm, bg, "Bold")
    if on and (heart or phase == "result"):  # heart, blinking while deflating
        hx, hy, s = 49.5 * ppm, 39.0 * ppm, 1.3 * ppm
        d.ellipse((hx - 2 * s, hy - 1.6 * s, hx, hy + 0.2 * s), fill=ink)
        d.ellipse((hx, hy - 1.6 * s, hx + 2 * s, hy + 0.2 * s), fill=ink)
        d.polygon([(hx - 1.95 * s, hy - 0.4 * s), (hx + 1.95 * s, hy - 0.4 * s), (hx, hy + 2.0 * s)], fill=ink)
    if on and phase == "result" and sys_:  # WHO grade arrow (the colour bar is printed on the panel)
        lvl = 0 if sys_ < 120 else 1 if sys_ < 130 else 2 if sys_ < 140 else 3 if sys_ < 160 else 4 if sys_ < 180 else 5
        y = (6.0 + lvl * 6.2) * ppm
        d.polygon([(0.6 * ppm, y - 1.2 * ppm), (0.6 * ppm, y + 1.2 * ppm), (2.6 * ppm, y)], fill=ink)
    return device_screens.add_noise(im, 1.2, 7)


def _screen_image(phase="off", sys_=0, dia=0, pulse=0, pressure=0.0, error="", heart=False):
    """Path of the drawn LCD picture (cached by state in the run-time screen cache)."""
    from robocare.render import device_screens

    if phase == "off":
        name = "bp_off"
    elif phase in ("inflate", "deflate"):
        name = f"bp_p{int(round(pressure))}{'_h' if heart else ''}"
    elif phase == "error":
        name = f"bp_{error}"
    else:
        name = f"bp_{phase}_{sys_}_{dia}_{pulse}"
    return device_screens._cached_file(name, lambda: bp_screen(phase, sys_, dia, pulse, pressure, error, heart))


# ====================================================================== upper-arm blood-pressure monitor
@register
class BPMonitor(Behavior):
    """Upper-arm electronic blood-pressure monitor: press START -> self test 1.5 s -> inflate (25 mmHg/s to systolic + 30) -> deflate
    (about 14 s, heart blinking) -> show systolic / diastolic / pulse and store them in memory.
    Conditions: the tube is plugged in (plug weld active) and the cuff is closed round someone's upper arm (cuff_on_arm). Not
    plugged: no pressure, E1 after 6 s; cuff not on, or the arm not level: E2; the cuff leaves the arm or the arm moves more than
    move_mm during a measurement: E3. START during a measurement stops it (deflate, off). MEM shows the last reading. Off after
    60 s without use.
    Plug: while the weld is active, a pull above unplug_n held for 30 ms pulls it out (weld off); with the plug tip within
    replug_mm of the socket and its axis aligned (within 15 deg) it goes back in (weld captured at the current relative pose)."""

    every_s = 0.01
    contract = (
        "Monitor: START and MEM key joints, socket frame `socket` (z axis pointing out). Cuff: clamshell joint (0 = closed), "
        "centre frame `center` (z along the cuff axis), plug tip frame `plug_tip`; one weld holding the plug on the monitor "
        "(bp_equality). Person side: an upper-arm frame (origin on the bone axis mid upper arm, z along the upper arm)."
    )
    inputs = dict(
        start=In("joint_pos", "START key"),
        mem=In("joint_pos", "MEM key"),
        cuff_open=In("joint_pos", "cuff clamshell joint"),
        cuff=In("frame_pose", "cuff centre frame"),
        arms=In("frame_pose", "{person: upper-arm frame}", many=True, required=False),
        plug=In("frame_pose", "plug tip frame"),
        socket=In("frame_pose", "socket frame"),
        plug_force=In("constraint_force", "constraint force of the plug weld"),
        t=In("time"),
    )
    outputs = dict(
        plug_weld=Out("equality_active", "plug weld on/off"),
        plug_capture=Out(
            "equality_capture", "re-capture the weld at the current relative pose when plugged (bind the same weld)"
        ),
        screen=Out("image", "LCD picture (absolute path of the drawn image)"),
        backlight=Out("emission", "backlight"),
        text=Out("text", "screen text (timeline only)"),
    )
    params = dict(
        values=({}, "", "{person: [systolic, diastolic, pulse]}"),
        inflate_rate=(25.0, "mmHg/s", "inflation rate"),
        deflate_s=(14.0, "s", "deflation time"),
        selftest_s=(1.5, "s", "self test at power-on"),
        e1_s=(6.0, "s", "no pressure for this long: E1"),
        e2_s=(3.0, "s", "cuff not on for this long: E2"),
        off_s=(60.0, "s", "auto off after this long unused"),
        mem_s=(6.0, "s", "how long a memory reading is shown"),
        lateral_mm=(
            18.0,
            "mm",
            "upper-arm axis within this of the cuff axis counts as on (cuff bore 100 mm, thinnest upper arm 70 mm; an arm lying in the lower shell is 11-15 mm off)",
        ),
        along_mm=(35.0, "mm", "offset along the cuff axis"),
        max_angle_deg=(20.0, "deg", "angle between upper arm and cuff axis"),
        closed_deg=(5.0, "deg", "clamshell open less than this counts as closed"),
        level_deg=(40.0, "deg", "cuff axis steeper than this to the horizontal: arm not level"),
        move_mm=(20.0, "mm", "cuff moved more than this since the start of a measurement: moved"),
        unplug_n=(6.0, "N", "pull needed to unplug (real 5-15 N)"),
        unplug_s=(0.03, "s", ""),
        replug_mm=(3.0, "mm", "plug tip this close to the socket plugs in"),
        rearm_mm=(
            8.0,
            "mm",
            "after unplugging, the plug must first leave the socket by this much before pushing back in counts",
        ),
        press_frac=(0.6, "", "a key past this fraction of its travel is pressed"),
        images=(True, "", "output screen pictures"),
    )
    observables = dict(
        on=Obs("bool", "", "screen lit"),
        phase=Obs("str", "", "off / selftest / inflate / deflate / result / error / memory"),
        measuring=Obs("bool", "", "measuring (self test, inflate, deflate)"),
        pressure_mmhg=Obs("float", "mmHg", "cuff pressure"),
        sys=Obs("int", "mmHg", "systolic on the screen (0 when none)"),
        dia=Obs("int", "mmHg", "diastolic on the screen"),
        pulse=Obs("int", "1/min", "pulse on the screen"),
        error=Obs(
            "str",
            "",
            "error code: '' / E1 (not plugged, leak) / E2 (cuff not on or arm not level) / E3 (moved during the measurement)",
        ),
        cuff_on_arm=Obs("bool", "", "cuff closed round someone's upper arm now"),
        who=Obs("str", "", "whose upper arm"),
        plugged=Obs("bool", "", "tube plug plugged in"),
        cuff_open_deg=Obs("float", "deg", "clamshell opening"),
        measure_count=Obs("int", "", "completed measurements"),
        memory=Obs("list", "", "memory: [[time s, person, systolic, diastolic, pulse], ...]"),
        text=Obs("str", "", "screen text"),
        log=Obs("list", "", "[time s, event, note]"),
    )

    def setup(self, info):
        self.st = travel(info["start"], "auto", self.name)
        self.mm = travel(info["mem"], "auto", self.name)
        self.names = list(info.get("arms", {}) or {})
        self._img_key, self._img = None, None
        self.s.update(
            on=False,
            phase="off",
            measuring=False,
            pressure_mmhg=0.0,
            sys=0,
            dia=0,
            pulse=0,
            error="",
            cuff_on_arm=False,
            who="",
            plugged=bool(info["plug_weld"]["active"]),
            cuff_open_deg=0.0,
            measure_count=0,
            memory=[],
            text="",
            log=[],
            _vals={k: [int(x) for x in v] for k, v in self.p["values"].items()},
            _ps=False,
            _pm=False,
            _t0=0.0,
            _last=0.0,
            _who="",
            _c0=[0, 0, 0],
            _target=0.0,
            _pull=0.0,
            _pd=0.0,
            _armed=False,
        )
        return dict(screen="off", backlight=0.0, text="")

    def _ev(self, t, e, note=""):
        self.s["log"].append([round(float(t), 2), e, note])
        del self.s["log"][:-60]

    def _sample_ports(self, readers):
        """A welded plug senses tension. A loose plug senses its pose."""
        attached = [(key, read) for key, read in readers if key != "plug"]
        loose = [(key, read) for key, read in readers if key != "plug_force"]
        return lambda: attached if self.s["plugged"] else loose

    def _needs_arm(self, inp):
        # During a measurement the arm identity distinguishes E2 from E3,
        # even for an open cuff. A zero-length self-test can start now.
        return (
            self.s["phase"] in ("selftest", "inflate", "deflate")
            or self.p["selftest_s"] <= 0
            or round(math.degrees(inp["cuff_open"]), 2) < self.p["closed_deg"]
        )

    _read_if = {"arms": (("cuff_open",), _needs_arm)}

    def _arm(self, inp):
        p = self.p
        c, R = inp["cuff"]
        ax = R[:, 2]
        if abs(math.degrees(math.asin(min(1.0, abs(ax[2]))))) > p["level_deg"]:
            return "", "level"
        for n, (o, Ra) in (inp.get("arms") or {}).items():
            v = o - c
            along = float(v @ ax)
            if not abs(along) < p["along_mm"] / 1000:
                continue
            if not np.linalg.norm(v - along * ax) < p["lateral_mm"] / 1000:
                continue
            ang = math.degrees(math.acos(min(1.0, abs(float(ax @ Ra[:, 2])))))
            if ang < p["max_angle_deg"]:
                return n, ""
        return "", "no_arm"

    def step(self, inp, dt):
        s, p, t = self.s, self.p, inp["t"]
        out = {}
        # ---- plug
        o, Ro = inp["socket"]
        a = Ro[:, 2]
        if s["plugged"]:
            pull = -float(np.asarray(inp["plug_force"]) @ a)
            s["_pull"] = s["_pull"] + dt if pull > p["unplug_n"] else 0.0
            if s["_pull"] >= p["unplug_s"]:
                s.update(plugged=False, _pull=0.0, _armed=False)
                out["plug_weld"] = False
                self._ev(t, "unplug")
        else:
            q, Rq = inp["plug"]
            dq = np.linalg.norm(q - o)
            if dq > p["rearm_mm"] / 1000:
                s["_armed"] = (
                    True  # it can go back in only after it has left the socket (just pulled, it is still at the mouth)
                )
            if s["_armed"] and dq < p["replug_mm"] / 1000 and float(Rq[:, 2] @ a) > math.cos(math.radians(15)):
                s["plugged"] = True
                out["plug_capture"] = True
                out["plug_weld"] = True
                self._ev(t, "plug")
        # ---- cuff
        s["cuff_open_deg"] = round(math.degrees(inp["cuff_open"]), 2)
        who, why = self._arm(inp)
        on_arm = bool(who) and s["cuff_open_deg"] < p["closed_deg"]
        s.update(cuff_on_arm=on_arm, who=who if on_arm else "")
        # ---- keys
        fs, fm = _frac(inp["start"], *self.st), _frac(inp["mem"], *self.mm)
        start = mem = False
        if fs > p["press_frac"] and not s["_ps"]:
            s["_ps"], start = True, True
        elif fs < 0.3:
            s["_ps"] = False
        if fm > p["press_frac"] and not s["_pm"]:
            s["_pm"], mem = True, True
        elif fm < 0.3:
            s["_pm"] = False
        if start or mem:
            s["_last"] = t
        ph = s["phase"]
        if start:
            if ph in ("selftest", "inflate", "deflate"):
                s.update(phase="off", on=False, measuring=False, pressure_mmhg=0.0, text="")
                self._ev(t, "stop")
            else:
                s.update(
                    phase="selftest",
                    on=True,
                    measuring=True,
                    error="",
                    sys=0,
                    dia=0,
                    pulse=0,
                    pressure_mmhg=0.0,
                    _t0=t,
                    text="888",
                )
                self._ev(t, "start")
        elif mem and ph in ("off", "result", "error", "memory") and not s["measuring"]:
            if s["memory"]:
                m = s["memory"][-1]
                s.update(
                    phase="memory",
                    on=True,
                    sys=m[2],
                    dia=m[3],
                    pulse=m[4],
                    error="",
                    _t0=t,
                    text=f"M {m[2]}/{m[3]} {m[4]}",
                )
            else:
                s.update(phase="memory", on=True, sys=0, dia=0, pulse=0, error="", _t0=t, text="M ---")
        ph = s["phase"]
        el = t - s["_t0"]
        if ph == "selftest" and el >= p["selftest_s"]:
            s.update(phase="inflate", _t0=t, _who=who, text="0", _c0=list(map(float, inp["cuff"][0])))
            v = s["_vals"].get(who) if on_arm else None
            s["_target"] = float(min(v[0] + 30, 280)) if v else 180.0
        elif ph == "inflate":
            moved = np.linalg.norm(np.asarray(inp["cuff"][0]) - np.asarray(s["_c0"])) > p["move_mm"] / 1000
            if not s["plugged"]:
                s["pressure_mmhg"] = 0.0
                if el >= p["e1_s"]:
                    self._err(t, "E1")
            elif not on_arm or who != s["_who"]:
                s["pressure_mmhg"] = min(s["pressure_mmhg"] + p["inflate_rate"] * 2.2 * dt, 40.0)
                if el >= p["e2_s"]:
                    self._err(t, "E3" if s["_who"] and who != s["_who"] else "E2")
            elif moved:
                self._err(t, "E3", "moved")
            else:
                s["pressure_mmhg"] = min(s["pressure_mmhg"] + p["inflate_rate"] * dt, s["_target"])
                if s["pressure_mmhg"] >= s["_target"]:
                    s.update(phase="deflate", _t0=t)
            if s["phase"] == "inflate":
                s["text"] = f"{s['pressure_mmhg']:.0f}"
        elif ph == "deflate":
            moved = np.linalg.norm(np.asarray(inp["cuff"][0]) - np.asarray(s["_c0"])) > p["move_mm"] / 1000
            if not s["plugged"]:
                self._err(t, "E1")
            elif not on_arm or who != s["_who"] or moved:
                self._err(t, "E3", "moved" if moved else (why or ("open" if who else "off_arm")))
            else:
                v = s["_vals"].get(who, [120, 80, 72])
                low = v[1] - 15.0
                s["pressure_mmhg"] = max(s["_target"] - (s["_target"] - low) * el / p["deflate_s"], 0.0)
                s["text"] = f"{s['pressure_mmhg']:.0f}"
                if el >= p["deflate_s"]:
                    s.update(
                        phase="result",
                        measuring=False,
                        pressure_mmhg=0.0,
                        sys=v[0],
                        dia=v[1],
                        pulse=v[2],
                        _t0=t,
                        _last=t,
                        text=f"{v[0]}/{v[1]} {v[2]}",
                    )
                    s["measure_count"] += 1
                    s["memory"].append([round(t, 2), who, v[0], v[1], v[2]])
                    del s["memory"][:-60]
                    self._ev(t, "result", f"{who} {v[0]}/{v[1]} {v[2]}")
        elif ph == "memory" and el >= p["mem_s"]:
            s.update(phase="off", on=False, sys=0, dia=0, pulse=0, text="")
        if s["phase"] in ("result", "error") and t - s["_last"] >= p["off_s"]:
            s.update(phase="off", on=False, text="", sys=0, dia=0, pulse=0)
        out.update(backlight=0.8 if s["on"] else 0.0, text=s["text"])
        if p["images"]:
            key = (s["phase"], s["text"], s["error"], int(t * 2) % 2 if s["phase"] == "deflate" else 0)
            if key != self._img_key:
                self._img_key = key
                try:
                    self._img = _screen_image(
                        s["phase"], s["sys"], s["dia"], s["pulse"], s["pressure_mmhg"], s["error"], heart=bool(key[3])
                    )
                except Exception:
                    self._img = None
            out["screen"] = self._img or ("off" if not s["on"] else "")
        return out

    def _err(self, t, code, why=""):
        self.s.update(
            phase="error",
            measuring=False,
            error=code,
            pressure_mmhg=0.0,
            sys=0,
            dia=0,
            pulse=0,
            text=code,
            _t0=t,
            _last=t,
        )
        self._ev(t, "error", f"{code} {why}".strip())

    def command(self, verb, inp, target=None, sys=None, dia=None, pulse=None, **kw):
        if verb == "set":
            if target is None and len(self.names) == 1:
                target = self.names[0]
            if target not in self.names:
                return dict(ok=False, reason=f"no person {target!r}; known: {self.names}")
            old = self.s["_vals"].get(target, [120, 80, 72])
            self.s["_vals"][target] = [
                int(sys if sys is not None else old[0]),
                int(dia if dia is not None else old[1]),
                int(pulse if pulse is not None else old[2]),
            ]
            return dict(ok=True)
        return super().command(verb, inp)


# ====================================================================== grip dynamometer
@register
class GripDyno(Behavior):
    """Reading of a dial grip dynamometer and the resident's grip. Reading: main pointer angle -> kg now; peak follower angle -> peak kg
    (the red needle on the dial); the span step from the span joint and the locating pin.
    The resident squeezes with command squeeze(who, kg, hold_s): only while her palm frame is within `reach` of the dynamometer's
    `hand` frame (she holds it); the force ramps to kg x g over ramp_s, holds for hold_s, releases over 0.3 s, applied on the
    pull-bar carriage joint (scripted, her hand is kinematic). Pointer, follower and spring respond physically. A robot squeezing
    with its gripper needs no command."""

    every_s = 0.0
    contract = "Main pointer and peak follower (same axis and sense, zero at qpos0), pull-bar carriage, span and locating-pin joints; grip frame `hand`."
    inputs = dict(
        pointer=In("joint_pos", "main pointer"),
        peak=In("joint_pos", "peak follower"),
        squeeze=In("joint_pos", "pull-bar carriage"),
        span=In("joint_pos", "span"),
        release=In("joint_pos", "locating pin (positive = lifted)"),
        grip=In("frame_pose", "grip frame `hand`"),
        hands=In("frame_pose", "{person: palm frame}", many=True, required=False),
        t=In("time"),
    )
    outputs = dict(force=Out("joint_force", "the resident's squeeze (bind the carriage joint)"))
    params = dict(
        full_kg=(100.0, "kg", "full scale"),
        arc_deg=(300.0, "deg", "pointer travel at full scale"),
        stops=([0.0], "m", "joint positions of the span steps"),
        span0=(0.0425, "m", "span at joint 0"),
        values=({}, "kg", "{person: grip strength} (role card; used when the command gives no kg)"),
        reach=(0.06, "m", "palm this close to `hand` counts as holding"),
        ramp_s=(0.8, "s", "force rise time"),
        hold_s=(1.5, "s", "hold time"),
        engaged_mm=(1.0, "mm", "pin lifted less than this is in its hole"),
    )
    observables = dict(
        kg_now=Obs("float", "kg", "main pointer reading now"),
        peak_kg=Obs("float", "kg", "peak follower reading (the grip read off the dial)"),
        span_index=Obs("int", "", "span step 0-4 (-1 when the pin is out or between steps)"),
        span_mm=Obs("float", "mm", "grip span"),
        pin_engaged=Obs("bool", "", "locating pin in a hole"),
        squeezing=Obs("str", "", "person squeezing now, '' when none"),
        reset_ok=Obs("bool", "", "follower at zero (within 0.5 kg)"),
        trials=Obs(
            "list", "", "each squeeze by a person: [start time s, person, force kg, follower reading kg after release]"
        ),
        max_now_kg=Obs("float", "kg", "largest main pointer reading so far"),
    )

    # Commands read the most recently sampled grip and hand poses.
    watch = ("pointer", "peak", "squeeze", "span", "release", "grip", "hands")

    def _active(self):
        if self.s["_sq"]:
            return True
        writer = self._writers["force"]
        slot = getattr(writer, "_force_slot", None)
        if slot is None or getattr(writer, "_contact_neutral", None) != id(writer):
            return True
        array, i = slot
        force = array.item(i)
        return force != 0.0 or math.copysign(1.0, force) < 0.0

    def setup(self, info):
        self.k = self.p["full_kg"] / math.radians(self.p["arc_deg"])
        self.p0, self.k0 = info["pointer"]["qpos0"], info["peak"]["qpos0"]
        self.names = list(info.get("hands", {}) or {})
        self.s.update(
            kg_now=0.0,
            peak_kg=0.0,
            span_index=-1,
            span_mm=0.0,
            pin_engaged=True,
            squeezing="",
            reset_ok=True,
            trials=[],
            max_now_kg=0.0,
            _sq=None,
        )
        return dict(force=0.0)

    def step(self, inp, dt):
        s, p, t = self.s, self.p, inp["t"]
        s["kg_now"] = round((inp["pointer"] - self.p0) * self.k, 2)
        s["peak_kg"] = round((inp["peak"] - self.k0) * self.k, 2)
        s["max_now_kg"] = max(s["max_now_kg"], s["kg_now"])
        s["reset_ok"] = abs(s["peak_kg"]) < 0.5
        sp = inp["span"]
        s["span_mm"] = round((p["span0"] + sp) * 1000, 1)
        s["pin_engaged"] = inp["release"] < p["engaged_mm"] / 1000
        near = [i for i, x in enumerate(p["stops"]) if abs(sp - x) < 0.0015]
        s["span_index"] = near[0] if (near and s["pin_engaged"]) else -1
        F = 0.0
        sq = s["_sq"]
        if sq:
            el = t - sq[0]
            kg = sq[2]
            if el < p["ramp_s"]:
                F = kg * G * el / p["ramp_s"]
            elif el < p["ramp_s"] + sq[3]:
                F = kg * G
            elif el < p["ramp_s"] + sq[3] + 0.3:
                F = kg * G * (1 - (el - p["ramp_s"] - sq[3]) / 0.3)
            elif el > p["ramp_s"] + sq[3] + 0.8:  # recorded 0.5 s after letting go
                s["trials"].append([round(sq[0], 2), sq[1], kg, s["peak_kg"]])
                del s["trials"][:-40]
                s.update(_sq=None, squeezing="")
        return dict(force=F)

    def command(self, verb, inp, who=None, kg=None, hold_s=None, **kw):
        if verb == "squeeze":
            if who is None and len(self.names) == 1:
                who = self.names[0]
            if who not in self.names:
                return dict(ok=False, reason=f"no person {who!r}; known: {self.names}")
            if self.s["_sq"]:
                return dict(ok=False, reason="the previous squeeze is not finished")
            d = float(np.linalg.norm(inp["hands"][who][0] - inp["grip"][0]))
            if d > self.p["reach"]:
                return dict(
                    ok=False, reason=f"{who}'s hand is {d * 1000:.0f} mm from the grip: not holding the dynamometer"
                )
            kgv = float(kg if kg is not None else self.p["values"].get(who, 20.0))
            self.s.update(
                _sq=[float(inp["t"]), who, kgv, float(hold_s if hold_s is not None else self.p["hold_s"])],
                squeezing=who,
            )
            return dict(ok=True)
        return super().command(verb, inp)


# ---------------------------------------------------------------- binding helpers (prefixes default to the published names)
def bp_equality(cuff="blood_pressure_cuff_tubed", monitor="blood_pressure_monitor_arm"):
    """The weld holding the cuff's plug in the monitor (placed at the same origin, the two start plugged in)."""
    return f'<weld name="{cuff}_plug" body1="{monitor}_body" body2="{cuff}_tube11" solimp="0.99 0.999 0.001 0.5 2"/>'


def bindings_bp(
    arms=None, values=None, M="blood_pressure_monitor_arm", C="blood_pressure_cuff_tubed", name="bp", **params
):
    """Upper-arm blood-pressure monitor. arms: {person: upper-arm frame name}; values: {person: [systolic, diastolic, pulse]}."""
    bind = dict(
        start=f"{M}_start",
        mem=f"{M}_mem",
        cuff_open=f"{C}_cuff",
        cuff=f"{C}_center",
        plug=f"{C}_plug_tip",
        socket=f"{M}_socket",
        plug_force=f"{C}_plug",
        plug_weld=f"{C}_plug",
        plug_capture=f"{C}_plug",
        screen=f"{M}_screen",
        backlight=f"{M}_backlight",
        text=f"text:{M}_screen_text",
    )
    if arms:
        bind["arms"] = dict(arms)
    return [dict(name=name, type="BPMonitor", bind=bind, params=dict(values=dict(values or {}), **params))]


def bindings_grip(P="grip_dynamometer_dial", name="grip", hands=None, values=None):
    d = GRIP_SPEC
    bind = dict(
        pointer=f"{P}_pointer",
        peak=f"{P}_peak",
        squeeze=f"{P}_squeeze",
        span=f"{P}_span",
        release=f"{P}_release",
        grip=f"{P}_hand",
        force=f"{P}_squeeze",
    )
    if hands:
        bind["hands"] = dict(hands)
    return [
        dict(
            name=name,
            type="GripDyno",
            bind=bind,
            params=dict(
                full_kg=d["full_kg"],
                arc_deg=d["arc_deg"],
                stops=d["stops"],
                span0=d["span0"],
                values=dict(values or {}),
            ),
        )
    ]

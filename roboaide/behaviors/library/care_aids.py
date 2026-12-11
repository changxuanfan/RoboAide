"""Care aids: dose-counter pump bottle with dose cup, denture soak box with drain basket, full dentures and cleaning
tablets. (The group's forehead thermometer uses AimThermometer of roboaide.behaviors.devices and is not ported here.)

What is real physics and what is computed:
    Detent     real: the ring's rotation, inertia, friction. Computed: the spring pulling it to the nearest step (the detent dimples
               are not modelled as contacts); publishes the current step.
    DosePump   real: pump-head travel, return force, damping; in the locked position the wings rest on the stop and the head cannot be
               pressed (contact). Computed: travel -> amount dispensed, falling into the container right below the outlet or spilt as a
               wet mark; each full press moves the counter wheel's spring set point one step (pawl and check); what is left in the bottle.
    SnapLid    real: the lid's rotation, weight, hinge friction. Computed: the catch spring within a few degrees of closed.
    SoakTimer  real: where the tablet, the dentures and the basket are put. Computed: the tablet dissolving once in the water (its
               collision and look turned off), the state of the solution, how long it soaked, whether it was drained.

Ported from an earlier implementation (not in this repository), logic unchanged; text in English, day-ring labels are English
tokens (DAY_LABELS; the printed ring shows Chinese weekday characters).
"""
import math

import mujoco
import numpy as np

from roboaide.behaviors.core import Behavior, BindingError, In, Obs, Out, _frac, need_stable, register, travel

# catch torque of the soak box lid: with 0.04 N m the lid then stopped at 3.9 deg under 0.05 N m (release at 4 deg), so
# the catch is slightly softer: 0.035 N m still only lifts it about half a degree, 0.05 N m releases it with margin
SNAP_TORQUE = 0.028
DAY_LABELS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")


# ====================================================================== detent
@register
class Detent(Behavior):
    """Detent: a rotating joint (continuous or limited) with a step every step_deg. A spring pulls it to the nearest step; turned
    past the midpoint between two steps it moves to the next one. Publishes the current step index (counted from offset_deg, modulo n)."""
    every = 2
    contract = "One hinge joint (limits optional); the joint needs its own damping (critical about 2*sqrt(k*I), k = torque / half a step in rad)."
    inputs = dict(joint=In("joint_pos", "ring / knob joint"), t=In("time"))
    outputs = dict(spring=Out("joint_spring", "detent spring (bind the same joint)"))
    params = dict(step_deg=(30.0, "deg", "angle per step"), n=(0, "", "steps per turn (0 = no modulo)"), torque=(0.004, "N m", "largest torque to get past a step"),
                  offset_deg=(0.0, "deg", "angle of step 0"), hyst=(0.06, "", "hysteresis of a step change as a fraction of half a step"), labels=(None, "", "names of the steps (list, optional)"))
    observables = dict(index=Obs("int", "", "current step index (after modulo)"), label=Obs("str", "", "name of the current step, '' without labels"),
                       angle_deg=Obs("float", "deg", "joint angle now"), move_count=Obs("int", "", "step changes so far"), last_move_time=Obs("float", "s", "time of the last step change, -1 when none"))

    def setup(self, info):
        p, j = self.p, info["joint"]
        self.step_r = math.radians(p["step_deg"])
        self.off = math.radians(p["offset_deg"])
        self.k = p["torque"] / (self.step_r / 2)
        need_stable(f"behaviour {self.name} (Detent)", j, self.k, info["dt"])
        i = int(round((j["pos"] - self.off) / self.step_r))
        self.s.update(index=0, label="", angle_deg=math.degrees(j["pos"]), move_count=0, last_move_time=-1.0, _i=i)
        self._pub()
        return dict(spring=(self.k, self.off + i * self.step_r))

    def _pub(self):
        s, p = self.s, self.p
        s["index"] = s["_i"] % p["n"] if p["n"] else s["_i"]
        s["label"] = str(p["labels"][s["index"] % len(p["labels"])]) if p["labels"] else ""

    def step(self, inp, dt):
        s = self.s
        q = inp["joint"]
        s["angle_deg"] = math.degrees(q)
        x = (q - self.off) / self.step_r - s["_i"]
        if abs(x) > 0.5 * (1 + self.p["hyst"]):
            s["_i"] = int(round((q - self.off) / self.step_r))
            s["move_count"] += 1
            s["last_move_time"] = inp["t"]
            self._pub()
            return dict(spring=(self.k, self.off + s["_i"] * self.step_r))


# ====================================================================== metering pump with counter wheel
@register
class DosePump(Behavior):
    """Pump bottle: as the pump head moves down it pushes out a proportional amount (dose_l per full press), which falls straight
    down from `outlet` into the container below, or is spilt as a wet mark. Nothing comes out on the return stroke. Each full press
    (past press_frac) moves the counter wheel one step, dispensing or not: like a mechanical counter it counts strokes.
    The lock does not act here: locked, the head is really stopped by the stop plate, so there is no stroke, no dose and no count;
    the twist joint is used only to publish `locked`. What is left in the bottle is a number here (remaining_l), not in the liquid
    field (the bottle is sealed and cannot pour); what falls into a cup goes into the liquid field."""
    every = 2
    fields = ("liquid",)
    contract = ("Pump-head slide joint (with limits and a return spring), frame `outlet` (z down). Optional: the head's twist hinge "
                "(0 = locked), counter-wheel joint `wheel` and its spring output `wheel_spring` (the same joint; the wheel joint has no "
                "limits and has damping).")
    inputs = dict(pump=In("joint_pos", "pump-head slide joint"), outlet=In("frame_pose", "outlet frame"), twist=In("joint_pos", "pump-head twist (lock) joint", required=False),
                  wheel=In("joint_pos", "counter-wheel joint", required=False), t=In("time"))
    outputs = dict(wheel_spring=Out("joint_spring", "counter-wheel spring (bind the counter-wheel joint)", required=False), stream=Out("visible", "stream of gel under the spout"))
    params = dict(dose_l=(0.005, "L", "amount per full press"), volume_l=(0.30, "L", "initial content"), min_l=(0.01, "L", "below this the dip tube cannot reach"),
                  dead_frac=(0.1, "", "no output in this first part of the stroke"), press_frac=(0.9, "", "stroke past this is a full press (counter +1)"), release_frac=(0.1, "", "below this is released"),
                  open_frac=(0.8, "", "twist past this fraction of its travel is unlocked"), step_deg=(36.0, "deg", "counter wheel step"), digits=(10, "", "numbers per wheel turn"),
                  wheel_k=(0.0045, "N m/rad", "counter-wheel spring stiffness"), temp_c=(22.0, "C", "temperature of the content"), kind=("thickener", "", "name of the content (logged; liquid kind of what flows into a cup)"))
    observables = dict(stroke_frac=Obs("float", "", "pump-head stroke now 0-1"), press_count=Obs("int", "", "full presses so far (counter-wheel steps)"),
                       counter=Obs("int", "", "digit in the counter window now (0-9; back to 0 after a full turn)"), locked=Obs("bool", "", "pump head in the locked position (always false without twist)"),
                       remaining_l=Obs("float", "L", "left in the bottle"), dispensed_l=Obs("float", "L", "dispensed so far"), last_dose_l=Obs("float", "L", "amount of the last press (down to release)"),
                       last_target=Obs("str", "", "container the last stream fell into, '' when missed"), doses=Obs("dict", "", "{container: doses received} (amount / dose_l)"),
                       received_l=Obs("dict", "L", "{container: amount received}"), missed_l=Obs("float", "L", "amount missed (spilt)"),
                       dry_count=Obs("int", "", "full presses with no output (bottle empty)"), flowing=Obs("bool", "", "dispensing now"),
                       log=Obs("list", "", "each press: [release time s, amount L, container, full press]"))

    def setup(self, info):
        p = self.p
        self.rest, self.end = travel(info["pump"], "auto", self.name)
        self.tw = travel(info["twist"], "auto", self.name) if "twist" in info else None
        self.step_r = math.radians(p["step_deg"])
        self.has_wheel = "wheel" in info
        if self.has_wheel != ("wheel_spring" in self._bind):
            raise BindingError(f"behaviour {self.name} (DosePump): bind both wheel and wheel_spring (the same joint) or neither")
        n0 = 0
        if self.has_wheel:
            need_stable(f"behaviour {self.name} (DosePump)", info["wheel"], p["wheel_k"], info["dt"])
            n0 = int(round(info["wheel"]["pos"] / self.step_r))
        self.s.update(stroke_frac=0.0, press_count=0, counter=n0 % p["digits"], locked=self.tw is not None, remaining_l=float(p["volume_l"]), dispensed_l=0.0,
                      last_dose_l=0.0, last_target="", doses={}, received_l={}, missed_l=0.0, dry_count=0, flowing=False, log=[],
                      _peak=0.0, _stroke=0.0, _full=False, _busy=False, _into="", _n=n0)
        out = dict(stream=False)
        if self.has_wheel:
            out["wheel_spring"] = (p["wheel_k"], n0 * self.step_r)
        return out

    def step(self, inp, dt):
        s, p, lq = self.s, self.p, self.f["liquid"]
        f = _frac(inp["pump"], self.rest, self.end)
        s["stroke_frac"] = f
        if self.tw:
            s["locked"] = _frac(inp["twist"], self.tw[0], self.tw[1]) < p["open_frac"]
        out = {}
        lit = 0.0
        if f > s["_peak"]:
            a, b = max(s["_peak"], p["dead_frac"]), max(f, p["dead_frac"])
            s["_peak"] = f
            if f > p["release_frac"]:
                s["_busy"] = True
            want = p["dose_l"] * (b - a) / (1.0 - p["dead_frac"])
            lit = min(want, max(s["remaining_l"] - p["min_l"], 0.0)) if want > 0 else 0.0
        elif not s["_busy"]:
            s["_peak"] = f                             # after release follow the head down: nothing on the return; the next press counts from where the head stopped
        if lit > 0:
            s["remaining_l"] -= lit
            got = lq.stream(inp["outlet"][0], lit, p["temp_c"], kind=p["kind"]) or ""
            s["dispensed_l"] += lit
            s["_stroke"] += lit
            s["last_target"] = s["_into"] = got
            if got:
                s["received_l"][got] = s["received_l"].get(got, 0.0) + lit
                s["doses"][got] = round(s["received_l"][got] / p["dose_l"], 3)
            else:
                s["missed_l"] += lit
        if f > p["press_frac"] and not s["_full"]:
            s["_full"] = True
            s["press_count"] += 1
            s["_n"] += 1
            if self.has_wheel:
                out["wheel_spring"] = (p["wheel_k"], s["_n"] * self.step_r)
        if self.has_wheel:
            s["counter"] = int(round(inp["wheel"] / self.step_r)) % p["digits"]
        else:
            s["counter"] = s["_n"] % p["digits"]
        if f < p["release_frac"] and s["_busy"]:
            if s["_full"] and s["_stroke"] < 1e-9:
                s["dry_count"] += 1
            if s["_full"] or s["_stroke"] > 0:
                s["last_dose_l"] = s["_stroke"]
                s["log"].append([round(inp["t"], 3), round(s["_stroke"], 6), s["_into"], bool(s["_full"])])
                del s["log"][:-80]
            s.update(_peak=f, _stroke=0.0, _full=False, _busy=False, _into="")
        if (lit > 0) != s["flowing"]:
            s["flowing"] = lit > 0
            out["stream"] = lit > 0
        return out or None

    def command(self, verb, inp, liters=None, **kw):
        if verb == "refill":                           # a new bottle / refilled
            self.s["remaining_l"] = float(self.p["volume_l"] if liters is None else liters)
            return dict(ok=True, remaining_l=self.s["remaining_l"])
        return super().command(verb, inp)


# ====================================================================== snap lid
@register
class SnapLid(Behavior):
    """Flip lid with a catch: within snap_deg of closed a spring pulls the lid shut (torque rising linearly to `torque` at snap_deg);
    lifted further it lets go and the spring is gone. A lid lowered into snap_deg is pulled shut. Publishes state and counts."""
    every = 1
    contract = "One limited lid hinge; closed is the limit nearest qpos0; the hinge's own dry friction must hold the lid up."
    inputs = dict(lid=In("joint_pos", "lid hinge"), t=In("time"))
    outputs = dict(spring=Out("joint_spring", "catch spring (bind the same joint)"))
    params = dict(snap_deg=(4.0, "deg", "range of the catch"), torque=(0.04, "N m", "torque to release the catch"), closed_deg=(1.5, "deg", "below this is closed"))
    observables = dict(closed=Obs("bool", "", "closed (caught)"), open_deg=Obs("float", "deg", "lid opening"), open_count=Obs("int", "", "catch releases so far"),
                       close_count=Obs("int", "", "closings so far"), last_change_time=Obs("float", "s", "time of the last opening or closing, -1 when none"))

    def setup(self, info):
        j, p = info["lid"], self.p
        self.rest, self.end = travel(j, "auto", self.name)
        self.sgn = 1.0 if self.end > self.rest else -1.0
        self.zone = math.radians(p["snap_deg"])
        self.k = p["torque"] / self.zone
        need_stable(f"behaviour {self.name} (SnapLid)", j, self.k, info["dt"])
        a = (j["pos"] - self.rest) * self.sgn
        self.s.update(closed=a < math.radians(p["closed_deg"]), open_deg=math.degrees(a), open_count=0, close_count=0, last_change_time=-1.0, _in=a < self.zone)
        return dict(spring=(self.k if self.s["_in"] else 0.0, self.rest))

    def step(self, inp, dt):
        s, p = self.s, self.p
        a = (inp["lid"] - self.rest) * self.sgn
        s["open_deg"] = math.degrees(a)
        closed = a < math.radians(p["closed_deg"])
        if closed != s["closed"]:
            s["closed"] = closed
            if closed:
                s["close_count"] += 1
                s["last_change_time"] = inp["t"]
        inz = a < self.zone
        if inz != s["_in"]:
            s["_in"] = inz
            if not inz:
                s["open_count"] += 1
                s["last_change_time"] = inp["t"]
            return dict(spring=(self.k if inz else 0.0, self.rest))


# ====================================================================== soak timer
@register
class SoakTimer(Behavior):
    """The process in a denture soak box:
      - a cleaning tablet (free bodies) inside the box and under the water surface dissolves: its collision and look are turned off
        and it is parked where it is; the water becomes cleaner (blue) and fizzes for fizz_s.
      - soak time: while the box holds cleaner, the basket sits on the box floor, there is at least min_water_l and (with dentures
        bound) at least one denture is in the basket, the time adds to soak_seconds; each denture's own time is in denture_soak_s.
        After soak_target_s `done` is true and the solution turns clear again (the indicator: cleaned).
      - water poured out (below empty_l) resets the solution; new water and a tablet start a new round from 0.
      - drained: the basket lifted off the floor for drain_s or more, or the water poured out for drain_s or more.
    The amount of water comes from the box's own LiquidContainer (bind water to its volume_l); this does not change it."""
    every = 25
    contract = ("Box frames `inside` (centre of the box cavity, z up; half lengths in param half) and `basket_seat`; basket frames `seat` "
                "(coincides with basket_seat when seated) and `inside` (centre of the basket cavity, half lengths basket_half). Tablets are "
                "free bodies: tablets binds body names, tablet_collide the same bodies, tablet_park their free joints ('<body>_free'); the "
                "three dicts have the same keys.")
    inputs = dict(water=In("observable", "water in the box (volume_l of the box's LiquidContainer)"), region=In("frame_pose", "box frame `inside`"),
                  tablets=In("body_pose", "{name: tablet body}", many=True, required=False), basket=In("frame_pose", "basket frame `seat`", required=False),
                  seat=In("frame_pose", "box frame `basket_seat`", required=False), basket_inside=In("frame_pose", "basket frame `inside`", required=False),
                  dentures=In("frame_pose", "{name: denture `center` frame}", many=True, required=False), lid=In("joint_pos", "lid hinge", required=False), t=In("time"))
    outputs = dict(tablet_collide=Out("body_collide", "{name: tablet body}, turned off once dissolved", many=True, required=False),
                   tablet_park=Out("joint_qpos", "{name: tablet free joint}, parked where it is once dissolved", many=True, required=False),
                   water_clear=Out("visible", "clear water surface"), water_blue=Out("visible", "blue cleaner surface"), fizz=Out("visible", "bubbles"))
    params = dict(half=([0.0635, 0.0355, 0.027], "m", "half lengths of the box cavity"), basket_half=([0.058, 0.030, 0.020], "m", "half lengths of the basket cavity"),
                  area_m2=(0.0083, "m2", "box floor area (depth = volume / area)"), floor_m=(0.025, "m", "height of the `inside` origin above the box floor (a tablet is in the water when its bottom is below the surface)"),
                  min_water_l=(0.20, "L", "water needed to cover the dentures"), empty_l=(0.02, "L", "below this is poured out"),
                  fizz_s=(120.0, "s", "how long a tablet fizzes"), soak_target_s=(900.0, "s", "soak time for clean (instructions: 15 minutes)"), seat_tol=(0.006, "m", "basket this close to the floor is seated"),
                  drain_s=(5.0, "s", "lifted this long is drained"), lid_tol=(0.05, "rad", "lid this close to closed is closed"))
    observables = dict(water_ml=Obs("float", "mL", "water in the box"), water_ok=Obs("bool", "", "enough water to cover the dentures"), tablet_added=Obs("bool", "", "a tablet was added this round"),
                       tablets_used=Obs("int", "", "tablets dissolved so far"), solution=Obs("str", "", "what is in the box: none (no water) / water / cleaner / spent (soaked long enough, turned clear)"),
                       fizzing=Obs("bool", "", "fizzing"), soaking=Obs("bool", "", "soaking effectively now"), soak_seconds=Obs("float", "s", "soak time this round"),
                       soak_minutes=Obs("float", "min", "the same in minutes"), done=Obs("bool", "", "soaked for soak_target_s"), started_at=Obs("float", "s", "time this round's tablet dissolved, -1 when none"),
                       basket_in=Obs("bool", "", "basket seated on the box floor (always true without a basket)"), basket_up=Obs("bool", "", "basket lifted"),
                       dentures_in=Obs("int", "", "dentures in the basket (0 when none bound)"), denture_soak_s=Obs("dict", "s", "{denture: soak time}"),
                       drained=Obs("bool", "", "drained (basket lifted or water poured out for drain_s)"), lid_closed=Obs("bool", "", "lid closed (always false without a lid)"),
                       log=Obs("list", "", "events: [time s, event, note] (tablet / done / emptied / basket_up / basket_in)"))

    def setup(self, info):
        tabs = info.get("tablets", {})
        if tabs and not isinstance(tabs, dict):
            raise BindingError(f"behaviour {self.name} (SoakTimer): tablets must be a dict {{name: body}}")
        for r in ("tablet_collide", "tablet_park"):
            if tabs and set(self._bind.get(r, {})) != set(tabs):
                raise BindingError(f"behaviour {self.name} (SoakTimer): the keys of {r} must be those of tablets ({sorted(tabs)})")
        if ("basket" in info) != ("seat" in info):
            raise BindingError(f"behaviour {self.name} (SoakTimer): bind both basket and seat or neither")
        if "dentures" in info and "basket_inside" not in info:
            raise BindingError(f"behaviour {self.name} (SoakTimer): dentures need basket_inside")
        self.lid0 = travel(info["lid"], "auto", self.name)[0] if "lid" in info else None
        self.s.update(water_ml=0.0, water_ok=False, tablet_added=False, tablets_used=0, solution="none", fizzing=False, soaking=False, soak_seconds=0.0, soak_minutes=0.0,
                      done=False, started_at=-1.0, basket_in="basket" not in info, basket_up=False, dentures_in=0,
                      denture_soak_s={k: 0.0 for k in info.get("dentures", {})}, drained=False, lid_closed=False, log=[],
                      _gone={}, _fizz=-1.0, _up_since=-1.0, _empty_since=-1.0, _vis=None)

    @staticmethod
    def _inside(frame, p, half):
        o, R = frame
        l = R.T @ (np.asarray(p) - o)
        return bool(abs(l[0]) < half[0] and abs(l[1]) < half[1] and abs(l[2]) < half[2]), l

    def _log(self, t, what, note=""):
        self.s["log"].append([round(t, 2), what, note])
        del self.s["log"][:-60]

    def step(self, inp, dt):
        s, p, t = self.s, self.p, inp["t"]
        V = float(inp["water"])
        out = {}
        s["water_ml"] = round(V * 1000, 1)
        s["water_ok"] = V >= p["min_water_l"]
        depth = V * 1e-3 / p["area_m2"]
        if self.lid0 is not None:
            s["lid_closed"] = abs(inp["lid"] - self.lid0) < p["lid_tol"]
        # ---- tablets
        hide, park = {}, {}
        for name, (pos, R) in inp.get("tablets", {}).items():
            if name in s["_gone"]:
                park[name] = s["_gone"][name]
                continue
            ins, l = self._inside(inp["region"], pos, p["half"])
            if ins and V > p["empty_l"] and (l[2] + p["floor_m"]) < depth and inp["region"][1][2, 2] > 0.7:
                q = np.zeros(4)
                mujoco.mju_mat2Quat(q, np.asarray(R, float).flatten())
                s["_gone"][name] = [float(x) for x in pos] + [float(x) for x in q]
                hide[name] = False
                park[name] = s["_gone"][name]
                if s["solution"] in ("none", "water", "spent") or not s["tablet_added"]:      # a new round
                    s.update(soak_seconds=0.0, soak_minutes=0.0, done=False, started_at=t, denture_soak_s={k: 0.0 for k in s["denture_soak_s"]})
                s.update(tablet_added=True, tablets_used=s["tablets_used"] + 1, solution="cleaner", _fizz=t + p["fizz_s"])
                self._log(t, "tablet", name)
        if hide:
            out["tablet_collide"] = hide
        if park:
            out["tablet_park"] = park
        # ---- poured out
        if V <= p["empty_l"]:
            if s["solution"] != "none":
                self._log(t, "emptied", s["solution"])
                s.update(solution="none", tablet_added=False, _fizz=-1.0)
            if s["_empty_since"] < 0:
                s["_empty_since"] = t
        else:
            s["_empty_since"] = -1.0
            if s["solution"] == "none":
                s["solution"] = "water"
        s["fizzing"] = s["solution"] == "cleaner" and t < s["_fizz"]
        # ---- basket, dentures
        if "basket" in inp:
            (a, _Ra), (b, _) = inp["basket"], inp["seat"]
            seated = bool(np.linalg.norm(a - b) < p["seat_tol"])
            if seated != s["basket_in"]:
                self._log(t, "basket_in" if seated else "basket_up")
                s["_up_since"] = -1.0 if seated else t
            s["basket_in"], s["basket_up"] = seated, not seated
        inside = {}
        for name, (pos, _) in inp.get("dentures", {}).items():
            inside[name] = self._inside(inp["basket_inside"], pos, p["basket_half"])[0]
        s["dentures_in"] = sum(inside.values())
        # ---- timing
        soaking = s["solution"] in ("cleaner", "spent") and s["tablet_added"] and s["basket_in"] and s["water_ok"] and (not inside or s["dentures_in"] > 0)
        s["soaking"] = soaking
        if soaking:
            s["soak_seconds"] = round(s["soak_seconds"] + dt, 4)
            s["soak_minutes"] = round(s["soak_seconds"] / 60.0, 3)
            for name, ok in inside.items():
                if ok:
                    s["denture_soak_s"][name] = round(s["denture_soak_s"][name] + dt, 4)
            if not s["done"] and s["soak_seconds"] >= p["soak_target_s"]:
                s.update(done=True, solution="spent")
                self._log(t, "done", f"{s['soak_seconds']:.0f} s")
        # ---- drained
        up = s["basket_up"] and s["_up_since"] >= 0 and t - s["_up_since"] >= p["drain_s"]
        dry = s["_empty_since"] >= 0 and t - s["_empty_since"] >= p["drain_s"]
        s["drained"] = bool(up or dry)
        vis = (V > p["empty_l"] and s["solution"] != "cleaner", s["solution"] == "cleaner", s["fizzing"])
        if vis != s["_vis"]:
            s["_vis"] = vis
            out.update(water_clear=vis[0], water_blue=vis[1], fizz=vis[2])
        return out or None


# ---------------------------------------------------------------- binding helpers (prefixes default to the published names)
def bindings_pump_bottle(P="pump_bottle_counter", name="pump", volume_l=0.30, start_open=False):
    """Pump bottle (frame '<P>_outlet' from the object's frames). start_open: the head starts unlocked (the scene puts the twist
    joint at 90 deg first)."""
    return [dict(name=f"{name}_lock", type="BistableRocker", bind=dict(joint=f"{P}_twist", spring=f"{P}_twist", damping=f"{P}_twist"),
                 params=dict(torque=0.08, over=0.3, on_side="hi", initial="on" if start_open else "auto", snap_s=0.06)),   # 0.035 twisted at <0.05 N m
            dict(name=name, type="DosePump", bind=dict(pump=f"{P}_pump", outlet=f"{P}_outlet", twist=f"{P}_twist", wheel=f"{P}_counter", wheel_spring=f"{P}_counter", stream=f"{P}_stream"),
                 params=dict(dose_l=0.005, volume_l=volume_l))]



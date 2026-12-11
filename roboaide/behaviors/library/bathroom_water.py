"""Bathroom water: thermostatic shower with hand shower and linear floor drain, basin with long-lever mixer, toilet with
dual flush and soft-close seat, pedal sorting bin. (The group's crank clothes airer, CrankLift, is in clothes_airer.py.)

What is real physics and what is computed:
    ShowerMixer  real: the two knobs' angles and friction, the safety button's travel and spring, the slide holder and its lock, the
                 hand shower resting in its cup (contact), the hose (12 ball-jointed links), where the hand shower points.
                 Computed: the thermostatic outlet temperature (set point, the delay while the cold water in the hot line runs off, shut-off
                 when the cold supply fails), the flow, where the water goes (a ray along the spray face normal), the temperature of the
                 water on a person and scalds; the 38 C safety stop changes the temperature knob's upper limit (no stop contact).
    BasinMixer   real: lever lift and swing, pop-up rod and stopper (joint equality), angle valves, the drain is a real hole (with the
                 stopper open thin small things fall under it into the waste). Computed: mixed temperature and flow, the basin draining
                 through the waste and the overflow, a dripping valve joint (opening state), which things fell into the drain.
    ToiletFlush  real: both buttons' travel and springs, the cistern lid seated or not (SeatedLid), the angle valve. Computed: the flush
                 (cistern -> bowl -> sewer), the trap seal, the refill, how dirty the bowl water is, overflow when blocked.
    FloorDrain   computed: wet patches in the shower area run to the drain (falls), leaving a film; a blocked drain (command block, or a
                 hair clump lying on the grate: the clump is a real body) drains at most clog_lps and the water spills out of the area.
    SoftClose    computed: a rotary damper that damps only the closing direction (soft-close seat, cover, bin lids). The damping is the
                 joint's own MuJoCo damping (real); the behaviour switches its value.
    SortJudge    read only: how many items are right or wrong in the sorting bin's two compartments (counting by RegionCount).
    (The sorting bin's pedal -> lever -> push rod -> lid is real bodies and contact; there is no push-rod behaviour.)

Rays: ShowerMixer and BasinMixer need to know what a water jet hits first (a person, a wall, a bucket). The fields offer only
World.raycast_down; here the World comes from the liquid field and mujoco.mj_ray shoots in any direction (read only; see _ray).

Ported from an earlier implementation (not in this repository), logic unchanged; text in English. The binding helpers carry the
spec numbers of the original object builder (P_SPEC).
"""
import math

import mujoco
import numpy as np

from roboaide.behaviors import devices as types  # noqa: F401  RegionCount; FollowValue; TwistLock; SeatedLid
from roboaide.behaviors.core import Behavior, BindingError, In, Obs, Out, _frac, register, travel

# spec numbers the binding helpers need (tools/builders/fxp_spec.py at 4b4459d)
P_SPEC = dict(
    drain=dict(ZX=0.7, ZY=-1.4, GX=0.35, GY0=-0.115, GY1=-0.045),
    basin=dict(Z0=0.672, Z1=0.788, A0=0.105, B0=0.075, A1=0.205, B1=0.145, R_EQ=0.16, Z_OVF=0.758, rim_l=6.4260007230808736, overflow_l=3.9613897854187536,
               levels=(0.01, 0.025, 0.045, 0.065, 0.086, 0.116)),
    toilet=dict(T_AREA=0.048416, TZ1=0.78, T_FLOOR=0.45, SEAL_L=1.6, TANK_L=6.0, RESID_L=0.8),
    sortbin=dict(BX=0.096, BY=0.112, BH=0.36),
)


def _ray(world, p, d, skip=(), max_d=3.0):
    """A ray from p along d, skipping bodies whose names start with any prefix in skip (the spraying thing itself). Returns
    (distance, body name) or (None, '')."""
    m, dt = world.model, world.data
    p = np.asarray(p, float).copy()
    d = np.asarray(d, float) / np.linalg.norm(d)
    gid = np.zeros(1, np.int32)
    went = 0.0
    for _ in range(8):
        dist = mujoco.mj_ray(m, dt, p, d, None, 1, -1, gid)
        if dist < 0 or went + dist > max_d:
            return None, ""
        name = m.body(m.geom_bodyid[gid[0]]).name
        if not any(name.startswith(s) for s in skip):
            return went + dist, name
        p = p + d * (dist + 1e-4)
        went += dist + 1e-4
    return None, ""


class _HotLine:
    """The hot line: water temperature in the pipe from the heater to the tap. Running hot water moves it towards the heater temperature
    by how much of the standing water has run off; idle, it cools to room temperature with time constant cool_s. State in the
    behaviour's self.s['hot_line_c'] (saved)."""

    @staticmethod
    def step(s, p, q_hot, dt):
        if q_hot > 0:
            k = 1.0 - math.exp(-q_hot * dt / max(p["dead_l"], 1e-6))
            s["hot_line_c"] += (p["hot_c"] - s["hot_line_c"]) * k
        else:
            s["hot_line_c"] += (p["room_c"] - s["hot_line_c"]) * (1.0 - math.exp(-dt / p["cool_s"]))


SUPPLY = dict(hot_c=(60.0, "C", "heater outlet temperature"), cold_c=(15.0, "C", "cold water temperature"), room_c=(22.0, "C", "temperature of a pipe gone cold"),
              dead_l=(1.2, "L", "water standing in the pipe between heater and tap (runs off before hot water arrives)"), cool_s=(1200.0, "s", "time constant of the pipe cooling when no hot water runs"),
              hot_on=(True, "", "hot water available (heater on, main valve open)"), cold_on=(True, "", "cold water available"),
              scald_c=(45.0, "C", "water on a person hotter than this scalds"), person_prefix=("p_", "", "prefix of the person's body names"))


# ====================================================================== thermostatic shower
@register
class ShowerMixer(Behavior):
    """Thermostatic shower mixer: the temperature knob's angle sets the temperature; the thermostatic cartridge holds the outlet there
    (at most the hot water's temperature when that is not hot enough; shuts off when the cold water fails); the diverter's angle sets
    the flow and the outlet (hand shower / rain head). A safety stop at 38 C: without the safety button held the temperature knob does
    not turn past it (the joint's upper limit changes).
    The hand shower's water leaves along the spray face normal; if what it hits first is a person, the temperature on the person is
    recorded and above scald_c a scald counted; the water then falls from where it hit, into a container below or onto the floor."""
    every = 5
    fields = ("liquid",)
    contract = ("Temperature knob: limited hinge (its two ends are t_min, t_max); safety button: limited slide joint; diverter: limited hinge, "
                "0 = off; frames spray (hand shower face, z the spray direction), rain (rain head, z down); optional dock / cup frames to "
                "tell whether the hand shower is docked.")
    inputs = dict(temp=In("joint_pos", "temperature knob"), safety=In("joint_pos", "safety button"), flow=In("joint_pos", "diverter"),
                  spray=In("frame_pose", "hand shower face"), rain=In("frame_pose", "rain head face"),
                  dock=In("frame_pose", "hand shower dock frame", required=False), cup=In("frame_pose", "holder cup frame", required=False), t=In("time"))
    outputs = dict(temp_limit=Out("joint_range", "temperature knob limits (bind the same joint)"), hand_spray=Out("visible", "hand shower water"), rain_spray=Out("visible", "rain head water"))
    params = dict(t_min=(20.0, "C", "set temperature at the knob's cold end"), t_max=(50.0, "C", "set temperature at the hot end"), safe_c=(38.0, "C", "safety stop"),
                  press_frac=(0.6, "", "safety button past this fraction of its travel is held"), open_deg=(12.0, "deg", "diverter angle where water starts"), full_deg=(60.0, "deg", "fully open here"),
                  hand_lps=(0.15, "L/s", "hand shower full flow (9 L/min)"), rain_lps=(0.20, "L/s", "rain head full flow (12 L/min)"), tau_s=(0.8, "s", "response time constant of the cartridge"),
                  v0=(2.5, "m/s", "speed of the water leaving the hand shower at full flow (the jet follows a parabola; a real jet breaks up soon, so lower than at the nozzles)"), dock_tol=(0.012, "m", "dock this close to cup is docked"), hand_prefix=("", "", "prefix of the hand shower and hose body names (rays skip them)"),
                  **SUPPLY)
    observables = dict(set_temp_c=Obs("float", "C", "set temperature at the knob"), outlet_temp_c=Obs("float", "C", "outlet temperature now"),
                       flow_lps=Obs("float", "L/s", "flow now"), outlet=Obs("str", "", "off / hand / rain"), flowing=Obs("bool", "", "water running"),
                       safety_pressed=Obs("bool", "", "safety button held"), safety_override=Obs("bool", "", "knob above 38 C (past the safety stop)"),
                       hot_line_c=Obs("float", "C", "water temperature in the hot line at the tap"), stable=Obs("bool", "", "outlet within 1 C of the set point and running"),
                       hand_docked=Obs("bool", "", "hand shower in its holder"), spray_hit=Obs("str", "", "body the hand shower's jet hits first, '' when none"),
                       on_person=Obs("bool", "", "water on a person now"), person_temp_c=Obs("float", "C", "last temperature of water on a person, 0 when never"),
                       person_max_c=Obs("float", "C", "highest temperature of water on a person"), person_l=Obs("float", "L", "water on a person so far"),
                       scald_count=Obs("int", "", "times water above scald_c hit a person (each change from not scalding to scalding)"), scalded=Obs("bool", "", "scalding now"),
                       into=Obs("str", "", "container the water ends in (the drain counts), '' when none"), dispensed_l=Obs("float", "L", "water run so far"),
                       log=Obs("list", "", "[time s, event, value]: on, off, safety override, scald"))

    def setup(self, info):
        j = info["temp"]
        if not j["limited"]:
            raise BindingError(f"behaviour {self.name} (ShowerMixer): the temperature knob needs limits")
        self.t0, self.t1 = j["range"]
        self.q_safe = self.t0 + (self.p["safe_c"] - self.p["t_min"]) / (self.p["t_max"] - self.p["t_min"]) * (self.t1 - self.t0)
        self.sf = travel(info["safety"], "auto", self.name)
        fl = info["flow"]
        self.f0 = float(fl["qpos0"])
        self.skip = tuple(x for x in (self.p["hand_prefix"],) if x)
        self.s.update(set_temp_c=self._set(j["pos"]), outlet_temp_c=self.p["room_c"], flow_lps=0.0, outlet="off", flowing=False, safety_pressed=False,
                      safety_override=False, hot_line_c=self.p["room_c"], stable=False, hand_docked=False, spray_hit="", on_person=False, person_temp_c=0.0,
                      person_max_c=0.0, person_l=0.0, scald_count=0, scalded=False, into="", dispensed_l=0.0, log=[], _lim=1, _free=False, _mix_c=self.p["room_c"])
        return dict(temp_limit=(self.t0, self.q_safe), hand_spray=False, rain_spray=False)

    def _set(self, q):
        p = self.p
        return p["t_min"] + (p["t_max"] - p["t_min"]) * _frac(q, self.t0, self.t1)

    def _jet(self, world, p0, d, q_l):
        """The hand shower's jet: leaves at v0 (slower at low flow), rays along the parabola segment by segment until something is hit.
        Returns (body name, the point the water falls from)."""
        p = self.p
        v = d * p["v0"] * max(0.5, min(1.0, q_l / p["hand_lps"]))
        g = np.array([0.0, 0.0, -9.81])
        prev = p0
        for k in range(1, 61):
            t = k * 0.02
            cur = p0 + v * t + 0.5 * g * t * t
            seg = cur - prev
            L = float(np.linalg.norm(seg))
            dist, hit = _ray(world, prev, seg, self.skip, L)
            if hit:
                q = prev + seg / L * max(dist - 0.01, 0.0)
                return hit, np.array([q[0], q[1], min(float(p0[2]), float(q[2]) + 0.4)])      # falls from 40 cm above the hit: into a bucket below, or down a wall to the floor
            if cur[2] < -0.05:
                break
            prev = cur
        return "", prev

    def _person(self, s, p, liters, temp, hit, t):
        on = hit.startswith(p["person_prefix"]) if hit else False
        burn = on and temp > p["scald_c"]
        if on:
            s["person_temp_c"] = round(temp, 2)
            s["person_max_c"] = max(s["person_max_c"], round(temp, 2))
            s["person_l"] += liters
        if burn and not s["scalded"]:
            s["scald_count"] += 1
            s["log"].append([round(t, 3), "scald", round(temp, 1)])
        s["on_person"], s["scalded"] = on, burn

    def step(self, inp, dt):
        s, p = self.s, self.p
        t = inp["t"]
        q = inp["temp"]
        pressed = _frac(inp["safety"], *self.sf) > p["press_frac"]
        s["safety_pressed"] = pressed
        s["set_temp_c"] = self._set(q)
        over = q > self.q_safe + math.radians(1.0)
        if over and not s["safety_override"]:
            s["log"].append([round(t, 3), "override", round(s["set_temp_c"], 1)])
        s["safety_override"] = over
        out = {}
        if pressed:
            s["_free"] = True                        # safety button held: the stop gives way
        elif s["_free"] and q < self.q_safe - math.radians(1.0):
            s["_free"] = False                       # button released and the knob turned back below 38 C: the stop returns
        want = 0 if s["_free"] else 1
        if want != s["_lim"]:
            s["_lim"] = want
            out["temp_limit"] = (self.t0, self.q_safe) if want else (self.t0, self.t1)
        # ---- flow and outlet
        a = math.degrees(inp["flow"] - self.f0)
        fr = _frac(abs(a), p["open_deg"], p["full_deg"])
        outlet = "off" if fr <= 0 else ("hand" if a > 0 else "rain")
        q_l = fr * (p["hand_lps"] if outlet == "hand" else p["rain_lps"])
        if not p["cold_on"]:
            q_l = 0.0                                   # cold supply failed: the cartridge shuts (scald protection)
        if q_l <= 0:
            outlet = "off"
        if (outlet != "off") != s["flowing"]:
            s["log"].append([round(t, 3), "on" if outlet != "off" else "off", outlet])
        # ---- temperature: the cartridge holds the set point; not reachable when the hot water is not hot enough
        tc, th = p["cold_c"], (s["hot_line_c"] if p["hot_on"] else p["cold_c"])
        target = min(max(s["set_temp_c"], min(tc, th)), max(tc, th))
        if q_l > 0:
            s["_mix_c"] += (target - s["_mix_c"]) * (1.0 - math.exp(-dt / p["tau_s"]))
            h = _frac(s["_mix_c"], tc, th) if th > tc + 0.1 else 0.0
            _HotLine.step(s, p, q_l * h if p["hot_on"] else 0.0, dt)
        else:
            _HotLine.step(s, p, 0.0, dt)
            s["_mix_c"] += (p["room_c"] - s["_mix_c"]) * (1.0 - math.exp(-dt / 60.0))
        temp = s["_mix_c"]
        s["outlet_temp_c"], s["flow_lps"], s["outlet"], s["flowing"] = temp, q_l, outlet, q_l > 0
        s["stable"] = q_l > 0 and abs(temp - s["set_temp_c"]) < 1.0
        if "dock" in inp and "cup" in inp:
            s["hand_docked"] = float(np.linalg.norm(np.asarray(inp["dock"][0]) - np.asarray(inp["cup"][0]))) < p["dock_tol"]
        # ---- where the water goes
        lq = self.f["liquid"]
        liters = q_l * dt
        s["spray_hit"] = ""
        if liters > 0:
            s["dispensed_l"] += liters
            if outlet == "hand":
                pos, R = inp["spray"]
                hit, drop = self._jet(lq.world, np.asarray(pos, float), R[:, 2], q_l)
                s["spray_hit"] = hit
            else:
                pos, R = inp["rain"]
                dist, hit = _ray(lq.world, pos, np.array([0, 0, -1.0]), (), 3.0)
                drop = np.asarray(pos, float)
            self._person(s, p, liters, temp, hit, t)
            s["into"] = lq.stream(drop, liters, temp) or ""
        else:
            s["on_person"] = s["scalded"] = False
        out["hand_spray"] = outlet == "hand"
        out["rain_spray"] = outlet == "rain"
        return out


# ====================================================================== single-lever basin mixer and basin
@register
class BasinMixer(Behavior):
    """Single-lever mixer over a basin: lifting the lever sets the flow, swinging it the hot / cold share (not thermostatic: cold water
    in the hot line comes out cold; with the cold angle valve shut it is all hot). Water falls straight down from the outlet (into the
    basin, a cup held under it, or onto a hand). The basin water drains through the waste with the stopper open, collects with it
    closed, drains through the overflow above that level (faster than the tap runs), and runs over the rim if the overflow is blocked."""
    every = 5
    fields = ("liquid",)
    contract = ("Lift (hinge, 0 = off) and swing (hinge, negative = hot) joints; frame outlet; the stopper is a limited slide joint (qpos0 = open); "
                "optional hot and cold angle valves (hinges, 0 = open). The basin is the LiquidContainer named in param basin (listed before this behaviour).")
    inputs = dict(lift=In("joint_pos", "lever lift"), swing=In("joint_pos", "lever swing"), outlet=In("frame_pose", "outlet"),
                  stopper=In("joint_pos", "stopper", required=False), valve_hot=In("joint_pos", "hot angle valve", required=False),
                  valve_cold=In("joint_pos", "cold angle valve", required=False), front=In("frame_pose", "basin front edge (overflowing water falls from here)", required=False),
                  leak_at=In("frame_pose", "the dripping valve joint (water drips from here to the floor)", required=False), drain=In("frame_pose", "centre of the waste (basin floor)", required=False),
                  items=In("body_pose", "{name: body}: small things that might fall into the waste", required=False, many=True), t=In("time"))
    outputs = dict(stream=Out("visible", "water stream"), **{f"bw{k}": Out("visible", f"basin water surface look, level {k}") for k in range(6)})
    params = dict(max_lps=(0.09, "L/s", "full flow (5.4 L/min)"), open_frac=(0.09, "", "no water below this fraction of the lift"), swing_deg=(45.0, "deg", "swing to either end"),
                  basin=(None, "", "the basin's LiquidContainer name"), drain_lps=(0.25, "L/s", "waste capacity with the stopper fully open"), overflow_l=(3.9, "L", "water below the overflow"),
                  overflow_lps=(0.15, "L/s", "overflow capacity"), overflow_blocked=(False, "", "overflow blocked"), rim_l=(6.2, "L", "water up to the rim (more spills over)"), level_fn=(None, "", "(internal)"),
                  basin_body=("", "", "basin body name (rays skip it)"), levels=((0.010, 0.025, 0.045, 0.065, 0.086, 0.116), "m", "depths of the six water surface looks"),
                  leak_lps=(0.0, "L/s", "opening state: flow dripping from an angle valve joint (0 = none; a drip about 0.0005, a bad seep 0.005)"), leak_side=("cold", "", "which valve joint leaks: cold / hot"),
                  lost_depth=(0.015, "m", "a thing whose centre is this far below the waste is gone down it"), lost_r=(0.03, "m", "and this close to the waste axis"), **SUPPLY)
    observables = dict(flowing=Obs("bool", "", "water running"), flow_lps=Obs("float", "L/s", "flow now"), hot_frac=Obs("float", "", "hot share set by the lever 0-1"),
                       outlet_temp_c=Obs("float", "C", "outlet temperature"), hot_line_c=Obs("float", "C", "water temperature in the hot line at the tap"), too_hot=Obs("bool", "", "running and above scald_c"),
                       lift_deg=Obs("float", "deg", "lever lift"), swing_deg=Obs("float", "deg", "lever swing (negative = hot)"),
                       plugged=Obs("bool", "", "stopper closed"), basin_l=Obs("float", "L", "water in the basin"), level_mm=Obs("float", "mm", "water depth in the basin"),
                       drained_l=Obs("float", "L", "drained through waste and overflow so far"), over_rim_l=Obs("float", "L", "spilt over the rim so far"),
                       on_person=Obs("bool", "", "water on a hand now"), person_temp_c=Obs("float", "C", "last temperature of water on a hand"), person_max_c=Obs("float", "C", "highest so far"),
                       person_l=Obs("float", "L", "water on a hand so far"), scald_count=Obs("int", "", "scalds"), scalded=Obs("bool", "", "scalding now"),
                       into=Obs("str", "", "container the water goes into"), dispensed_l=Obs("float", "L", "water run so far"),
                       leaking=Obs("bool", "", "the angle valve joint is dripping onto the floor now"), leak_l=Obs("float", "L", "dripped onto the floor so far"),
                       drain_lost=Obs("list", "", "things gone down the waste (names from items, in order)"), lost_count=Obs("int", "", "things gone down the waste"),
                       log=Obs("list", "", "[time, event, value]"))

    def setup(self, info):
        p = self.p
        if not p["basin"]:
            raise BindingError(f"behaviour {self.name} (BasinMixer): param basin (the basin's LiquidContainer name) is required")
        self.lt = travel(info["lift"], "auto", self.name)
        self.sw = float(info["swing"]["qpos0"])
        self.st = travel(info["stopper"], "auto", self.name) if "stopper" in info else None
        self.vh = travel(info["valve_hot"], "auto", self.name) if "valve_hot" in info else None
        self.vc = travel(info["valve_cold"], "auto", self.name) if "valve_cold" in info else None
        self.s.update(flowing=False, flow_lps=0.0, hot_frac=0.5, outlet_temp_c=p["room_c"], hot_line_c=p["room_c"], too_hot=False, lift_deg=0.0, swing_deg=0.0,
                      plugged=False, basin_l=0.0, level_mm=0.0, drained_l=0.0, over_rim_l=0.0, on_person=False, person_temp_c=0.0, person_max_c=0.0, person_l=0.0,
                      scald_count=0, scalded=False, into="", dispensed_l=0.0, leaking=False, leak_l=0.0, drain_lost=[], lost_count=0, log=[])
        if p["leak_lps"] > 0 and p["leak_side"] not in ("cold", "hot"):
            raise BindingError(f"behaviour {self.name} (BasinMixer): leak_side must be cold / hot")

    def _leak(self, inp, lq, oh, oc, dt):
        """An angle valve's joint dripping (the joint after the valve leaks): drips while the valve is open, stops when shut; the water
        falls from the joint to the floor (or onto whatever is below)."""
        s, p = self.s, self.p
        op = oc if p["leak_side"] == "cold" else oh
        q = p["leak_lps"] * _frac(op, 0.15, 1.0) if p["leak_lps"] > 0 else 0.0
        if q > 0 and "leak_at" in inp:
            pos = np.asarray(inp["leak_at"][0], float) + np.array([0.0, 0.0, -0.025])
            lq.spill(pos, q * dt)
            s["leak_l"] += q * dt
        if (q > 0) != s["leaking"]:
            s["log"].append([round(inp["t"], 3), "leak" if q > 0 else "leak_stop", round(q, 5)])
        s["leaking"] = q > 0

    def _lost(self, inp):
        """Small things gone down the waste: centre lost_depth below the waste and within lost_r of its axis (in the waste pipe). Once gone
        it stays gone (getting it back needs the trap taken apart, not modelled)."""
        s, p = self.s, self.p
        if "drain" not in inp or not inp.get("items"):
            return
        c, R = inp["drain"]
        for name, (pos, _) in inp["items"].items():
            if name in s["drain_lost"]:
                continue
            v = np.asarray(R).T @ (np.asarray(pos, float) - np.asarray(c, float))
            if v[2] < -p["lost_depth"] and math.hypot(v[0], v[1]) < p["lost_r"]:
                s["drain_lost"].append(name)
                s["lost_count"] = len(s["drain_lost"])
                s["log"].append([round(inp["t"], 3), "drain_lost", name])

    def step(self, inp, dt):
        s, p = self.s, self.p
        lq = self.f["liquid"]
        t = inp["t"]
        f = _frac(inp["lift"], *self.lt) if self.lt[1] > self.lt[0] else _frac(inp["lift"], self.lt[1], self.lt[0])
        sw = math.degrees(inp["swing"] - self.sw)
        h = min(max((-sw / p["swing_deg"] + 1.0) / 2.0, 0.0), 1.0)
        q = p["max_lps"] * _frac(f, p["open_frac"], 1.0)
        shut = lambda q, tr: 1.0 - _frac(q, tr[0], tr[0] + (tr[1] - tr[0]) * 0.85)      # an angle (ball) valve is fully shut at 85 % of its travel
        oh = shut(inp["valve_hot"], self.vh) if self.vh else 1.0
        oc = shut(inp["valve_cold"], self.vc) if self.vc else 1.0
        qh = q * h * oh * (1.0 if p["hot_on"] else 0.0)
        qc = q * (1.0 - h) * oc * (1.0 if p["cold_on"] else 0.0)
        tot = qh + qc
        self._leak(inp, lq, oh, oc, dt)
        self._lost(inp)
        _HotLine.step(s, p, qh, dt)
        temp = (qh * s["hot_line_c"] + qc * p["cold_c"]) / tot if tot > 0 else p["room_c"]
        if (tot > 0) != s["flowing"]:
            s["log"].append([round(t, 3), "on" if tot > 0 else "off", round(tot, 4)])
        s.update(flowing=tot > 0, flow_lps=tot, hot_frac=h, outlet_temp_c=temp, too_hot=tot > 0 and temp > p["scald_c"],
                 lift_deg=math.degrees(abs(inp["lift"] - self.lt[0])), swing_deg=sw)
        liters = tot * dt
        if liters > 0:
            s["dispensed_l"] += liters
            pos = np.asarray(inp["outlet"][0], float)
            dist, hit = _ray(lq.world, pos, np.array([0, 0, -1.0]), tuple(x for x in (p["basin_body"],) if x), 1.0)
            on = bool(hit) and hit.startswith(p["person_prefix"])
            if on:
                s["person_temp_c"] = round(temp, 2)
                s["person_max_c"] = max(s["person_max_c"], round(temp, 2))
                s["person_l"] += liters
            burn = on and temp > p["scald_c"]
            if burn and not s["scalded"]:
                s["scald_count"] += 1
                s["log"].append([round(t, 3), "scald", round(temp, 1)])
            s["on_person"], s["scalded"] = on, burn
            s["into"] = lq.stream(pos, liters, temp) or ""
        else:
            s["on_person"] = s["scalded"] = False
        # ---- water in the basin
        b = p["basin"]
        V = lq.volume(b)
        plugged = self.st is not None and _frac(inp["stopper"], *self.st) > 0.85
        s["plugged"] = plugged
        gone = 0.0
        if V > 0 and self.st is not None:
            open_f = 1.0 - _frac(inp["stopper"], *self.st)
            rate = p["drain_lps"] * _frac(open_f, 0.15, 0.6)
            gone += lq.remove(b, min(V, rate * dt))
        V = lq.volume(b)
        if V > p["overflow_l"] and not p["overflow_blocked"]:
            gone += lq.remove(b, min(V - p["overflow_l"], p["overflow_lps"] * dt))
        s["drained_l"] += gone
        V = lq.volume(b)
        if V > p["rim_l"]:                              # over the rim: falls from the front edge to the floor
            over = lq.remove(b, V - p["rim_l"])
            c = lq.s["c"][b]
            fp = np.asarray(inp["front"][0], float) + np.array([0, 0, 0.0]) if "front" in inp else np.array([c["pos"][0], c["pos"][1] - 0.2, c["pos"][2]])
            fd = (np.asarray(inp["front"][1])[:, 2] if "front" in inp else np.array([0, -1.0, 0]))
            lq.spill(fp + fd * 0.03, over, source=b)
            s["over_rim_l"] += over
        s["basin_l"] = lq.volume(b)
        lvl = _level(s["basin_l"], p["level_fn"])
        s["level_mm"] = lvl * 1000
        out = dict(stream=tot > 0)
        k = -1 if lvl < 0.004 else int(np.argmin([abs(lvl - x) for x in p["levels"]]))
        if k != s.get("_lv", -2):
            s["_lv"] = k
            out.update({f"bw{i}": i == k for i in range(6)})
        return out


def _level(V, fn):
    """fn = [floor height, rim height, a0, b0, a1, b1]: water depth (m) for V (L) in an elliptic frustum, by bisection."""
    if not fn or V <= 0:
        return 0.0
    z0, z1, a0, b0, a1, b1 = fn
    H = z1 - z0

    def vol(h):
        f = h / H
        A0, A = math.pi * a0 * b0, math.pi * (a0 + (a1 - a0) * f) * (b0 + (b1 - b0) * f)
        return h / 3 * (A0 + A + math.sqrt(A0 * A)) * 1000
    lo, hi = 0.0, H
    for _ in range(30):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if vol(mid) < V else (lo, mid)
    return (lo + hi) / 2


# ====================================================================== toilet
@register
class ToiletFlush(Behavior):
    """Toilet flush: pressing a button (the cistern lid must be seated so the button reaches the flush valve) lets the cistern's water
    into the bowl by the chosen amount; during the flush the siphon draws the bowl water away; afterwards the fill valve refills the
    cistern and a share of the refill goes through the refill tube to the bowl to restore the trap seal. Bowl water above the seal
    volume overflows the trap to the sewer (that is how what was put in gets replaced), so one flush does not always clear it (the
    replaced share assumes full mixing). Blocked (command clog), the trap only seeps; a flush raises the bowl and it spills over the rim."""
    every = 5
    fields = ("liquid",)
    contract = "Two buttons (limited slide joints, resting at qpos0); cistern and bowl are two LiquidContainers (params tank, bowl, listed before this behaviour); optional cistern lid seated, angle valve joint (hinge, 0 = open)."
    inputs = dict(btn_full=In("joint_pos", "full-flush button"), btn_half=In("joint_pos", "half-flush button"), lid=In("observable", "cistern lid seated (SeatedLid.seated)", required=False),
                  valve=In("joint_pos", "fill angle valve", required=False), t=In("time"))
    outputs = dict(flush=Out("visible", "churning water in the bowl during a flush"), bowl_c0=Out("visible", "bowl water: clear"), bowl_c1=Out("visible", "bowl water: yellowish"), bowl_c2=Out("visible", "bowl water: murky"))
    params = dict(tank=(None, "", "the cistern's LiquidContainer name"), bowl=(None, "", "the bowl's LiquidContainer name"), full_l=(4.5, "L", "full flush"), half_l=(3.0, "L", "half flush"),
                  flush_lps=(1.6, "L/s", "flush valve flow"), tank_full_l=(6.0, "L", "cistern full level"), resid_l=(0.8, "L", "water below the flush valve that never leaves"),
                  seal_l=(1.6, "L", "trap seal (the bowl's standing water)"), siphon_lps=(2.5, "L/s", "siphon capacity to the sewer during a flush"), siphon_floor=(0.25, "", "the siphon draws the bowl down to this share of the seal"),
                  trap_lps=(1.0, "L/s", "trap overflow capacity at other times"), clog_lps=(0.004, "L/s", "the same when blocked"), refill_lps=(0.12, "L/s", "fill valve flow"),
                  cold_c=(15.0, "C", "supply temperature"),
                  press_frac=(0.7, "", "button past this fraction of its travel is pressed"), release_frac=(0.3, "", "back within this is released"), clean_frac=(0.03, "", "other matter (urine, dirty water) below this share is clean"))
    observables = dict(tank_l=Obs("float", "L", "water in the cistern"), bowl_l=Obs("float", "L", "water in the bowl"), flushing=Obs("bool", "", "flushing"),
                       flush_count=Obs("int", "", "flushes (with water)"), full_count=Obs("int", "", "full flushes"), half_count=Obs("int", "", "half flushes"),
                       dry_count=Obs("int", "", "presses with no flush (cistern empty, lid not seated)"), last_flush_l=Obs("float", "L", "water of the last flush"),
                       flushed_l=Obs("float", "L", "flush water so far"), refilling=Obs("bool", "", "refilling"), supply_open=Obs("bool", "", "angle valve open"),
                       lid_ok=Obs("bool", "", "cistern lid seated (the buttons reach the flush valve)"), bowl_kind=Obs("str", "", "main content of the bowl water"),
                       bowl_dirty_frac=Obs("float", "", "share of the bowl water that is not clean water"), bowl_clean=Obs("bool", "", "bowl water clean"), seal_ok=Obs("bool", "", "trap seal full (no smell)"),
                       sewer_l=Obs("float", "L", "to the sewer so far"), sewer_mix=Obs("dict", "L", "what went to the sewer (L by kind)"), overflowed_l=Obs("float", "L", "spilt over the bowl so far"),
                       clogged=Obs("bool", "", "blocked"), log=Obs("list", "", "[time s, event, value]"))

    def setup(self, info):
        p = self.p
        if not p["tank"] or not p["bowl"]:
            raise BindingError(f"behaviour {self.name} (ToiletFlush): params tank and bowl (the two LiquidContainer names) are required")
        self.bf = travel(info["btn_full"], "auto", self.name)
        self.bh = travel(info["btn_half"], "auto", self.name)
        self.v = travel(info["valve"], "auto", self.name) if "valve" in info else None
        self.s.update(tank_l=0.0, bowl_l=0.0, flushing=False, flush_count=0, full_count=0, half_count=0, dry_count=0, last_flush_l=0.0, flushed_l=0.0,
                      refilling=False, supply_open=True, lid_ok=True, bowl_kind="water", bowl_dirty_frac=0.0, bowl_clean=True, seal_ok=True, sewer_l=0.0,
                      sewer_mix={}, overflowed_l=0.0, clogged=False, log=[], _down_f=False, _down_h=False, _left=0.0, _shade=-1)

    def command(self, verb, inp, on=True, **kw):
        if verb != "clog":
            return super().command(verb, inp)
        self.s["clogged"] = bool(on)
        self.s["log"].append([round(float(inp.get("t", 0.0)), 3), "clog" if on else "unclog", 0])
        return dict(ok=True, clogged=self.s["clogged"])

    def _to_sewer(self, lq, b, liters):
        mix, _ = lq.contents(b)
        V = lq.volume(b)
        got = lq.remove(b, liters)
        if got > 0 and V > 0:
            for k, v in mix.items():
                self.s["sewer_mix"][k] = self.s["sewer_mix"].get(k, 0.0) + got * v / V
        self.s["sewer_l"] += got
        return got

    def _bowl_add(self, lq, liters, temp, mix):
        b = self.p["bowl"]
        over = lq.add(b, liters, temp, mix=mix)
        if over > 1e-9:
            self.s["overflowed_l"] += over
            c = lq.s["c"][b]
            lq.spill([c["pos"][0], c["pos"][1] - 0.15, c["pos"][2]], over, source=b, mix=mix)

    def step(self, inp, dt):
        s, p = self.s, self.p
        lq = self.f["liquid"]
        tk, b, t = p["tank"], p["bowl"], inp["t"]
        s["lid_ok"] = bool(inp["lid"]) if "lid" in inp else True
        s["supply_open"] = (1.0 - _frac(inp["valve"], *self.v)) > 0.5 if self.v else True
        press = []
        for key, tr, kind in (("_down_f", self.bf, "full"), ("_down_h", self.bh, "half")):
            f = _frac(inp["btn_" + kind], *tr)
            if not s[key] and f > p["press_frac"]:
                s[key] = True
                press.append(kind)
            elif s[key] and f < p["release_frac"]:
                s[key] = False
        for kind in press:
            if s["flushing"]:
                continue
            avail = lq.volume(tk) - p["resid_l"]
            if not s["lid_ok"] or avail < 0.05:
                s["dry_count"] += 1
                s["log"].append([round(t, 3), f"dry_{kind}", "lid" if not s["lid_ok"] else "empty"])
                continue
            dose = min(p["full_l"] if kind == "full" else p["half_l"], avail)
            s["flushing"], s["_left"] = True, dose
            s["flush_count"] += 1
            s[kind + "_count"] += 1
            s["last_flush_l"] = dose
            s["log"].append([round(t, 3), kind, round(dose, 3)])
        if s["flushing"]:
            x = min(p["flush_lps"] * dt, s["_left"])
            mix, _ = lq.contents(tk)
            temp = lq.temp(tk)
            got = lq.remove(tk, x)
            s["_left"] -= x
            s["flushed_l"] += got
            if got > 0:
                self._bowl_add(lq, got, temp, mix or {"water": 1.0})
            if s["_left"] <= 1e-9:
                s["flushing"] = False
        # ---- trap: water above the seal goes to the sewer (the siphon draws the level down during a flush)
        V = lq.volume(b)
        floor = p["seal_l"] * (p["siphon_floor"] if s["flushing"] else 1.0)
        cap = p["clog_lps"] if s["clogged"] else (p["siphon_lps"] if s["flushing"] else p["trap_lps"])
        if V > floor:
            self._to_sewer(lq, b, min(V - floor, cap * dt))
        # ---- refill
        need = p["tank_full_l"] - lq.volume(tk)
        refill = s["supply_open"] and (need > 1e-6 or lq.volume(b) < p["seal_l"] - 1e-6) and not s["flushing"]
        s["refilling"] = refill
        if refill:
            q = p["refill_lps"] * dt
            dt_need, db_need = max(need, 0.0), max(p["seal_l"] - lq.volume(b), 0.0)
            # the fill valve feeds the cistern and, through the refill tube, the bowl; split by what each still lacks so both fill at about the same time (as the real refill tube is sized)
            to_bowl = q * db_need / (dt_need + db_need) if db_need > 0 else 0.0
            to_tank = min(q - to_bowl, dt_need)
            if to_tank > 0:
                lq.add(tk, to_tank, p["cold_c"])
            if to_bowl > 0:
                self._bowl_add(lq, to_bowl, p["cold_c"], {"water": 1.0})
        # ---- published
        mix, _ = lq.contents(b)
        Vb = lq.volume(b)
        dirty = (1.0 - mix.get("water", 0.0) / Vb) if Vb > 0 else 0.0
        s.update(tank_l=lq.volume(tk), bowl_l=Vb, bowl_kind=lq.kind(b) if Vb > 0 else "", bowl_dirty_frac=dirty,
                 bowl_clean=dirty < p["clean_frac"], seal_ok=Vb >= p["seal_l"] * 0.9)
        shade = 0 if dirty < p["clean_frac"] else (1 if dirty < 0.3 else 2)
        out = dict(flush=s["flushing"])
        if shade != s["_shade"]:
            s["_shade"] = shade
            out.update(bowl_c0=shade == 0, bowl_c1=shade == 1, bowl_c2=shade == 2)
        return out


# ====================================================================== shower floor drain
@register
class FloorDrain(Behavior):
    """The shower floor falls to the drain: wet patches whose centre lies in the shower area drain with time constant tau_s, each
    leaving a film film_l (the floor stays wet and slippery: mop it or let it dry). A blocked drain takes at most clog_lps: by command
    block (the scenario sets it) or a hair clump on the grate (a real body bound as hair; centre within 2 cm above the grate rectangle
    blocks it, lifting it off clears it). While blocked, water in the area beyond what the falls hold (hold_l) runs out over the area's
    open side (-y) and forms patches outside.
    Patches are in or out by their centre: once a large spill outside exists, nearby water inside merges into it (the liquid field's
    merge rule), so while blocked zone_l reads low and outside_l high."""
    every = 25
    fields = ("liquid",)
    contract = "Frame zone (centre of the shower area, z up); the area is x +-half_x, y +-half_y; spilled water leaves over the -y side. Optional: grate (grate centre) and hair (hair clump bodies)."
    inputs = dict(zone=In("frame_pose", "centre of the shower area"), grate=In("frame_pose", "drain grate centre (is the hair clump on it)", required=False),
                  hair=In("body_pose", "{name: body}: hair clumps", required=False, many=True), t=In("time"))
    params = dict(half_x=(0.5, "m", "half width of the shower area"), half_y=(0.45, "m", "half depth of the shower area"), tau_s=(6.0, "s", "time constant of the floor water draining"),
                  film_l=(0.05, "L", "film left of each patch after draining"), hold_l=(3.0, "L", "water the falls hold when the drain is blocked (no water bar)"), blocked=(False, "", "the drain starts blocked (as command block)"),
                  clog_lps=(0.01, "L/s", "what still drains when blocked (0.6 L/min against 9 L/min of shower)"), grate_hx=(0.35, "m", "grate half length (along frame x)"), grate_hy=(0.035, "m", "grate half width (along y)"),
                  hair_dz=(0.02, "m", "hair clump centre within this above the grate top lies on it"))
    observables = dict(zone_l=Obs("float", "L", "water on the shower floor (patches centred in the area)"), zone_wet=Obs("bool", "", "shower floor wet"), drained_l=Obs("float", "L", "drained so far"),
                       outside_l=Obs("float", "L", "water on the floor within 1 m outside the area (patches centred outside; spilt water is here)"), blocked=Obs("bool", "", "drain blocked (command or hair clump)"),
                       hair_on=Obs("bool", "", "hair clump on the grate"), cmd_blocked=Obs("bool", "", "blocked by command"), drain_lps=Obs("float", "L/s", "flow into the drain now"),
                       log=Obs("list", "", "[time, event, value]"))

    def setup(self, info):
        self.s.update(zone_l=0.0, zone_wet=False, drained_l=0.0, outside_l=0.0, blocked=bool(self.p["blocked"]), cmd_blocked=bool(self.p["blocked"]), hair_on=False,
                      drain_lps=0.0, log=[])

    def command(self, verb, inp, on=True, **kw):
        if verb != "block":
            return super().command(verb, inp)
        self.s["cmd_blocked"] = bool(on)
        self.s["blocked"] = self.s["cmd_blocked"] or self.s["hair_on"]
        self.s["log"].append([round(float(inp.get("t", 0.0)), 3), "block" if on else "unblock", 0])
        return dict(ok=True, blocked=self.s["blocked"])

    def _hair(self, inp):
        if "grate" not in inp or not inp.get("hair"):
            return False
        c, R = inp["grate"]
        for pos, _ in inp["hair"].values():
            v = np.asarray(R).T @ (np.asarray(pos, float) - np.asarray(c, float))
            if abs(v[0]) <= self.p["grate_hx"] and abs(v[1]) <= self.p["grate_hy"] and -0.005 < v[2] < self.p["hair_dz"]:
                return True
        return False

    def step(self, inp, dt):
        s, p = self.s, self.p
        lq = self.f["liquid"]
        hair = self._hair(inp)
        if hair != s["hair_on"]:
            s["log"].append([round(float(inp["t"]), 3), "hair_on" if hair else "hair_off", 0])
        s["hair_on"] = hair
        s["blocked"] = s["cmd_blocked"] or hair
        c, R = inp["zone"]
        c = np.asarray(c, float)
        inside = []
        for q in lq.s["patches"]:
            v = R.T @ (np.array([q["x"], q["y"], q["z"]]) - c)
            if abs(v[0]) <= p["half_x"] and abs(v[1]) <= p["half_y"] and abs(v[2]) < 0.05:
                inside.append(q)
        k = 1.0 - math.exp(-dt / p["tau_s"])
        want = [(q, (q["l"] - p["film_l"]) * k) for q in inside if q["l"] > p["film_l"]]
        tot_want = sum(w for _, w in want)
        cap = p["clog_lps"] * dt if s["blocked"] else tot_want
        f = min(1.0, cap / tot_want) if tot_want > 0 else 0.0
        got_all = 0.0
        for q, w in want:
            got, _, _ = lq.absorb_patch(q, w * f)
            got_all += got
        s["drained_l"] += got_all
        s["drain_lps"] = got_all / dt if dt > 0 else 0.0
        lq.prune_patches()
        if s["blocked"]:
            inside = [q for q in lq.s["patches"] if q in inside]
            tot = sum(q["l"] for q in inside)
            if tot > p["hold_l"]:
                over = tot - p["hold_l"]
                mix, n = {}, 0.0
                for q in inside:
                    got, m_, _ = lq.absorb_patch(q, over * q["l"] / tot)
                    for kk, vv in m_.items():
                        mix[kk] = mix.get(kk, 0.0) + vv
                    n += got
                lq.prune_patches()
                if n > 0:
                    edge = c + R @ np.array([0.0, -p["half_y"] - 0.12, 0.02])
                    lq.spill(edge, n, mix=mix or None)
        zl = ol = 0.0
        for q in lq.s["patches"]:
            v = R.T @ (np.array([q["x"], q["y"], q["z"]]) - c)
            if abs(v[2]) >= 0.05:
                continue
            if abs(v[0]) <= p["half_x"] and abs(v[1]) <= p["half_y"]:
                zl += q["l"]
            elif abs(v[0]) <= p["half_x"] + 1.0 and abs(v[1]) <= p["half_y"] + 1.0:
                ol += q["l"]
        s["zone_l"], s["zone_wet"], s["outside_l"] = zl, zl > 1e-6, ol


# ====================================================================== soft close
@register
class SoftClose(Behavior):
    """Soft-close hinge (rotary damper with a one-way clutch): joint damping close_damping turning shut, open_damping turning open."""
    every = 1
    contract = "One limited hinge, resting (closed) at its qpos0 end."
    inputs = dict(joint=In("joint_pos", "hinge"), vel=In("joint_vel", "speed of the same joint"))
    outputs = dict(damping=Out("joint_damping", "damping of the same joint"))
    params = dict(close_damping=(3.0, "N m s/rad", "damping while closing"), open_damping=(0.05, "N m s/rad", "while opening"), deadband=(0.02, "rad/s", "no switching below this speed"))
    observables = dict(closing=Obs("bool", "", "closing (damper acting)"), angle_deg=Obs("float", "deg", "opening angle"), close_count=Obs("int", "", "times closed"))

    def setup(self, info):
        r, e = travel(info["joint"], "auto", self.name)
        self.r, self.sg = r, (1.0 if e > r else -1.0)
        self.s.update(closing=False, angle_deg=0.0, close_count=0, _open=False)
        return dict(damping=self.p["open_damping"])

    def step(self, inp, dt):
        s, p = self.s, self.p
        a = (inp["joint"] - self.r) * self.sg
        s["angle_deg"] = math.degrees(a)
        if a > math.radians(10):
            s["_open"] = True
        elif a < math.radians(2) and s["_open"]:
            s["_open"] = False
            s["close_count"] += 1
        w = inp["vel"] * self.sg
        closing = w < -p["deadband"] or (s["closing"] and w < p["deadband"])
        if closing != s["closing"]:
            s["closing"] = closing
            return dict(damping=p["close_damping"] if closing else p["open_damping"])


# ====================================================================== sorting judge
@register
class SortJudge(Behavior):
    """Sorting bin judge: reads RegionCount's counts ({compartment: {kind: count}}) and counts right and wrong items by what each
    compartment takes."""
    every = 25
    inputs = dict(counts=In("observable", "RegionCount.counts"), t=In("time"))
    params = dict(accept=({}, "", "{compartment: [kinds it takes]}"), capacity=(12, "", "items for a compartment to count as full (only for `full`)"))
    observables = dict(correct=Obs("int", "", "items in the right compartment"), misplaced=Obs("int", "", "items in the wrong compartment"), by_bin=Obs("dict", "", "{compartment: {right, wrong}}"),
                       full=Obs("dict", "", "{compartment: full}"), last_change=Obs("float", "s", "time of the last change in the counts"))

    def setup(self, info):
        self.s.update(correct=0, misplaced=0, by_bin={}, full={}, last_change=-1.0)

    def step(self, inp, dt):
        s, p = self.s, self.p
        ok = bad = 0
        by, full = {}, {}
        for bn, kinds in (inp["counts"] or {}).items():
            acc = set(p["accept"].get(bn, ()))
            r = sum(v for k, v in kinds.items() if k in acc)
            w = sum(v for k, v in kinds.items() if k not in acc)
            by[bn] = dict(right=r, wrong=w)
            full[bn] = r + w >= p["capacity"]
            ok, bad = ok + r, bad + w
        if (ok, bad) != (s["correct"], s["misplaced"]):
            s["last_change"] = float(inp["t"])
        s.update(correct=ok, misplaced=bad, by_bin=by, full=full)


def bindings_sortbin(P="sorting_bin_pedal", name="sortbin", items=(), classes=None, class_prefix=None):
    """Sorting bin: soft-close on both lids (SoftClose), counting in both compartments (RegionCount) and the judge (SortJudge). Pedal ->
    lever -> push rod -> lid is real bodies and contact, no behaviour. The two inner buckets' prefixes are <P>_bk_l / <P>_bk_r.
    items: {item: body}; class_prefix: {name fragment: other / recycle}."""
    C = P_SPEC["sortbin"]
    B = []
    for side in "lr":
        B.append(dict(name=f"{name}_soft_{side}", type="SoftClose", bind=dict(joint=f"{P}_lid_{side}", vel=f"{P}_lid_{side}", damping=f"{P}_lid_{side}"),
                      params=dict(close_damping=0.35, open_damping=0.12)))
    if items:
        hx, hy, h = C["BX"] - 0.004, C["BY"] - 0.004, C["BH"] + 0.02
        B.append(dict(name=f"{name}_count", type="RegionCount",
                      bind=dict(frames=dict(l=f"{P}_bk_l_bucket", r=f"{P}_bk_r_bucket"), items=dict(items)),
                      params=dict(regions=dict(other=dict(frame="l", box=[[-hx, -hy, 0.0], [hx, hy, h]]), recycle=dict(frame="r", box=[[-hx, -hy, 0.0], [hx, hy, h]])),
                                  classes=dict(classes or {}), class_prefix=dict(class_prefix or {}))))
        B.append(dict(name=name, type="SortJudge", bind=dict(counts=f"{name}_count.counts"),
                      params=dict(accept=dict(other=["other"], recycle=["recycle"]))))
    return B

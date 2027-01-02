"""Balcony laundry and plants: drum washing machine, balcony tap, watering can, laundry liquid, potted plants, laundry.

New types:
    FrontWasher   the drum washer's controller: power, program, temperature and spin, start / pause; door locking (the bolt is
                  pushed by moving a joint spring's equilibrium; what holds the door is real contact of bolt and hook), filling (the
                  balcony tap's `washer` branch must be open), flushing the detergent drawer, heating, wash, rinse, drain, spin,
                  delayed unlock at the end, unlock on pause to add clothes; the drum motor (torque on the drum joint: 45 r/min
                  alternating while washing, physically 90 r/min when spinning); error codes E1 (no water) and E2 (door not
                  closed, cannot lock)
    LaundryLoad   a batch of laundry (rigid bodies): soaking in the drum wets it, it gets heavier by its absorption (mass written
                  into the body), it is clean after enough time in water with detergent, spinning leaves a residual moisture by
                  speed, out of the drum it dries by where it lies; the look switches between dry and wet, a dirty item shows stains
    PottedPlant   potting soil (a LiquidContainer): the soil holds its water and pours nothing below 60 deg of tilt; water above
                  field capacity drains from the pot's bottom (into the saucer or onto the floor); transpiration dries it (slower
                  when dry); sitting in a saucer with water it wicks water back; too dry the leaves droop, watered they recover;
                  sitting in water too long counts a root-rot risk
    CappedSpout   a pouring bottle with a cap (SpoutVessel): with the cap on nothing comes out of the mouth (SpoutVessel's spout
                  pours even with a lid; here the mouth is the outlet)
Reused: LiquidContainer, Faucet, SpringReturnButton, StopDetent, SeatedLid (robocare.behaviors.devices), SpoutVessel (library.lidded_vessels).

Ported from an earlier implementation, logic unchanged; program names, soil states and log texts are
English (module tables PROGRAM_NAMES, SOIL).
"""

import math

import numpy as np

from robocare.behaviors.core import Behavior, BindingError, In, Obs, Out, register, stable_gain, travel
from robocare.behaviors.devices import LiquidContainer
from robocare.behaviors.events import ordered_presses
from robocare.behaviors.library.lidded_vessels import SpoutVessel


def _clip(x, lo=0.0, hi=1.0):
    return min(max(x, lo), hi)


# ====================================================================== washing machine
# Program table: name -> (wash minutes, minutes per rinse, rinses, spin minutes, default water temperature C (0: cold), default spin
# r/min, litres per fill). Times are common-sense estimates (manuals of 8 kg drum washers: standard about 1 h, quick 15 min, cotton
# 60 C 1.5 h); laid out as fill, heat, wash, drain, rinse, drain, spin they match the manuals' totals in magnitude. Names are
# The knob index selects the corresponding program and defaults in this order.
PROGRAM_NAMES = (
    "standard",
    "quick15",
    "bulky",
    "cotton",
    "synthetics",
    "wool",
    "underwear",
    "kids",
    "rinse_spin",
    "spin_only",
    "drum_clean",
    "anti_mite",
)
PROGRAM_TABLE = (
    (22.0, 6.0, 2, 8.0, 40, 1000, 12.0),
    (5.0, 2.5, 1, 3.0, 0, 800, 10.0),
    (25.0, 7.0, 2, 8.0, 40, 800, 15.0),
    (35.0, 7.0, 2, 9.0, 60, 1000, 13.0),
    (18.0, 5.0, 2, 5.0, 40, 800, 12.0),
    (12.0, 5.0, 2, 3.0, 30, 600, 13.0),
    (15.0, 5.0, 2, 4.0, 40, 600, 11.0),
    (25.0, 6.0, 3, 6.0, 60, 800, 12.0),
    (0.0, 5.0, 1, 6.0, 0, 1000, 12.0),
    (0.0, 0.0, 0, 7.0, 0, 1000, 0.0),
    (40.0, 5.0, 1, 3.0, 90, 400, 14.0),
    (35.0, 6.0, 2, 8.0, 60, 1000, 12.0),
)
PROGRAMS = dict(zip(PROGRAM_NAMES, PROGRAM_TABLE))
TEMPS = (0, 20, 30, 40, 60, 90)
SPINS = (0, 400, 600, 800, 1000, 1200)
SOIL = ("dry", "moist", "wet", "waterlogged")  # PottedPlant.soil


@register
class FrontWasher(Behavior):
    """Controller of a front-loading drum washer (the laundry itself is LaundryLoad, which reads this one's observables).
    The power key switches it on and off (soft switch); the knob selects the program
    (reads StopDetent's index, only while not running; a new program resets temperature and spin to its defaults); the temperature
    and spin keys cycle their steps; start/pause: starts when idle, pauses when running, resumes when paused.
    Start: door open (door joint beyond door_tol) gives E2; otherwise the bolt is pushed out, and when it is not home within
    lock_wait (door not fully closed, the hook head in the way) E2 and the bolt retracts.
    Run: fill (the balcony tap's washer branch opening x fill_lps; with the drawer pulled out beyond drawer_tol the water runs out of
    the drawer mouth onto the floor; not enough within fill_timeout gives E1 and stops) -> the first fill flushes the main-wash
    compartment into the drum -> heat to the set temperature (heater_w) -> wash (45 r/min alternating) -> drain (drain_lps, out
    of the drain hose) -> rinses (the last fill flushes the softener compartment) -> spin (the drum physically at spin_phys_rpm,
    the display shows the set speed) -> done: shows End, unlocks after unlock_s.
    Rigid laundry (drum_pos bound): the laundry is never tumbled. Once the door is locked for a run the observable `holding` goes
    true (LaundryLoad welds every item in the drum to the drum at its current pose) and the motor starts hold_delay later; before any
    unlock (end, pause, error, switched off) the drum is turned back to the angle it had when the items were welded (indexing, PD on
    the drum joint), `holding` goes false (the welds release) and the bolt retracts hold_delay later, so the heaps sit where they were
    loaded and are taken out whole.
    Pause: the motor stops; with the water below hot_lock_c and not spinning it unlocks after pause_unlock_s so clothes can be
    added; start again locks and carries on. Time runs `speed` times faster (bench tests only; 1 in scenes)."""

    every_s = 0.02
    feedback = ("motor",)
    fields = ("liquid",)
    contract = (
        "The washer asset: door, bolt, drawer and drum joints, frames drain_out and drawer_mouth; the detergent drawer's three "
        "compartments are three liquid containers (behaviour names in parameter boxes); each of the four keys has a "
        "SpringReturnButton, the knob a StopDetent."
    )
    ordered_inputs = ("power_btn", "start_btn", "temp_btn", "spin_btn")
    inputs = dict(
        power_btn=In("observable", "power key's press_count"),
        start_btn=In("observable", "start/pause key's press_count"),
        temp_btn=In("observable", "temperature key's press_count", required=False),
        spin_btn=In("observable", "spin key's press_count", required=False),
        program=In("observable", "program knob StopDetent's index"),
        door=In("joint_pos", "door hinge joint"),
        bolt=In("joint_pos", "bolt joint"),
        drawer=In("joint_pos", "detergent drawer slide joint"),
        drum=In("joint_vel", "drum joint angular velocity"),
        drum_pos=In(
            "joint_pos",
            "drum joint angle (rigid-laundry mode: return to the lock angle before the welds release)",
            required=False,
        ),
        supply=In("joint_pos", "the balcony tap's washer-branch lever joint (unbound: always water)", required=False),
        drain_out=In("frame_pose", "drain hose outlet"),
        drawer_mouth=In("frame_pose", "lower lip of the drawer mouth"),
        t=In("time"),
    )
    outputs = dict(
        bolt_spring=Out("joint_spring", "the bolt's spring (pushed out to lock, back to unlock), bind the bolt joint"),
        motor=Out("joint_force", "drum motor torque, bind the drum joint"),
        display=Out("text", "display text"),
        run=Out("emission", "start key's light ring"),
        lock=Out("emission", "door lock icon"),
        water=Out("visible", "water visible through the door glass"),
        suds=Out("visible", "suds"),
    )
    name_params = ("boxes",)
    params = dict(
        boxes=(dict(main="", soft="", pre=""), "", "liquid container names of the drawer's three compartments"),
        speed=(1.0, "", "time acceleration (bench tests only)"),
        fill_lps=(0.20, "L/s", "fill flow (12 L/min)"),
        drain_lps=(0.35, "L/s", "drain pump flow (21 L/min)"),
        supply_open=(
            0.30,
            "",
            "tap lever opening above this fraction of travel counts as open (fully open is above 0.6)",
        ),
        fill_timeout=(240.0, "s", "fill timeout, E1"),
        drawer_tol=(0.030, "m", "drawer pulled out beyond this: the fill water runs out of the drawer mouth"),
        door_tol=(0.012, "rad", "door opening below this counts as closed"),
        lock_wait=(4.0, "s", "bolt not home this long after pushing: E2"),
        bolt_speed=(
            0.006,
            "m/s",
            "bolt travel speed out and back (a wax lock takes 1-2 s; the spring's equilibrium moves at this speed)",
        ),
        bolt_k=(
            800.0,
            "N/m",
            "bolt spring stiffness (1.6 N up when locked, 7 N when held by the hook; 10-17 N down when retracting)",
        ),
        bolt_frac=(0.8, "", "bolt travel fraction above this: locked"),
        unlock_s=(60.0, "s", "unlock delay after the program ends"),
        pause_unlock_s=(3.0, "s", "unlock delay after pausing (when the water is not hot)"),
        hot_lock_c=(45.0, "C", "water above this: no unlock on pause"),
        inlet_c=(15.0, "C", "inlet water temperature (tap water in November)"),
        heater_w=(2000.0, "W", "heater power"),
        wash_rpm=(45.0, "r/min", "drum speed while washing"),
        spin_phys_rpm=(90.0, "r/min", "physical drum speed when spinning (display and extraction use the set speed)"),
        motor_kv=(1.2, "N m s/rad", "motor speed-loop gain"),
        motor_max=(15.0, "N m", "motor torque limit"),
        tumble=((12.0, 3.0), "s", "alternating: run this long, pause this long"),
        suds_ml=(120.0, "mL", "more detergent than this per dose: too many suds"),
        program0=(0, "", "program at the knob's start position (display only)"),
        hold_delay=(
            0.3,
            "s",
            "after the welds engage the motor waits this long; after they release the bolt waits this long",
        ),
        index_kp=(40.0, "N m/rad", "indexing: angle gain"),
        index_kd=(5.0, "N m s/rad", "indexing: damping gain"),
        index_tol=(0.035, "rad", "indexing done within this angle (2 deg) and below 0.1 rad/s"),
    )
    observables = dict(
        powered=Obs("bool", "", "always true: appliances are always powered"),
        on=Obs("bool", "", "switched on (power key)"),
        program=Obs("str", "", "selected program"),
        temp_set=Obs("int", "C", "set water temperature (0: cold)"),
        spin_set=Obs("int", "r/min", "set spin speed (0: no spin)"),
        phase=Obs("str", "", "off / idle / lock / fill / heat / wash / drain / rinse / spin / done / paused / error"),
        running=Obs("bool", "", "running a program (paused included)"),
        paused=Obs("bool", "", "paused"),
        remaining_s=Obs("float", "s", "remaining time (as displayed)"),
        display_text=Obs("str", "", "display text"),
        door_closed=Obs("bool", "", "door closed (opening below door_tol)"),
        door_locked=Obs("bool", "", "bolt home (door cannot be pulled open)"),
        error=Obs("str", "", "error code: E1 no water, E2 door not closed; empty when none"),
        error_count=Obs("int", "", "errors so far"),
        water_l=Obs("float", "L", "water in the drum"),
        water_c=Obs("float", "C", "water temperature in the drum"),
        detergent_ml=Obs("float", "mL", "detergent in this water"),
        softener_ml=Obs("float", "mL", "softener in this water"),
        conc_ml_l=Obs("float", "mL/L", "detergent concentration"),
        suds_over=Obs("bool", "", "too much detergent (too many suds)"),
        washing=Obs("bool", "", "washing (wash phase, water in the drum)"),
        rinse_no=Obs("int", "", "current rinse number (0 when not rinsing)"),
        spin_rpm=Obs("float", "r/min", "displayed drum speed (the set speed when spinning)"),
        drum_rpm=Obs("float", "r/min", "physical drum speed"),
        cycle_count=Obs("int", "", "complete cycles"),
        filled_l=Obs("float", "L", "water filled so far"),
        drained_l=Obs("float", "L", "water drained so far"),
        spilled_l=Obs("float", "L", "water run out of the drawer mouth onto the floor"),
        log=Obs("list", "", "[time, event]"),
        holding=Obs("bool", "", "the laundry in the drum is welded to the drum (rigid-laundry mode)"),
        lock_angle=Obs("float", "rad", "drum angle when the laundry was welded (the drum returns here before release)"),
        indexing=Obs("bool", "", "turning the drum back to the lock angle before releasing the laundry"),
    )

    def setup(self, info):
        p = self.p
        self.bt = info["bolt"]["range"][1]
        self.supply = travel(info["supply"], "auto", self.name) if "supply" in info else None
        progs = list(PROGRAMS)
        pr = progs[int(p["program0"]) % len(progs)]
        d = PROGRAMS[pr]
        self.s.update(
            powered=True,
            on=False,
            program=pr,
            temp_set=d[4],
            spin_set=d[5],
            phase="off",
            running=False,
            paused=False,
            remaining_s=0.0,
            display_text="",
            door_closed=True,
            door_locked=False,
            error="",
            error_count=0,
            water_l=0.0,
            water_c=p["inlet_c"],
            detergent_ml=0.0,
            softener_ml=0.0,
            conc_ml_l=0.0,
            suds_over=False,
            washing=False,
            rinse_no=0,
            spin_rpm=0.0,
            drum_rpm=0.0,
            cycle_count=0,
            filled_l=0.0,
            drained_l=0.0,
            spilled_l=0.0,
            log=[],
            _btn=None,
            _plan=[],
            _i=0,
            _ph_t=0.0,
            _ph_left=0.0,
            _lock_t=-1.0,
            _unlock_at=-1.0,
            _want_lock=False,
            _tum=0.0,
            _fill_t=0.0,
            _first=True,
            _spin_t=0.0,
            _prog_i=-1,
            _bref=-0.012,
            _flushed=-1,
            holding=False,
            lock_angle=0.0,
            indexing=False,
            _hold_t=-1.0,
            _rel_t=-1.0,
        )
        self.rigid = "drum_pos" in info
        out = dict(bolt_spring=(p["bolt_k"], -0.012), motor=0.0, display="", run=0.0, lock=0.0, water=False, suds=False)
        return {k: v for k, v in out.items() if k in self._writers}

    # ---------------- program
    def _plan(self, prog, temp, spin):
        """A program laid out as a phase list [(phase, arguments), ...]. Seconds of 'real' time (simulation time x speed)."""
        wash, rinse, n_rinse, sp, _, _, fill = PROGRAMS[prog]
        plan = []
        if wash > 0:
            plan += [
                ("fill", dict(target=fill, box="main", rinse=0)),
                ("heat", dict(temp=temp)),
                ("wash", dict(dur=wash * 60.0)),
                ("drain", {}),
            ]
        for k in range(n_rinse):
            last = k == n_rinse - 1
            plan += [
                ("fill", dict(target=fill, box="soft" if last else "", rinse=k + 1)),
                ("rinse", dict(dur=rinse * 60.0, no=k + 1)),
                ("drain", {}),
            ]
            if not last and spin > 0:
                plan += [("spin", dict(dur=60.0, rpm=min(spin, 600)))]  # a short spin between rinses
        if sp > 0 and spin > 0:
            plan += [("spin", dict(dur=sp * 60.0, rpm=spin))]
        elif sp > 0:
            plan += [("drain", {})]
        return plan

    def _nominal(self, ph, a):
        """A phase's duration at nominal flows (for the remaining-time display)."""
        p = self.p
        if ph == "fill":
            return a["target"] / p["fill_lps"]
        if ph == "drain":
            return 14.0 / p["drain_lps"]
        if ph == "heat":
            dT = max(0.0, a["temp"] - p["inlet_c"]) if a["temp"] > 0 else 0.0
            return dT * 12.0 * 4186.0 / p["heater_w"]
        return a.get("dur", 0.0)

    def _remaining(self):
        s = self.s
        plan = s["_plan"]
        if not plan:
            return 0.0
        rest = s["_ph_left"] + sum(self._nominal(ph, a) for ph, a in plan[s["_i"] + 1 :])
        return max(0.0, rest)

    def _log(self, t, what):
        self.s["log"].append([round(float(t), 2), what])

    def _err(self, t, code):
        s = self.s
        s.update(error=code, phase="error", running=False, paused=False, _want_lock=s["_want_lock"] and s["holding"])
        s["error_count"] += 1
        s["_unlock_at"] = t  # unlock after an error (the door was not locked anyway, or someone must deal with it)
        self._log(t, f"error {code}")

    # ---------------- every step
    def step(self, inp, dt):
        p = self.p
        door_closed = float(inp["door"]) < p["door_tol"]
        locked = door_closed and float(inp["bolt"]) / self.bt >= p["bolt_frac"]
        # Controls and interlocks can change the phase within the same tick.
        self._controls(inp, door_closed)
        self._interlock(inp, locked)
        motor_w, washing = self._cycle(inp, dt * p["speed"], locked)
        torque = self._torque(inp, dt, locked, motor_w)
        return self._outputs(inp, dt, door_closed, locked, washing, torque)

    def _controls(self, inp, door_closed):
        s, p, t = self.s, self.p, inp["t"]
        counts = {key: int(inp.get(key) or 0) for key in self.ordered_inputs}
        if s["_btn"] is None:
            s["_btn"] = counts.copy()
            for key, number in s.get("_press_order", ()):
                s["_btn"][key] = min(s["_btn"][key], number - 1)
        elif isinstance(s["_btn"], list):
            s["_btn"] = dict(zip(self.ordered_inputs, s["_btn"]))
        presses = ordered_presses(s, counts, s["_btn"])
        progs = list(PROGRAMS)
        for key in presses or (None,):
            if key == "power_btn":
                s["on"] = not s["on"]
                self._log(t, "on" if s["on"] else "off")
                if not s["on"] and s["running"]:
                    s.update(running=False, paused=False)
                    s["_unlock_at"] = t + p["unlock_s"] / p["speed"]
                if s["on"]:
                    s.update(phase="idle", error="")
            if not s["on"]:
                s["phase"] = "off"
            if s["on"] and not s["running"]:
                pi = int(inp["program"]) % len(progs)
                if pi != s["_prog_i"]:
                    pr = progs[pi]
                    d = PROGRAMS[pr]
                    s.update(program=pr, temp_set=d[4], spin_set=d[5], _prog_i=pi)
                    if s["phase"] in ("done", "error"):
                        s.update(phase="idle", error="")
                if key == "temp_btn":
                    k = TEMPS.index(s["temp_set"]) if s["temp_set"] in TEMPS else 0
                    s["temp_set"] = TEMPS[(k + 1) % len(TEMPS)]
                if key == "spin_btn":
                    k = SPINS.index(s["spin_set"]) if s["spin_set"] in SPINS else 0
                    s["spin_set"] = SPINS[(k + 1) % len(SPINS)]
            elif not s["on"]:
                s["_prog_i"] = -1
            if s["on"] and key == "start_btn":
                self._start_pause(t, door_closed)

    def _start_pause(self, t, door_closed):
        s = self.s
        if s["running"] and not s["paused"]:
            s.update(paused=True, _unlock_at=-1.0)
            self._log(t, "pause")
        elif not door_closed:
            self._err(t, "E2")
        elif s["running"]:
            s.update(paused=False, _want_lock=True, _lock_t=t, _unlock_at=-1.0)
            self._log(t, "resume")
        else:
            s.update(
                running=True,
                paused=False,
                error="",
                phase="lock",
                _want_lock=True,
                _lock_t=t,
                _unlock_at=-1.0,
                _plan=self._plan(s["program"], s["temp_set"], s["spin_set"]),
                _i=0,
                _ph_t=0.0,
                _first=True,
                detergent_ml=0.0,
                softener_ml=0.0,
                suds_over=False,
                _flushed=-1,
            )
            s["_ph_left"] = self._nominal(*s["_plan"][0]) if s["_plan"] else 0.0
            self._log(t, f"start {s['program']} {s['temp_set']} C {s['spin_set']} r/min")

    def _interlock(self, inp, locked):
        p, s, t = self.p, self.s, inp["t"]
        if s["running"] and s["_want_lock"] and not locked and s["_lock_t"] >= 0 and t - s["_lock_t"] > p["lock_wait"]:
            self._err(t, "E2")
        if s["_unlock_at"] >= 0 and t >= s["_unlock_at"]:
            s["_unlock_at"] = -1.0
            if s["holding"]:
                s["indexing"] = True  # turn back to the lock angle, release the welds, then unlock
                self._log(t, "indexing")
            else:
                s["_want_lock"] = False
                self._log(t, "unlock")
        if s["_rel_t"] >= 0 and t - s["_rel_t"] >= p["hold_delay"]:
            s["_rel_t"] = -1.0
            s["_want_lock"] = False
            self._log(t, "unlock")
        if (
            self.rigid
            and s["running"]
            and not s["paused"]
            and locked
            and not s["holding"]
            and not s["indexing"]
            and s["_rel_t"] < 0
        ):
            s.update(
                holding=True, lock_angle=round(float(inp["drum_pos"]), 5), _hold_t=t
            )  # weld the laundry where it lies
            self._log(t, "hold")
        if (
            s["paused"]
            and s["_want_lock"]
            and s["_unlock_at"] < 0
            and s["water_c"] < p["hot_lock_c"]
            and s["phase"] != "spin"
        ):
            s["_unlock_at"] = t + p["pause_unlock_s"]

    def _cycle(self, inp, rdt, locked):
        p, s, t = self.p, self.s, inp["t"]
        motor_w = 0.0  # target angular velocity rad/s
        washing = False
        if s["running"] and not s["paused"] and locked:
            plan = s["_plan"]
            if s["_i"] >= len(plan):
                s.update(running=False, phase="done", rinse_no=0)
                s["cycle_count"] += 1
                s["_unlock_at"] = t + p["unlock_s"] / p["speed"]
                self._log(t, "done")
            else:
                motor_w, washing = self._advance_phase(inp, rdt, plan)
        elif s["running"] and s["paused"]:
            s["phase"] = "paused"
            s["spin_rpm"] = 0.0
        if not s["running"] and s["phase"] not in ("done", "error", "off"):
            s["phase"] = "idle" if s["on"] else "off"
        if not s["running"]:
            s.update(rinse_no=0, spin_rpm=0.0)
        # the water cools slowly (drum and water to the room 25 W/K, common-sense estimate)
        if s["water_l"] > 0:
            s["water_c"] += (20.0 - s["water_c"]) * 25.0 * rdt / (s["water_l"] * 4186.0 + 15000.0)
        else:
            s["water_c"] = p["inlet_c"]
        return motor_w, washing

    def _advance_phase(self, inp, rdt, plan):
        p, s = self.p, self.s
        motor_w, washing = 0.0, False
        ph, a = plan[s["_i"]]
        s["phase"] = ph
        s["_ph_t"] += rdt
        done = False
        if ph == "fill":
            motor_w, done = self._fill(inp, rdt, a)
        elif ph == "heat":
            tgt = a["temp"]
            if tgt > 0 and s["water_c"] < tgt and s["water_l"] > 1.0:
                s["water_c"] += p["heater_w"] * rdt / (s["water_l"] * 4186.0 + 15000.0)
                motor_w = p["wash_rpm"] * 2 * math.pi / 60.0 * self._dir(rdt)
                washing = True
                s["_ph_left"] = (tgt - s["water_c"]) * (s["water_l"] * 4186.0 + 15000.0) / p["heater_w"]
            else:
                done = True
        elif ph in ("wash", "rinse"):
            motor_w = p["wash_rpm"] * 2 * math.pi / 60.0 * self._dir(rdt)
            washing = ph == "wash" and s["water_l"] > 2.0
            s["_ph_left"] = max(0.0, a["dur"] - s["_ph_t"])
            if s["_ph_t"] >= a["dur"]:
                done = True
        elif ph in ("drain", "spin"):
            q = min(p["drain_lps"] * rdt, s["water_l"])
            if q > 0:
                self._drain(self.f["liquid"], inp["drain_out"][0], q)
            if ph == "drain":
                s["_ph_left"] = s["water_l"] / p["drain_lps"]
                if s["water_l"] <= 1e-6:
                    s.update(water_l=0.0, detergent_ml=0.0, softener_ml=0.0)
                    done = True
            else:
                ramp = _clip(s["_ph_t"] / 30.0)
                motor_w = p["spin_phys_rpm"] * 2 * math.pi / 60.0 * max(ramp, 0.35)
                s["spin_rpm"] = round(a["rpm"] * ramp, 1)
                s["_ph_left"] = max(0.0, a["dur"] - s["_ph_t"])
                if s["_ph_t"] >= a["dur"]:
                    done = True
        if ph != "spin":
            s["spin_rpm"] = 0.0
        if done and s["running"]:
            s["_i"] += 1
            s["_ph_t"] = 0.0
            if s["_i"] < len(plan):
                s["_ph_left"] = self._nominal(*plan[s["_i"]])
        return motor_w, washing

    def _fill(self, inp, rdt, a):
        p, s, lq, t = self.p, self.s, self.f["liquid"], inp["t"]
        drawer_out = float(inp["drawer"]) > p["drawer_tol"]
        supply = 1.0
        if self.supply is not None:
            f = (float(inp["supply"]) - self.supply[0]) / (self.supply[1] - self.supply[0])
            supply = (
                _clip((f - p["supply_open"] * 0.5) / (p["supply_open"] * 1.5)) if f > p["supply_open"] * 0.5 else 0.0
            )
        if a.get("rinse", 0):
            s["rinse_no"] = a["rinse"]
        q = p["fill_lps"] * supply * rdt
        if (
            q > 0 and s["_flushed"] != s["_i"] and not drawer_out
        ):  # filling flushes this fill's compartment (not with the drawer out)
            s["_flushed"] = s["_i"]
            self._flush(lq, a.get("box", ""), t)
        if q > 0:
            if drawer_out:  # drawer not pushed back: the water runs out of the drawer mouth
                pos = inp["drawer_mouth"][0]
                lq.spill([float(pos[0]), float(pos[1]), float(pos[2])], q, kind="water")
                s["spilled_l"] += q
            else:
                s["water_c"] = (s["water_c"] * s["water_l"] + p["inlet_c"] * q) / (s["water_l"] + q)
                s["water_l"] += q
            s["filled_l"] += q
        motor_w = 30.0 * 2 * math.pi / 60.0 * self._dir(rdt)
        s["_ph_left"] = max(0.0, (a["target"] - s["water_l"]) / p["fill_lps"])
        done = s["water_l"] >= a["target"] - 1e-6
        if not done and s["_ph_t"] > p["fill_timeout"]:
            self._err(t, "E1")
        return motor_w, done

    def _torque(self, inp, dt, locked, motor_w):
        p, s, t = self.p, self.s, inp["t"]
        w = float(inp["drum"])
        tau = 0.0
        held_ok = not self.rigid or (s["holding"] and t - s["_hold_t"] >= p["hold_delay"])
        if s["running"] and not s["paused"] and locked and abs(motor_w) > 0 and held_ok and not s["indexing"]:
            tau = _clip(
                stable_gain(p["motor_kv"], inp.get("motor.m_eff"), dt) * (motor_w - w), -p["motor_max"], p["motor_max"]
            )
        if s["indexing"]:
            err = (s["lock_angle"] - float(inp["drum_pos"]) + math.pi) % (2 * math.pi) - math.pi
            M = inp.get("motor.m_eff")
            tau = _clip(
                stable_gain(p["index_kp"], M, dt, order=2) * err - stable_gain(p["index_kd"], M, dt) * w,
                -p["motor_max"],
                p["motor_max"],
            )
            if abs(err) < p["index_tol"] and abs(w) < 0.1:
                s.update(indexing=False, holding=False, _rel_t=t)
                tau = 0.0
                self._log(t, f"released at {math.degrees(err):+.1f} deg from the lock angle")
        return tau

    def _outputs(self, inp, dt, door_closed, locked, washing, tau):
        p, s, t = self.p, self.s, inp["t"]
        w = float(inp["drum"])
        s["washing"] = washing
        conc = s["detergent_ml"] / s["water_l"] if s["water_l"] > 0.5 else 0.0
        s["conc_ml_l"] = round(conc, 3)
        s["remaining_s"] = (
            round(self._remaining(), 1)
            if s["running"]
            else (self._total(s["program"], s["temp_set"], s["spin_set"]) if s["on"] and s["phase"] == "idle" else 0.0)
        )
        s["drum_rpm"] = round(w * 60.0 / (2 * math.pi), 2)
        s["door_closed"], s["door_locked"] = door_closed, locked
        if not s["on"]:
            txt = ""
        elif s["error"]:
            txt = s["error"]
        elif s["phase"] == "done":
            txt = "End"
        else:
            m = int(math.ceil(s["remaining_s"] / 60.0))
            txt = f"{m // 60}:{m % 60:02d}"
        s["display_text"] = txt
        run = 0.0
        if s["running"]:
            run = 1.0 if not s["paused"] else (1.0 if int(t * 2) % 2 == 0 else 0.2)
        tgt = (self.bt + 0.002) if s["_want_lock"] else -0.012
        step = p["bolt_speed"] * dt
        if tgt > s["_bref"]:
            s["_bref"] = min(
                max(s["_bref"], float(inp["bolt"]) - 0.001) + step, tgt
            )  # out slowly (like a wax lock, from where the bolt is), back fast
        else:
            s["_bref"] = max(s["_bref"] - step * 4, tgt)
        out = dict(
            bolt_spring=(p["bolt_k"], s["_bref"]),
            motor=tau,
            display=txt,
            run=run,
            lock=1.0 if (locked and s["on"]) else 0.0,
            water=s["water_l"] > 3.0,
            suds=s["water_l"] > 3.0 and s["detergent_ml"] > 5.0,
        )
        return {k: v for k, v in out.items() if k in self._writers}

    def _dir(self, rdt):
        """Alternating: run tumble[0] s, pause tumble[1] s, run the other way ... ('real' seconds)."""
        on, off = self.p["tumble"]
        self.s["_tum"] = (self.s["_tum"] + rdt) % (2 * (on + off))
        x = self.s["_tum"]
        if x < on:
            return 1.0
        if x < on + off:
            return 0.0
        if x < 2 * on + off:
            return -1.0
        return 0.0

    def _total(self, prog, temp, spin):
        return round(sum(self._nominal(ph, a) for ph, a in self._plan(prog, temp, spin)), 1)

    def _flush(self, lq, box, t):
        """Filling flushes one drawer compartment into the drum (main wash: the first fill; softener: the last rinse fill)."""
        s, boxes = self.s, self.p["boxes"]
        name = boxes.get(box) if box else None
        if not name:
            return
        v = lq.volume(name)
        if v <= 1e-7:
            return
        mix, _ = lq.contents(name)
        got = lq.remove(name, v)
        det = sum(l for k, l in mix.items() if k == "detergent") / max(sum(mix.values()), 1e-9) * got * 1e3
        soft = sum(l for k, l in mix.items() if k == "softener") / max(sum(mix.values()), 1e-9) * got * 1e3
        s["detergent_ml"] += det
        s["softener_ml"] += soft
        s["water_l"] += got
        if det > self.p["suds_ml"]:
            s["suds_over"] = True
        self._log(t, f"flushed {box} compartment {got * 1e3:.0f} mL (detergent {det:.0f} mL)")

    def _drain(self, lq, pos, q):
        s = self.s
        frac = q / s["water_l"] if s["water_l"] > 0 else 1.0
        det = s["detergent_ml"] * frac
        s["detergent_ml"] -= det
        s["softener_ml"] -= s["softener_ml"] * frac
        s["water_l"] -= q
        s["drained_l"] += q
        lq.stream([float(pos[0]), float(pos[1]), float(pos[2])], q, s["water_c"], kind="wash_water")

    def command(self, verb, inp, **kw):
        raise BindingError(
            f"behaviour {self.name} (FrontWasher) has no command {verb}: the washer is used through its keys, knob and door only"
        )


@register
class LaundryLoad(Behavior):
    """A batch of laundry (each item a free rigid body). Per item: moisture (kg of water per kg of dry cloth), clean or not.
    In the drum (body origin inside the drum cylinder) with water in the washer: wets towards `absorb` with wet_tau; while the washer
    washes with enough detergent (min_conc) the washing time adds up and need_wash_s makes it clean; spinning moves it towards a
    residual moisture by the displayed speed (400 r/min about 1.0, 1000 about 0.65, 1200 about 0.52 kg/kg, scaled by cotton's 2.4
    kg/kg absorption). Outside the drum it dries with a time constant (fast when hung above hung_z, slow in a pile). The wet mass,
    dry weight x (1 + moisture), is written into the body (centre of mass and axes unchanged, inertia scaled with the mass).
    Rigid laundry (hold/capture bound to washer_equality's welds, holding bound to FrontWasher.holding): while the washer holds,
    every item that was in the drum when holding began is welded to the drum at its pose (no tumbling, no cloth); released when
    holding ends. The wash is a state change: state dirty -> washed -> wet -> spun (-> dry), with washed / spun flags and counts."""

    every_s = 0.05
    fields = ("liquid",)
    contract = "Laundry assets (laundry_heap_*), one free body each; the washer's frame drum_c (drum centre, z along the drum axis); FrontWasher's observables."
    inputs = dict(
        items=In("body_pose", "each item's body", many=True),
        drum=In("frame_pose", "the washer's drum centre drum_c"),
        water=In("observable", "FrontWasher.water_l"),
        washing=In("observable", "FrontWasher.washing"),
        conc=In("observable", "FrontWasher.conc_ml_l"),
        spin=In("observable", "FrontWasher.spin_rpm"),
        phase=In("observable", "FrontWasher.phase"),
        t=In("time"),
        holding=In("observable", "FrontWasher.holding (rigid-laundry mode)", required=False),
    )
    outputs = dict(
        mass=Out("body_inertial", "each item's mass (heavier when wet)", many=True),
        wet_vis=Out("visible", "each item's wet look", many=True),
        dry_vis=Out("visible", "each item's dry look", many=True),
        dirt_vis=Out("visible", "each item's stains", many=True),
        hold=Out("equality_active", "each item's weld to the drum (washer_equality)", required=False, many=True),
        capture=Out(
            "equality_capture",
            "the same welds: take the item's current pose relative to the drum",
            required=False,
            many=True,
        ),
    )
    params = dict(
        names=([], "", "item names (same order as items)"),
        dry_kg=([], "kg", "dry weight of each"),
        absorb=([], "kg/kg", "water per kg of dry cloth when soaked"),
        dirty=([], "", "dirty at the start (default: all)"),
        wet0=([], "kg/kg", "moisture at the start"),
        drum_r=(0.236, "m", "drum radius"),
        drum_half=(0.170, "m", "half the drum depth"),
        min_conc=(1.5, "mL/L", "below this detergent concentration nothing gets clean (30 mL in 12 L is 2.5)"),
        need_wash_s=(240.0, "s", "'real' seconds of washing with detergent to get clean"),
        wet_tau=(20.0, "s", "wetting time constant"),
        spin_tau=(25.0, "s", "spin extraction time constant"),
        hung_z=(1.0, "m", "body origin above this counts as hung up"),
        dry_h_hung=(4.0, "h", "hours to nearly dry (5 % left) when hung (balcony, November; common-sense estimate)"),
        dry_h_pile=(30.0, "h", "hours to nearly dry in a pile (basket, table)"),
        dry_frac=(0.05, "kg/kg", "moisture below this: dry"),
        speed=(1.0, "", "time acceleration (bench tests only)"),
        wake_kg=(0.05, "kg", "mass change that wakes the scene (bodies may be asleep)"),
    )
    observables = dict(
        in_drum=Obs("dict", "", "{item: in the drum}"),
        wet=Obs("dict", "kg/kg", "{item: kg of water per kg of dry cloth}"),
        mass_kg=Obs("dict", "kg", "{item: current mass}"),
        clean=Obs("dict", "", "{item: clean}"),
        dry=Obs("dict", "", "{item: dry}"),
        wash_s=Obs("dict", "s", "{item: time washed with detergent}"),
        n_in_drum=Obs("int", "", "items in the drum"),
        load_kg=Obs("float", "kg", "dry weight of the laundry in the drum"),
        water_kg=Obs("float", "kg", "water held by all items"),
        state=Obs("dict", "", "{item: dirty / washed / wet / spun / dry}"),
        washed=Obs("dict", "", "{item: washed clean}"),
        spun=Obs("dict", "", "{item: spun since it last got soaked}"),
        held=Obs("dict", "", "{item: welded to the drum}"),
        n_washed=Obs("int", "", "items washed clean"),
        n_held=Obs("int", "", "items welded to the drum"),
    )

    def setup(self, info):
        p = self.p
        n = len(info["items"])
        if not p["names"] or len(p["names"]) != n or len(p["dry_kg"]) != n or len(p["absorb"]) != n:
            raise BindingError(
                f"behaviour {self.name} (LaundryLoad): names, dry_kg and absorb need one entry per item ({n})"
            )
        w = self.f["liquid"].world
        m = w.model
        self.ids = [m.body(it["name"]).id for it in info["items"]]
        self.orig = [
            (float(m.body_mass[b]), m.body_ipos[b].copy(), m.body_iquat[b].copy(), m.body_inertia[b].copy())
            for b in self.ids
        ]
        self.world = w
        names = list(p["names"])
        dirty = list(p["dirty"]) or [True] * n
        wet0 = list(p["wet0"]) or [0.0] * n
        self.s.update(
            in_drum={k: False for k in names},
            wet={k: float(x) for k, x in zip(names, wet0)},
            clean={k: not bool(d) for k, d in zip(names, dirty)},
            dry={k: x < p["dry_frac"] for k, x in zip(names, wet0)},
            wash_s={k: 0.0 for k in names},
            mass_kg={k: round(p["dry_kg"][i] * (1 + wet0[i]), 4) for i, k in enumerate(names)},
            n_in_drum=0,
            load_kg=0.0,
            water_kg=round(sum(p["dry_kg"][i] * wet0[i] for i in range(n)), 4),
            _last={k: -1.0 for k in names},
            _wk=0.0,
            held={k: False for k in names},
            spun={k: False for k in names},
            washed={k: not bool(d) for k, d in zip(names, dirty)},
            state={},
            n_washed=0,
            n_held=0,
            _hold=False,
            _cap=False,
        )
        self._states()
        return self._outs()

    def _states(self):
        s = self.s
        for k in self.p["names"]:
            s["washed"][k] = bool(s["clean"][k])
            if not s["clean"][k]:
                st = "dirty"
            elif s["dry"][k]:
                st = "dry"
            elif s["spun"][k]:
                st = "spun"
            elif s["in_drum"][k] and s.get("_soaking", False):
                st = "washed"
            else:
                st = "wet"
            s["state"][k] = st
        s["n_washed"] = sum(bool(v) for v in s["washed"].values())
        s["n_held"] = sum(bool(v) for v in s["held"].values())

    def _outs(self):
        p, s = self.p, self.s
        mass, wv, dv, dirt = [], [], [], []
        for i, k in enumerate(p["names"]):
            m0, ipos, iquat, I0 = self.orig[i]
            mk = p["dry_kg"][i] * (1.0 + s["wet"][k])
            sc = mk / m0
            # Each change contributes once to the wake threshold, even below a gram.
            s["_last"][k] = mk
            mass.append((mk, ipos.copy(), iquat.copy(), I0 * sc))
            wv.append(s["wet"][k] >= 0.15)
            dv.append(s["wet"][k] < 0.15)
            dirt.append(not s["clean"][k])
        out = dict(mass=mass, wet_vis=wv, dry_vis=dv, dirt_vis=dirt)
        W = getattr(self, "_writers", {})
        if "hold" in W:
            out["hold"] = [bool(s["held"][k]) for k in p["names"]]
        if "capture" in W:
            out["capture"] = [bool(s["_cap"] and s["held"][k]) for k in p["names"]]
        s["_cap"] = False
        return out

    def step(self, inp, dt):
        p, s = self.p, self.s
        rdt = dt * p["speed"]
        c, R = inp["drum"]
        ax = R[:, 2]
        water, washing, conc, spin = float(inp["water"]), bool(inp["washing"]), float(inp["conc"]), float(inp["spin"])
        hold = bool(inp.get("holding", False))
        s["_soaking"] = water > 3.0
        n_in, load, wkg, changed = 0, 0.0, 0.0, 0.0
        for i, (k, (pos, _)) in enumerate(zip(p["names"], inp["items"])):
            d = np.asarray(pos, float) - c
            a = float(d @ ax)
            r = float(np.linalg.norm(d - a * ax))
            inside = r <= p["drum_r"] and abs(a) <= p["drum_half"]
            s["in_drum"][k] = inside
            w0 = s["wet"][k]
            sat = float(p["absorb"][i])
            w = w0
            if inside:
                n_in += 1
                load += p["dry_kg"][i]
                if spin > 1.0:
                    res = _clip(1.3 - 0.00065 * spin, 0.45, 1.3) * sat / 2.4
                    if w > res:
                        w = res + (w - res) * math.exp(-rdt / p["spin_tau"])
                    if w <= res * 1.1 + 0.02:
                        s["spun"][k] = True
                elif water > 3.0:
                    w = sat + (w - sat) * math.exp(-rdt / p["wet_tau"])
                    s["spun"][k] = False
                if washing and conc >= p["min_conc"]:
                    s["wash_s"][k] += rdt
                    if s["wash_s"][k] >= p["need_wash_s"]:
                        s["clean"][k] = True
            elif w > 0:
                hours = p["dry_h_hung"] if float(pos[2]) >= p["hung_z"] else p["dry_h_pile"]
                tau = hours * 3600.0 / 3.0  # three time constants leave 5 %
                w = w * math.exp(-rdt / tau)
                if w < 1e-4:
                    w = 0.0
            s["wet"][k] = w
            s["dry"][k] = w < p["dry_frac"]
            mk = p["dry_kg"][i] * (1.0 + w)
            s["mass_kg"][k] = round(mk, 4)
            wkg += p["dry_kg"][i] * w
            changed += abs(mk - s["_last"][k])
        s.update(n_in_drum=n_in, load_kg=round(load, 4), water_kg=round(wkg, 4))
        if hold and not s["_hold"]:  # the washer locked: weld what is in the drum, where it lies
            for k in p["names"]:
                s["held"][k] = bool(s["in_drum"][k])
            s["_cap"] = True
        elif not hold and s["_hold"]:
            for k in p["names"]:
                s["held"][k] = False
        s["_hold"] = hold
        self._states()
        s["_wk"] += changed
        if s["_wk"] > p["wake_kg"]:
            s["_wk"] = 0.0
            self.world.wake()
        return self._outs()


# ====================================================================== potted plant
@register
class PottedPlant(LiquidContainer):
    """Potting soil (a container in the liquid field; the water's weight is added to the pot). Unlike a plain container:
    the soil holds its water: tilted less than hold_tilt_deg the pot pours nothing (the opening reported to the liquid field points
    up); tilted further it pours like a straight cylinder; water above field capacity fc_l drains from the bottom hole with drain_tau
    (into the saucer below, or onto the floor as a wet patch); transpiration et_l_day dries it (slower when drier); sitting in a
    saucer with water the soil wicks it back (up to field capacity); moisture (fraction of field capacity) below wilt droops the
    leaves over droop_h hours, watered above 0.5 they recover over recover_h hours; soil sitting in water (moisture above 1.1, or
    in a saucer with water) for more than rot_h hours in total counts a root-rot risk (species with rot_h 0: never)."""

    every_s = 0.02
    contract = (
        LiquidContainer.contract
        + " Also a frame `drain` (the pot's bottom hole); the saucer (optional) is another liquid container named in parameter saucer, its opening frame bound to saucer_opening."
    )
    inputs = dict(
        LiquidContainer.inputs,
        drain=In("frame_pose", "pot bottom hole"),
        saucer_opening=In("frame_pose", "the saucer's opening (is the pot standing in it)", required=False),
        t=In("time"),
    )
    outputs = dict(
        LiquidContainer.outputs,
        leaves_ok=Out("visible", "leaves upright"),
        leaves_droop=Out("visible", "leaves drooping"),
        leaves_wilt=Out("visible", "leaves wilted"),
        soil_wet=Out("visible", "wet soil colour"),
    )
    name_params = ("saucer",)
    params = dict(
        LiquidContainer.params,
        species=("", "", "species (display)"),
        fc_l=(1.2, "L", "field capacity (water the soil holds)"),
        et_l_day=(0.15, "L/day", "transpiration per day when moist"),
        wilt=(0.30, "", "moisture (of field capacity) below this: leaves start drooping"),
        needs=(0.45, "", "moisture below this: needs water"),
        droop_h=(6.0, "h", "hours from upright to fully wilted"),
        recover_h=(1.5, "h", "hours from wilted to upright after watering"),
        rot_h=(0.0, "h", "hours sitting in water for a root-rot risk (0: never)"),
        drain_tau=(
            20.0,
            "s",
            "time constant of excess water draining from the bottom (no more dripping 1-2 min after watering; common-sense estimate)",
        ),
        drain_lift=(
            0.035,
            "m",
            "height above the drain hole where drained water enters the liquid field (above the saucer's rim so the saucer catches it; without a saucer it lands on the floor)",
        ),
        hold_tilt_deg=(60.0, "deg", "the soil's water does not pour below this tilt"),
        saucer=("", "", "the saucer's liquid container name (empty: none)"),
        wick_lph=(0.6, "L/h", "wicking from the saucer back into the soil"),
        speed=(1.0, "", "time acceleration (transpiration, drooping, recovery, rot; bench tests only)"),
        droop0=(0.0, "", "droop at the start 0-1"),
    )
    observables = dict(
        LiquidContainer.observables,
        moisture=Obs(
            "float", "", "soil moisture as a fraction of field capacity (1 watered through, above 1 waterlogged)"
        ),
        soil=Obs("str", "", "dry / moist / wet / waterlogged"),
        droop=Obs("float", "", "leaf droop 0-1"),
        wilted=Obs("bool", "", "wilted (droop above 2/3)"),
        needs_water=Obs("bool", "", "needs water"),
        drained_l=Obs("float", "L", "water drained from the bottom so far"),
        et_l=Obs("float", "L", "water transpired so far"),
        wicked_l=Obs("float", "L", "water wicked back from the saucer so far"),
        in_saucer=Obs("bool", "", "the pot stands in its saucer"),
        waterlogged_h=Obs("float", "h", "hours sitting in water"),
        rot_risk=Obs("bool", "", "in water too long: root-rot risk"),
    )

    def setup(self, info):
        out = super().setup(info)
        p = self.p
        self.s.update(
            moisture=p["volume_l"] / p["fc_l"],
            soil="",
            droop=float(p["droop0"]),
            wilted=p["droop0"] > 0.66,
            needs_water=False,
            drained_l=0.0,
            et_l=0.0,
            wicked_l=0.0,
            in_saucer=False,
            waterlogged_h=0.0,
            rot_risk=False,
        )
        self._state(p["volume_l"])
        return out

    def _state(self, V):
        p, s = self.p, self.s
        m = V / p["fc_l"]
        s["moisture"] = round(m, 4)
        s["soil"] = SOIL[0] if m < 0.35 else (SOIL[1] if m < 0.85 else (SOIL[2] if m <= 1.06 else SOIL[3]))
        s["needs_water"] = m < p["needs"]
        s["wilted"] = s["droop"] > 0.66
        return m

    def step(self, inp, dt):
        out = super().step(inp, dt)
        p, s, lq = self.p, self.s, self.f["liquid"]
        pos, R = inp["opening"]
        tilt = math.degrees(math.acos(_clip(float(R[2, 2]), -1.0, 1.0)))
        if tilt < p["hold_tilt_deg"]:
            lq.set_pose(
                self.name, pos, np.array([0.0, 0.0, 1.0])
            )  # the soil holds the water: as if upright, nothing pours
        rdt = dt * p["speed"]
        V = lq.volume(self.name)
        # excess water drains from the bottom
        if V > p["fc_l"] + 1e-6:
            q = (V - p["fc_l"]) * (1.0 - math.exp(-dt / p["drain_tau"]))
            if q > 1e-7:
                got = lq.remove(self.name, q)
                dp = inp["drain"][0]
                lq.stream(
                    [float(dp[0]), float(dp[1]), float(dp[2]) + p["drain_lift"]],
                    got,
                    lq.temp(self.name),
                    source=self.name,
                )  # released above the saucer's rim so it catches it
                s["drained_l"] += got
                V -= got
        # transpiration
        if V > 1e-6:
            q = p["et_l_day"] / 86400.0 * rdt * _clip(V / p["fc_l"] / 0.5)
            got = lq.remove(self.name, min(q, V))
            s["et_l"] += got
            V -= got
        # standing in the saucer: the saucer's water wicks back through the bottom
        in_saucer = False
        sau = p["saucer"]
        if sau and "saucer_opening" in inp:
            so = inp["saucer_opening"][0]
            dp = inp["drain"][0]
            in_saucer = float(np.hypot(dp[0] - so[0], dp[1] - so[1])) < 0.03 and -0.04 < float(dp[2] - so[2]) < 0.01
            if in_saucer and V < p["fc_l"]:
                sv = lq.volume(sau)
                if sv > 1e-6:
                    q = min(sv, p["wick_lph"] / 3600.0 * rdt, p["fc_l"] - V)
                    got = lq.remove(sau, q)
                    lq.add(self.name, got, lq.temp(sau))
                    s["wicked_l"] += got
                    V += got
        s["in_saucer"] = in_saucer
        m = V / p["fc_l"]
        # sitting in water
        soggy = m > 1.1 or (in_saucer and sau and lq.volume(sau) > 0.02 and m > 0.9)
        if soggy:
            s["waterlogged_h"] += rdt / 3600.0
        if p["rot_h"] > 0 and s["waterlogged_h"] >= p["rot_h"]:
            s["rot_risk"] = True
        # leaves
        d = s["droop"]
        if m < p["wilt"]:
            d = min(1.0, d + rdt / (p["droop_h"] * 3600.0))
        elif m >= 0.5:
            d = max(0.0, d - rdt / (p["recover_h"] * 3600.0))
        s["droop"] = round(d, 5)
        self._state(V)
        s.update(volume_l=V, fill_frac=V / p["capacity_l"])
        out.update(leaves_ok=d < 1 / 3, leaves_droop=1 / 3 <= d < 2 / 3, leaves_wilt=d >= 2 / 3, soil_wet=m > 0.55)
        return out


# ====================================================================== capped pouring bottle
@register
class CappedSpout(SpoutVessel):
    """A pouring bottle with a cap (laundry liquid): pours over the mouth's front lip like SpoutVessel, but nothing comes out with
    the cap on (SpoutVessel's spout pours even with a lid; here the mouth is the outlet). Starts filled with `kind`."""

    params = dict(
        SpoutVessel.params, kind=("water", "", "liquid kind at the start (laundry liquid: detergent, density 1030)")
    )

    def setup(self, info):
        out = super().setup(info)
        if self.p["volume_l"] > 0:
            self.f["liquid"].set_contents(self.name, {self.p["kind"]: 1.0})
            self._mix()
        return out

    def step(self, inp, dt):
        if not self._closed(inp):
            return super().step(inp, dt)
        out = LiquidContainer.step(self, inp, dt)
        s = self.s
        c = self.f["liquid"].s["c"][self.name]
        s.update(
            spout_pouring=False,
            spout_into="",
            rim_out_l=c["out_l"],
            poured_out_l=c["out_l"] + s["spout_out_l"],
            head_mm=0.0,
        )
        out["stream"] = False
        return out


# ====================================================================== binding helpers (defaults: the published names)
WASHER = dict(
    box_x=((-0.276, -0.212, "main"), (-0.209, -0.176, "soft"), (-0.173, -0.128, "pre")),
    box_y=(-0.262, -0.12),
    dr_z=(0.734, 0.816),
    box_z0=0.74,
    drum_r=0.236,
    drum_y=(-0.165, 0.175),
)
LAUNDRY = dict(
    towel=dict(kg=0.44, absorb=2.4),
    shirt=dict(kg=0.18, absorb=2.0),
    socks=dict(kg=0.06, absorb=1.8),
    bag=dict(kg=1.0, absorb=2.0, body="bag"),
)  # laundry_bag_mesh: a zipped mesh bag of clothes, moved and washed whole
LAUNDRY_ASSET = dict(
    towel="laundry_heap_towel", shirt="laundry_heap_shirt", socks="laundry_heap_socks", bag="laundry_bag_mesh"
)


def _lbody(kind):
    return LAUNDRY[kind].get("body", "cloth")


TAP_RATE = 0.15
CAN = dict(cap=3.0, r_eq=0.07, h_eq=0.198)
DETERGENT = dict(cap=2.0, r_eq=0.056, h_eq=0.205, cap_r=0.0255, cap_eq_h=0.049)
PLANTS = {
    "pothos": dict(
        species="golden pothos",
        sat_l=1.726,
        fc_l=1.13,
        et_l_day=0.16,
        wilt=0.3,
        droop_h=6.0,
        recover_h=1.5,
        rot_h=0.0,
        needs=0.45,
        soil_r_top=0.09344444444444444,
        soil_h=0.14600000000000002,
        saucer="medium",
    ),
    "clivia": dict(
        species="clivia",
        sat_l=2.384,
        fc_l=1.376,
        et_l_day=0.09,
        wilt=0.18,
        droop_h=24.0,
        recover_h=6.0,
        rot_h=72.0,
        needs=0.30,
        soil_r_top=0.10683333333333334,
        soil_h=0.17300000000000001,
        saucer="large",
    ),
    "snake": dict(
        species="snake plant",
        sat_l=0.908,
        fc_l=0.524,
        et_l_day=0.035,
        wilt=0.08,
        droop_h=96.0,
        recover_h=24.0,
        rot_h=48.0,
        needs=0.15,
        soil_r_top=0.07889411764705881,
        soil_h=0.13600000000000004,
        saucer="small",
    ),
}
SAUCERS = dict(
    small=dict(capacity_l=0.343, radius=0.081, height=0.0177),
    medium=dict(capacity_l=0.476, radius=0.09, height=0.0197),
    large=dict(capacity_l=0.849, radius=0.111, height=0.0229),
)


# Asset name maps for bindings_washer / bindings_laundry / washer_equality: role -> the asset's joint, frame, target or body name.
NAMES_FX = dict(
    knob="knob",
    btn_power="btn_power",
    btn_start="btn_start",
    btn_temp="btn_temp",
    btn_spin="btn_spin",
    door="door",
    bolt="bolt",
    drawer="drawer",
    drum="drum",
    drain_out="drain_out",
    drawer_mouth="drawer_mouth",
    display="display",
    run="run",
    lock="lock",
    water="water",
    suds="suds",
    box_main="box_main",
    box_soft="box_soft",
    box_pre="box_pre",
    drum_c="drum_c",
    drum_body="drum",
)
NAMES_S03 = dict(
    NAMES_FX,
    btn_power="power",
    btn_start="start",
    btn_temp="temp",
    btn_spin="spin",
    run="run_led",
    drum_c="drum_centre",
)
# S03's washer_front_load (kit-b appliances.py): drawer compartments, drawer and drum geometry in the asset frame
WASHER_S03 = dict(
    box_x=((-0.282, -0.169, "main"), (-0.167, -0.126, "pre"), (-0.124, -0.095, "soft")),
    box_y=(-0.2415, 0.1455),
    dr_z=(0.725, 0.823),
    box_z0=0.727,
    drum_r=0.235,
    drum_y=(-0.1415, 0.2105),
)
ASSETS = {"washing_machine_drum_8kg": (NAMES_FX, WASHER), "washer_front_load": (NAMES_S03, WASHER_S03)}


def _asset(P, names, geom):
    base = next((v for k, v in ASSETS.items() if P == k or P.endswith(k) or P.startswith(k)), (NAMES_FX, WASHER))
    return dict(base[0], **(names or {})), (geom or base[1])


def bindings_washer(
    P="washing_machine_drum_8kg",
    tap="tap_balcony_hose",
    name="washer",
    laundry=None,
    speed=1.0,
    program0=0,
    names=None,
    geom=None,
    rigid=True,
    **kw,
):
    """Washer: <name>_knob (StopDetent), four keys (SpringReturnButton), the drawer's three compartments (LiquidContainer, covered
    while the drawer is in), <name> (FrontWasher); with laundry = {item prefix: 'towel' | 'shirt' | 'socks'} also <name>_load
    (LaundryLoad). tap=None: no tap (always water). The scene's fields need liquid.
    P is the washer's prefix in the scene; names / geom default to the asset's maps (NAMES_FX + WASHER for washing_machine_drum_8kg,
    NAMES_S03 + WASHER_S03 for washer_front_load) and override single entries. rigid=True (default): the laundry is welded to the drum
    while the door is locked (add washer_equality(P, laundry) to the scene's equality constraints)."""
    N, W = _asset(P, names, geom)
    j = lambda role: f"{P}_{N[role]}"
    b = [
        dict(
            name=f"{name}_knob",
            type="StopDetent",
            bind=dict(joint=j("knob"), spring=j("knob"), damping=j("knob")),
            params=dict(stops=[math.radians(30 * i) for i in range(12)], labels=list(PROGRAM_NAMES), torque=0.06),
        )
    ]
    for key in ("power", "start", "temp", "spin"):
        b.append(
            dict(
                name=f"{name}_{key}",
                type="SpringReturnButton",
                bind=dict(joint=j(f"btn_{key}"), spring=j(f"btn_{key}"), damping=j(f"btn_{key}")),
                params=dict(force=4.0, preload=0.5, press_frac=0.6, release_frac=0.3),
            )
        )
    boxes = {}
    for xa, xb, key in W["box_x"]:
        bn = f"{name}_box_{key}"
        boxes[key] = bn
        w, d = xb - xa, W["box_y"][1] - W["box_y"][0]
        h = W["dr_z"][1] - 0.010 - W["box_z0"]
        cap = round(w * d * h * 1e3 * 0.8, 3)
        r_eq = math.sqrt(w * d / math.pi)
        b.append(
            dict(
                name=bn,
                type="LiquidContainer",
                bind=dict(opening=j(f"box_{key}"), lid=j("drawer")),
                params=dict(
                    capacity_l=cap,
                    radius=round(r_eq, 4),
                    height=round(max(h, cap * 1e-3 / (math.pi * r_eq**2) + 1e-4), 4),
                    lid_tol=0.10,
                    q_max=0.05,
                    c_dry=40.0,
                ),
            )
        )
    bind = dict(
        power_btn=f"{name}_power.press_count",
        start_btn=f"{name}_start.press_count",
        temp_btn=f"{name}_temp.press_count",
        spin_btn=f"{name}_spin.press_count",
        program=f"{name}_knob.index",
        door=j("door"),
        bolt=j("bolt"),
        drawer=j("drawer"),
        drum=j("drum"),
        drain_out=j("drain_out"),
        drawer_mouth=j("drawer_mouth"),
        bolt_spring=j("bolt"),
        motor=j("drum"),
        display=j("display"),
        run=j("run"),
        lock=j("lock"),
        water=j("water"),
        suds=j("suds"),
    )
    if rigid:
        bind["drum_pos"] = j("drum")
    if tap:
        bind["supply"] = f"{tap}_valve_washer"
    b.append(
        dict(
            name=name,
            type="FrontWasher",
            bind=bind,
            params=dict(dict(boxes=boxes, speed=speed, program0=program0), **kw),
        )
    )
    if laundry:
        b.append(bindings_laundry(laundry, washer=name, P=P, speed=speed, names=names, geom=geom, rigid=rigid))
    return b


def bindings_laundry(
    items,
    washer="washer",
    P="washing_machine_drum_8kg",
    name=None,
    speed=1.0,
    dirty=None,
    wet0=None,
    names=None,
    geom=None,
    rigid=True,
    **kw,
):
    """A batch of laundry: items = {item prefix: 'towel' | 'shirt' | 'socks' | 'bag'} (laundry_heap_<kind>, or laundry_bag_mesh for
    'bag': the mesh laundry bag, loaded, washed and unloaded whole); the item names are the prefixes.
    rigid=True: hold / capture bound to washer_equality(P, items, washer)'s welds and holding to the washer's observable."""
    N, W = _asset(P, names, geom)
    nm = list(items)
    body = [f"{k}_{_lbody(v)}" for k, v in items.items()]
    bind = dict(
        items=body,
        drum=f"{P}_{N['drum_c']}",
        water=f"{washer}.water_l",
        washing=f"{washer}.washing",
        conc=f"{washer}.conc_ml_l",
        spin=f"{washer}.spin_rpm",
        phase=f"{washer}.phase",
        mass=body,
        wet_vis=[f"{k}_wet" for k in nm],
        dry_vis=[f"{k}_dry" for k in nm],
        dirt_vis=[f"{k}_dirt" for k in nm],
    )
    if rigid:
        bind.update(
            holding=f"{washer}.holding",
            hold=[f"{washer}_hold_{k}" for k in nm],
            capture=[f"{washer}_hold_{k}" for k in nm],
        )
    return dict(
        name=name or f"{washer}_load",
        type="LaundryLoad",
        bind=bind,
        params=dict(
            dict(
                names=nm,
                dry_kg=[LAUNDRY[v]["kg"] for v in items.values()],
                absorb=[LAUNDRY[v]["absorb"] for v in items.values()],
                dirty=list(dirty) if dirty is not None else [True] * len(nm),
                wet0=list(wet0) if wet0 is not None else [0.0] * len(nm),
                drum_r=W["drum_r"],
                drum_half=(W["drum_y"][1] - W["drum_y"][0]) / 2,
                speed=speed,
            ),
            **kw,
        ),
    )


def washer_equality(P, items, washer="washer", names=None, solref=None):
    """MJCF equality block for rigid laundry: one inactive weld per laundry item, drum body <-> item body, named <washer>_hold_<item>
    (LaundryLoad captures the pose and switches it on while the washer holds). items: {prefix: kind} as for bindings_laundry (a plain
    list of prefixes means laundry heaps, body 'cloth')."""
    N, _ = _asset(P, names, None)
    kinds = items if isinstance(items, dict) else {k: "towel" for k in items}
    return "".join(
        f'<weld name="{washer}_hold_{k}" body1="{P}_{N["drum_body"]}" body2="{k}_{_lbody(v)}" active="false"{f' solref="{solref}"' if solref else ""} '
        'solimp="0.99 0.999 0.001 0.5 2"/>'
        for k, v in kinds.items()
    )


def bindings_tap(P="tap_balcony_hose", name="tap"):
    """Balcony tap: <name> (Faucet, the right-hand spout). The left-hand washer branch is read by FrontWasher's supply."""
    return [
        dict(
            name=name,
            type="Faucet",
            bind=dict(outlet=f"{P}_outlet", valve=f"{P}_valve_spout", stream=f"{P}_stream"),
            params=dict(max_rate_lps=TAP_RATE, open_frac=0.08, temp_c=15.0),
        )
    ]


def bindings_can(P="watering_can_plastic_3l", name="can", volume_l=0.0):
    """Watering can: <name> (SpoutVessel)."""
    return [
        dict(
            name=name,
            type="SpoutVessel",
            bind=dict(opening=f"{P}_opening", spout=f"{P}_spout_tip", root=f"{P}_spout_root", stream=f"{P}_stream"),
            params=dict(
                capacity_l=CAN["cap"],
                radius=CAN["r_eq"],
                height=CAN["h_eq"],
                volume_l=volume_l,
                temp_c=15.0,
                c_dry=200.0,
                q_max=0.15,
                spout_bore=0.0055,
                spout_q_max=0.06,
            ),
        )
    ]


def bindings_detergent(
    P="laundry_liquid_bottle_lavender", L="dosing_cap_laundry_liquid", name="detergent", volume_l=1.6
):
    """Laundry liquid: <name>_cap (SeatedLid), <name> (CappedSpout pouring detergent), <name>_cup (LiquidContainer: the cap turned
    over as a dosing cup). Starts filled with detergent."""
    D = DETERGENT
    return [
        dict(
            name=f"{name}_cap",
            type="SeatedLid",
            bind=dict(lid=f"{L}_seat", seat=f"{P}_neck"),
            params=dict(tol=0.004, tol_deg=8.0),
        ),
        dict(
            name=name,
            type="CappedSpout",
            bind=dict(
                opening=f"{P}_opening",
                spout=f"{P}_spout_tip",
                root=f"{P}_spout_root",
                stream=f"{P}_stream",
                closed=f"{name}_cap.seated",
            ),
            params=dict(
                capacity_l=D["cap"],
                radius=D["r_eq"],
                height=D["h_eq"],
                volume_l=volume_l,
                c_dry=200.0,
                q_max=0.05,
                spout_bore=0.008,
                spout_q_max=0.04,
                kind="detergent",
            ),
        ),
        dict(
            name=f"{name}_cup",
            type="LiquidContainer",
            bind=dict(opening=f"{L}_cup"),
            params=dict(capacity_l=0.095, radius=D["cap_r"], height=D["cap_eq_h"], q_max=0.05, c_dry=20.0),
        ),
    ]


def bindings_plant(key, P=None, S=None, name=None, moisture=0.8, speed=1.0, saucer_l=0.0, droop0=0.0, **kw):
    """One potted plant (key: pothos, clivia, snake): <name> (PottedPlant, the soil); with S (the saucer's prefix) also
    <name>_saucer (LiquidContainer). moisture: soil moisture at the start (fraction of field capacity)."""
    P = P or f"plant_{key}_potted"
    name = name or key
    meta = PLANTS[key]
    b = []
    sau = ""
    if S:
        sm = SAUCERS[meta["saucer"]]
        sau = f"{name}_saucer"
        b.append(
            dict(
                name=sau,
                type="LiquidContainer",
                bind=dict(opening=f"{S}_opening"),
                params=dict(
                    capacity_l=sm["capacity_l"],
                    radius=sm["radius"],
                    height=sm["height"],
                    volume_l=saucer_l,
                    q_max=0.10,
                    c_dry=30.0,
                ),
            )
        )
    r = meta["soil_r_top"] - 0.004
    cap = meta["sat_l"]
    h = max(meta["soil_h"], cap * 1e-3 / (math.pi * r * r) + 1e-4)
    bind = dict(
        opening=f"{P}_soil",
        drain=f"{P}_drain",
        leaves_ok=f"{P}_leaves_ok",
        leaves_droop=f"{P}_leaves_droop",
        leaves_wilt=f"{P}_leaves_wilt",
        soil_wet=f"{P}_soil_wet",
    )
    if S:
        bind["saucer_opening"] = f"{S}_opening"
    pr = dict(
        capacity_l=cap,
        radius=round(r, 4),
        height=round(h, 4),
        volume_l=round(moisture * meta["fc_l"], 4),
        temp_c=18.0,
        c_dry=1500.0,
        q_max=0.10,
        species=meta["species"],
        fc_l=meta["fc_l"],
        et_l_day=meta["et_l_day"],
        wilt=meta["wilt"],
        needs=meta["needs"],
        droop_h=meta["droop_h"],
        recover_h=meta["recover_h"],
        rot_h=meta["rot_h"],
        saucer=sau,
        speed=speed,
        droop0=droop0,
    )
    pr.update(kw)
    b.append(dict(name=name, type="PottedPlant", bind=bind, params=pr))
    return b

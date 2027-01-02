"""Load-bearing aids: suction grab bar, bed safety rail.

What is real physics and what is computed:
    SuctionCup    real: suction is a normal force on the cup lip's contact points (a MuJoCo adhesion actuator); what load it takes once
                  sealed, and which way it slides or peels first, is contact and friction; the lever is a real joint. Computed: the
                  vacuum. Whether the cup lies on a surface when the lever is pressed home, and what surface (smooth tile, over a grout
                  line, rough), sets how much vacuum it draws and how fast it leaks; a lip pulled off or slid away loses it at once; the
                  indicator follows the vacuum; the lever's over-centre feel (a bistable spring).
    GrabBarState  computed: the two cups' states combined into "the bar holds", plus mounting height and orientation.
    RailLatch     real: the rail turning, the lock pin entering the index plate's holes, the pull knob's spring. Computed: state only
                  (locked, lowered, how fast it fell).
"""

import math

from robocare.behaviors import devices  # noqa: F401  PinLatch
from robocare.behaviors.core import Behavior, BindingError, In, Obs, Out, need_stable, register

SURFACE_KINDS = (
    dict(  # surface kind -> (vacuum fraction drawn when the lever is pressed home, leak time constant s; 0 = no leak)
        tile=(1.0, 0.0),  # glazed tile face: full vacuum, no leak
        glass=(1.0, 0.0),  # glass, mirror, acrylic bath rim
        matte=(0.85, 90.0),  # matte / lightly textured tile: seals, indicator green, leaks to red in a minute or two
        grout=(0.55, 5.0),  # lip over a grout line: not enough vacuum (indicator stays red), leaks out in seconds
        edge=(0.30, 1.0),  # part of the lip over the edge of the surface
        rough=(0.12, 0.4),  # emulsion paint, concrete, wood grain: practically does not hold
    )
)


@register
class SuctionCup(Behavior):
    """Suction cup with a flip lever (one end of a suction grab bar, suction hooks and shelves). The suction force is an adhesion
    actuator (along the contact normal at the lip's contact points; how much it holds is contact and friction); this handles only
    the vacuum (0-1):
      - the moment the lever is pressed home from up, if the cup lies on a registered surface (within contact_tol, tilted less than
        tilt_tol_deg), it draws v0 for that surface kind; pressing the lever first and then the cup onto the wall does not hold.
      - surface kinds: each registered surface has a kind; tiled surfaces also give the tile size and grout width; the seal (radius
        r_seal) over a grout line is `grout`, over the edge of the surface `edge`. Unregistered surfaces never hold.
      - afterwards it leaks with that kind's time constant; the lever lifted, the lip pulled off by more than lift_tol, tilted past
        peel_tol_deg, or slid from where it was pressed by more than slip_tol loses it at once (lift the lever and press again).
      - suction = f_full x vacuum, written to the actuator; the indicator goes to green at vacuum >= green_frac, else back to red;
        the lever's bistable spring (heavier when pressed against a surface)."""

    every_s = 0.0
    watch = ("lever", "cup", "surfaces")

    def _active(self):
        # A sealed cup can creep or leak with no pose change.
        return self.s["vacuum"] > 0.0

    contract = (
        "Lever hinge (0 = pressed home, the other end of the travel = up); frame at the centre of the cup face (z out of the cup); an "
        "adhesion actuator (control = suction force, N); surface frames (origin on the surface, z its outward normal, x and y along "
        "the grout lines), each with half, kind, tile, grout in params.surface_specs. Optional: indicator slide joint, lever spring."
    )
    inputs = dict(
        lever=In("joint_pos", "lever hinge"),
        cup=In("frame_pose", "frame at the centre of the cup face (z out of the cup)"),
        surfaces=In("frame_pose", "surfaces it can hold on: {name: frame}", many=True, required=False),
        t=In("time"),
    )
    outputs = dict(
        suction=Out("actuator_target", "suction force (N); bind this cup's adhesion actuator"),
        flag=Out("joint_spring", "indicator spring; bind the indicator joint", required=False),
        lever_spring=Out("joint_spring", "the lever's bistable spring; bind the lever joint", required=False),
    )
    params = dict(
        f_full=(250.0, "N", "suction at full vacuum (80 mm cup, 50 cm2 effective x 50 kPa; estimate)"),
        r_seal=(0.045, "m", "outer radius of the seal"),
        surface_specs=(
            {},
            "",
            "{surface: dict(half=[x half width, y half width], kind='tile'|'glass'|'matte'|'rough', tile=[tile width, tile height] or none, grout=joint width, tile_origin=[x, y] where a vertical and a horizontal joint cross)}",
        ),
        kinds=(None, "", "overrides of SURFACE_KINDS: {kind: [vacuum drawn, leak time constant s]}"),
        contact_tol=(0.0015, "m", "cup face this close to the surface is on it"),
        sink_tol=(
            0.004,
            "m",
            "lip sunk into the surface by up to this still counts as on it (with soft contact 250 N of suction presses the lip in 1-2 mm)",
        ),
        tilt_tol_deg=(2.5, "deg", "largest tilt of the cup to the surface when pressed home"),
        lift_tol=(0.0025, "m", "once sealed, lip centre farther than this from the surface is pulled off"),
        peel_tol_deg=(3.0, "deg", "once sealed, tilted past this is peeled"),
        slip_tol=(0.004, "m", "once sealed, slid farther than this along the surface loses the vacuum"),
        down_deg=(12.0, "deg", "lever below this angle is pressed home"),
        up_deg=(35.0, "deg", "above this is up (re-armed)"),
        green_frac=(0.75, "", "vacuum at or above this turns the indicator green"),
        lever_peak=(1.1, "N m", "torque over the lever's centre against a surface"),
        lever_peak_free=(0.45, "N m", "the same in the air"),
        flag_travel=(0.005, "m", "indicator travel from red to green"),
        flag_k=(40.0, "N/m", "indicator spring stiffness"),
        creep_rate=(0.0003, "m/s", "creep along the surface slower than this is not a slip"),
        min_vacuum=(0.01, "", "vacuum below this counts as zero"),
    )
    observables = dict(
        vacuum=Obs("float", "", "vacuum 0-1"),
        hold_n=Obs("float", "N", "suction now"),
        sealed=Obs("bool", "", "sealed (enough vacuum, indicator green)"),
        indicator=Obs("str", "", "indicator window: green / red"),
        lever_down=Obs("bool", "", "lever pressed home"),
        on_surface=Obs("bool", "", "cup on a registered surface"),
        surface=Obs("str", "", "name of the surface it is on ('' when none)"),
        surface_kind=Obs("str", "", "kind of the spot it is on: tile/glass/matte/grout/edge/rough/none"),
        surface_ok=Obs("bool", "", "the spot is a smooth surface that does not leak"),
        slip_mm=Obs("float", "mm", "slide along the surface since sealing"),
        seal_count=Obs("int", "", "times pressed home with vacuum drawn"),
        fail_count=Obs("int", "", "times it let go once sealed (not counting the lever lifted on purpose)"),
        last_fail=Obs("str", "", "why it last let go: lifted / peeled / slipped / leaked, '' when never"),
    )

    def setup(self, info):
        p = self.p
        self.kinds = dict(SURFACE_KINDS)
        for k, v in (p["kinds"] or {}).items():
            self.kinds[k] = (float(v[0]), float(v[1]))
        names = list(info["surfaces"]) if "surfaces" in info else []
        if names and not isinstance(info["surfaces"], dict):
            raise BindingError(f"behaviour {self.name} (SuctionCup): surfaces must be bound as a dict {{name: frame}}")
        for n in names:
            sp = p["surface_specs"].get(n)
            if not sp or "half" not in sp:
                raise BindingError(
                    f"behaviour {self.name} (SuctionCup): surface {n!r} has no half (half width and height) in params.surface_specs"
                )
            if sp.get("kind", "tile") not in self.kinds:
                raise BindingError(
                    f"behaviour {self.name} (SuctionCup): surface {n!r} has unknown kind={sp.get('kind')!r}; known: {sorted(self.kinds)}"
                )
        lo, hi = info["lever"]["range"]
        self.mid = (lo + hi) / 2
        self.lo, self.hi = lo, hi
        out = {}
        if "lever_spring" in self._bind:
            need_stable(
                f"behaviour {self.name} (SuctionCup)", info["lever"], p["lever_peak"] / (self.mid - lo), info["dt"]
            )
        down = info["lever"]["pos"] < math.radians(p["down_deg"])
        self.s.update(
            vacuum=0.0,
            hold_n=0.0,
            sealed=False,
            indicator="red",
            lever_down=down,
            on_surface=False,
            surface="",
            surface_kind="none",
            surface_ok=False,
            slip_mm=0.0,
            seal_count=0,
            fail_count=0,
            last_fail="",
            _p0=None,
            _tau=0.0,
            _armed=not down,
            _side=info["lever"]["pos"] < self.mid,
            _lk=-1.0,
        )
        if "lever_spring" in self._bind:
            out["lever_spring"] = self._lever(self.s["_side"], False)
        if "flag" in self._bind:
            out["flag"] = (p["flag_k"], -0.001)
        out["suction"] = 0.0
        return out

    def _lever(self, down_side, on):
        pk = self.p["lever_peak"] if on else self.p["lever_peak_free"]
        self.s["_lk"] = pk
        return (pk / (self.mid - self.lo), self.lo if down_side else self.hi)

    def _where(self, inp):
        """Which surface the cup is on: (name, kind, (u, v) on the surface, distance from it, tilt); None when on none."""
        p = self.p
        cp, cR = inp["cup"]
        best = None
        for n, (sp_, sR) in (inp.get("surfaces") or {}).items():
            spec = p["surface_specs"][n]
            rel = sR.T @ (cp - sp_)
            hx, hy = spec["half"]
            if abs(rel[0]) > hx + p["r_seal"] or abs(rel[1]) > hy + p["r_seal"] or abs(rel[2]) > 0.03:
                continue
            tilt = math.degrees(math.acos(max(-1.0, min(1.0, float(-(cR[:, 2] @ sR[:, 2]))))))
            if best is None or abs(rel[2]) < abs(best[3]):
                kind = spec.get("kind", "tile")
                r = p["r_seal"]
                if abs(rel[0]) > hx - r or abs(rel[1]) > hy - r:
                    kind = "edge"
                elif spec.get("tile") and kind != "rough":
                    g = spec.get("grout", 0.003) / 2
                    o = spec.get("tile_origin", (-hx, -hy))
                    for c, o_, pitch in ((rel[0], o[0], spec["tile"][0]), (rel[1], o[1], spec["tile"][1])):
                        dline = abs((c - o_ + pitch / 2) % pitch - pitch / 2)
                        if dline < r + g:
                            kind = "grout"
                best = (n, kind, (float(rel[0]), float(rel[1])), float(rel[2]), tilt)
        return best

    def step(self, inp, dt):
        s, p = self.s, self.p
        q = inp["lever"]
        down = q < math.radians(p["down_deg"])
        if q > math.radians(p["up_deg"]):
            s["_armed"] = True
        w = self._where(inp)
        on = w is not None and -p["sink_tol"] < w[3] < p["contact_tol"] and w[4] < p["tilt_tol_deg"]
        out = {}
        v = s["vacuum"]
        if v > 0.0:  # sealed: pulled off, peeled, slid? then the leak
            fail = ""
            if not down:
                v = 0.0  # lever lifted on purpose: released, not a failure
            elif w is None or w[3] > p["lift_tol"]:
                fail = "lifted"
            elif w[4] > p["peel_tol_deg"]:
                fail = "peeled"
            else:
                du, dv = w[2][0] - s["_p0"][0], w[2][1] - s["_p0"][1]
                dist = math.hypot(du, dv)
                if (
                    dist > 1e-9
                ):  # the reference follows at creep_rate: creep of tenths of a mm per second under load is not a slip (soft friction constraints creep, so do real cups)
                    f = min(1.0, p["creep_rate"] * dt / dist)
                    s["_p0"] = (s["_p0"][0] + du * f, s["_p0"][1] + dv * f)
                s["slip_mm"] = 1000.0 * dist
                if s["slip_mm"] > 1000.0 * p["slip_tol"]:
                    fail = "slipped"
                elif s["_tau"] > 0.0:
                    v *= math.exp(-dt / s["_tau"])
                    if v < p["min_vacuum"]:
                        fail = "leaked"
            if fail:
                v = 0.0
                s["fail_count"] += 1
                s["last_fail"] = fail
        elif down and s["_armed"] and on:  # lever just pressed home with the cup on a surface: draw the vacuum
            v0, tau = self.kinds[w[1]]
            v, s["_tau"], s["_p0"], s["slip_mm"] = v0, tau, w[2], 0.0
            s["seal_count"] += 1
        if down:
            s["_armed"] = False  # pressed home (held or not): lift it again before it can draw again
        sealed = v >= p["green_frac"]
        if v != s["vacuum"]:
            out["suction"] = p["f_full"] * v
        if sealed != s["sealed"] and "flag" in self._bind:
            out["flag"] = (p["flag_k"], p["flag_travel"] + 0.001 if sealed else -0.001)
        if "lever_spring" in self._bind:
            side = q < self.mid
            pk = p["lever_peak"] if (on or v > 0.0) else p["lever_peak_free"]
            if side != s["_side"] or pk != s["_lk"]:
                s["_side"] = side
                out["lever_spring"] = self._lever(side, on or v > 0.0)
        kind = w[1] if on or (w is not None and v > 0.0) else "none"
        s.update(
            vacuum=v,
            hold_n=p["f_full"] * v,
            sealed=sealed,
            indicator="green" if sealed else "red",
            lever_down=down,
            on_surface=on,
            surface=w[0] if (w and kind != "none") else "",
            surface_kind=kind,
            surface_ok=kind != "none" and self.kinds[kind][0] >= p["green_frac"] and self.kinds[kind][1] == 0.0,
        )
        return out or None


@register
class GrabBarState(Behavior):
    """A grab bar with a suction cup at each end: the two SuctionCup states combined, plus mounting height and bar orientation."""

    every_s = 0.01
    contract = "Two SuctionCup behaviours (their sealed, surface_ok, vacuum); grip frame (x along the bar)."
    inputs = dict(
        sealed=In("observable", "the two cups' sealed: [left, right]", many=True),
        ok=In("observable", "the two cups' surface_ok: [left, right]", many=True),
        hold=In("observable", "the two cups' hold_n: [left, right]", many=True),
        grip=In("frame_pose", "frame at the middle of the bar (x along the bar)"),
        t=In("time"),
    )
    params = dict(
        height_range=((0.8, 1.0), "m", "suitable mounting height (middle of the bar above the floor)"),
    )
    observables = dict(
        left_sealed=Obs("bool", "", "left cup sealed"),
        right_sealed=Obs("bool", "", "right cup sealed"),
        holding=Obs("bool", "", "both ends sealed: safe to hold"),
        surface_ok=Obs("bool", "", "both cups on smooth surfaces that do not leak"),
        hold_n=Obs("float", "N", "sum of the two cups' suction"),
        height_m=Obs("float", "m", "height of the middle of the bar"),
        height_ok=Obs("bool", "", "height within the suitable range"),
        bar_tilt_deg=Obs("float", "deg", "bar angle to the horizontal (0 horizontal, 90 vertical)"),
        drop_count=Obs("int", "", "times it went from both sealed to not"),
    )

    def setup(self, info):
        self.s.update(
            left_sealed=False,
            right_sealed=False,
            holding=False,
            surface_ok=False,
            hold_n=0.0,
            height_m=float(info["grip"]["pos"][2]),
            height_ok=False,
            bar_tilt_deg=0.0,
            drop_count=0,
        )

    def step(self, inp, dt):
        s = self.s
        a, b = bool(inp["sealed"][0]), bool(inp["sealed"][1])
        gp, gR = inp["grip"]
        hold = a and b
        if s["holding"] and not hold:
            s["drop_count"] += 1
        lo, hi = self.p["height_range"]
        s.update(
            left_sealed=a,
            right_sealed=b,
            holding=hold,
            surface_ok=all(inp["ok"]),
            hold_n=float(sum(inp["hold"])),
            height_m=float(gp[2]),
            height_ok=lo <= gp[2] <= hi,
            bar_tilt_deg=math.degrees(math.asin(max(-1.0, min(1.0, abs(float(gR[2, 0])))))),
        )


@register
class RailLatch(Behavior):
    """Flip rail released by a pull knob and self-locking when raised (bed safety rail, commode armrest). Pin in hole is real contact;
    this only reads the state and records the drop speed."""

    every_s = 0.004
    contract = "Rail hinge (0 = upright locked); lock pin / pull knob slide joint (0 = pin in its hole, towards the other end = pulled)."
    inputs = dict(
        rail=In("joint_pos", "rail hinge"),
        rail_vel=In("joint_vel", "rail hinge (the same)"),
        pin=In("joint_pos", "lock pin joint"),
        t=In("time"),
    )
    params = dict(
        lock_tol_deg=(
            3.0,
            "deg",
            "within this of upright with the pin in its hole is locked (a 250 N side load deflects the rail about 2 deg)",
        ),
        down_deg=(
            160.0,
            "deg",
            "turned past this is lowered (the hinge has dry friction; falling on its own it stops near 170 deg)",
        ),
        seated_m=(0.0015, "m", "pin displacement below this is in its hole"),
        pulled_m=(0.0068, "m", "pin pulled out more than this is released (the pin head clears the plate)"),
        tip_radius=(0.42, "m", "hinge to the top bar"),
    )
    observables = dict(
        angle_deg=Obs("float", "deg", "rail angle: 0 upright, 180 hanging at the bed side"),
        up_locked=Obs("bool", "", "upright and locked"),
        down=Obs("bool", "", "lowered"),
        release_pulled=Obs("bool", "", "pull knob pulled"),
        pin_seated=Obs("bool", "", "pin in its hole"),
        tip_speed=Obs("float", "m/s", "top bar speed now (positive lowering)"),
        peak_drop_speed=Obs("float", "m/s", "largest top-bar speed during the last lowering"),
        lock_count=Obs("int", "", "times back upright and locked"),
        release_count=Obs("int", "", "times from locked to unlocked"),
    )

    def setup(self, info):
        self.s.update(
            angle_deg=math.degrees(info["rail"]["pos"]),
            up_locked=True,
            down=False,
            release_pulled=False,
            pin_seated=True,
            tip_speed=0.0,
            peak_drop_speed=0.0,
            lock_count=0,
            release_count=0,
        )

    def step(self, inp, dt):
        s, p = self.s, self.p
        a = math.degrees(inp["rail"])
        seated = inp["pin"] < p["seated_m"]
        locked = abs(a) < p["lock_tol_deg"] and seated
        v = inp["rail_vel"] * p["tip_radius"]
        if locked and not s["up_locked"]:
            s["lock_count"] += 1
        if s["up_locked"] and not locked:
            s["release_count"] += 1
            s["peak_drop_speed"] = 0.0
        if not locked and v > s["peak_drop_speed"]:
            s["peak_drop_speed"] = v
        s.update(
            angle_deg=a,
            up_locked=locked,
            down=a > p["down_deg"],
            release_pulled=inp["pin"] > p["pulled_m"],
            pin_seated=seated,
            tip_speed=v,
        )


def bindings_suction_bar(P="grab_bar_suction", surfaces=None, surface_specs=None, name="bar", f_full=250.0):
    """Suction grab bar. surfaces: {surface: frame name}; surface_specs: {surface: dict(half, kind, tile, grout, tile_origin)} (see
    SuctionCup). The scene adds the actuators of the object's meta to the model first."""
    b = []
    for sd in "lr":
        b.append(
            dict(
                name=f"{name}_cup_{sd}",
                type="SuctionCup",
                bind=dict(
                    lever=f"{P}_lever_{sd}",
                    cup=f"{P}_cup_{sd}",
                    surfaces=dict(surfaces or {}),
                    suction=f"{P}_suck_{sd}",
                    flag=f"{P}_flag_{sd}",
                    lever_spring=f"{P}_lever_{sd}",
                ),
                params=dict(surface_specs=dict(surface_specs or {}), f_full=f_full),
            )
        )
    b.append(
        dict(
            name=name,
            type="GrabBarState",
            bind=dict(
                sealed=[f"{name}_cup_l.sealed", f"{name}_cup_r.sealed"],
                ok=[f"{name}_cup_l.surface_ok", f"{name}_cup_r.surface_ok"],
                hold=[f"{name}_cup_l.hold_n", f"{name}_cup_r.hold_n"],
                grip=f"{P}_grip",
            ),
        )
    )
    return b

"""Egg slicer and peeled egg, wall V-grip jar opener with three screw-cap jars, press-button tea jug.

    BondBreak     pre-cut pieces held together by welds, released for good when a condition is met (egg slices; reusable for
                  snapping a blister card, cracking a walnut, tearing a seal)
    PressCutter   the cutter side: cutting resistance on the blade joint while an uncut item sits in the cradle; counts cuts
    VGrip         V-shaped grip: reads the contact forces between a cap and the two edges and reports whether the cap is wedged
                  (the wedging itself is real friction, nothing is locked by script)
    BrewValve     two-level liquid behind a valve: water flows from the upper to the lower container while the valve is lifted;
                  steeping time and strength are tracked

Ported from an earlier implementation, logic unchanged; strength labels are English tokens.
Uses ThreadedCap, SealedCap and LiquidContainer from robocare.behaviors.devices.
"""

import math

import numpy as np

from robocare.behaviors.core import Behavior, BindingError, In, Obs, Out, _frac, register, travel

LABELS = ("empty", "water", "light", "medium", "strong", "too_strong")  # no liquid; below levels[0]; then one per level


def _seated(item, seat, tol, tol_deg, either_way=True):
    """item, seat: (position, 3x3 rotation). Positions within tol and z axes within tol_deg (either way up if either_way)."""
    (pi, Ri), (ps, Rs) = item, seat
    d = pi - ps
    if float(d @ d) > tol * tol:
        return False
    c = float(Ri[:, 2] @ Rs[:, 2])
    if either_way:
        c = abs(c)
    return c >= math.cos(math.radians(tol_deg))


@register
class BondBreak(Behavior):
    """Bonded pieces that come apart: `welds` are the weld constraints holding pre-cut rigid pieces together (all active at the
    start). Two kinds of condition, usable together:
    (1) position: the trigger joint passed its threshold (trigger_below / trigger_above) and, when bound, the item frame is within
        tolerance of the seat frame and `enable` is true; then every weld is released;
    (2) force: a weld in `forces` carries more than break_force for hold_s; with per_weld only that weld is released, else all.
    The release is permanent (kept in snapshots). Command `rebond` re-welds when the pieces are near their original relative
    places (scene reset); command `break` releases at once (scripts, tests). With `whole` bound, the look of the intact item (the
    skin over the uncut pieces) is hidden when it comes apart."""

    every_s = 0.0
    contract = (
        "The asset has several free rigid pieces and weld constraints holding them together (body1 the common piece, body2 "
        "each piece; bind the constraint names to welds, and the same names to forces to read their forces). The position "
        "condition needs a limited trigger joint (blade frame, press lever); optional item and seat frames (z axes aligned, "
        "either way up)."
    )
    inputs = dict(
        trigger=In("joint_pos", "trigger joint (blade frame, lever)", required=False),
        item=In("frame_pose", "frame on the item", required=False),
        seat=In("frame_pose", "frame on the seat (the item must be here)", required=False),
        enable=In("observable", "extra condition (bool)", required=False),
        forces=In("constraint_force", "welds whose force is read (same order as welds)", many=True, required=False),
        t=In("time"),
    )
    outputs = dict(
        welds=Out("equality_active", "the bonding welds (list)", many=True),
        whole=Out("visible", "look of the intact item (off when released)"),
    )
    params = dict(
        trigger_below=(None, "rad or m", "position condition when the trigger joint is below this"),
        trigger_above=(None, "rad or m", "position condition when the trigger joint is above this"),
        seat_tol=(0.004, "m", "item this close to the seat counts as seated"),
        seat_tol_deg=(12.0, "deg", "angle between item and seat z axes (either way up)"),
        break_force=(None, "N", "release above this constraint force (none: no force release)"),
        hold_s=(0.01, "s", "how long break_force must be exceeded"),
        per_weld=(False, "", "release welds one by one on force"),
        rebond_tol=(0.002, "m", "rebond tolerance of each piece to its original relative place"),
    )
    observables = dict(
        bonded=Obs("bool", "", "still whole (no weld released)"),
        broken=Obs("bool", "", "every weld released"),
        piece_count=Obs("int", "pieces", "independent rigid pieces now (1 when whole)"),
        intact=Obs("list", "", "per weld: still holding"),
        seated=Obs("bool", "", "item in the seat (always true without item/seat)"),
        break_time=Obs("float", "s", "time of the full release, -1 before"),
        cause=Obs("str", "", "position / force / command; empty before"),
        peak_force_n=Obs("float", "N", "largest weld force seen"),
        break_count=Obs("int", "", "releases so far (counts again after rebond)"),
    )

    # Position releases need an input edge. A force binding deliberately
    # falls back to full dispatch to integrate the overload without gaps.
    watch = ("trigger", "item", "seat", "enable", "forces")

    def setup(self, info):
        p = self.p
        self.n = len(info["welds"])
        if ("item" in info) != ("seat" in info):
            raise BindingError(f"behaviour {self.name} (BondBreak): bind both item and seat, or neither")
        pos_mode = p["trigger_below"] is not None or p["trigger_above"] is not None
        if pos_mode and "trigger" not in info:
            raise BindingError(f"behaviour {self.name} (BondBreak): trigger_below/trigger_above need a trigger joint")
        if p["break_force"] is not None and len(info.get("forces", ())) != self.n:
            raise BindingError(
                f"behaviour {self.name} (BondBreak): break_force needs the same {self.n} welds bound to forces"
            )
        if not pos_mode and p["break_force"] is None:
            raise BindingError(
                f"behaviour {self.name} (BondBreak): give a position condition (trigger_below/above) or break_force"
            )
        act = [bool(w["active"]) for w in info["welds"]]
        self.s.update(
            bonded=all(act),
            broken=not any(act),
            piece_count=1 + act.count(False),
            intact=act,
            seated="item" not in info,
            break_time=-1.0,
            cause="",
            peak_force_n=0.0,
            break_count=0,
            _over=[0.0] * self.n,
        )
        return dict(whole=self.s["bonded"])

    def _finish(self, t, cause):
        s = self.s
        s.update(bonded=all(s["intact"]), broken=not any(s["intact"]), piece_count=1 + s["intact"].count(False))
        if s["broken"] and s["break_time"] < 0:
            s.update(break_time=round(float(t), 4), cause=cause, break_count=s["break_count"] + 1)
        return dict(welds=list(s["intact"]), whole=s["bonded"])

    def step(self, inp, dt):
        s, p = self.s, self.p
        if "item" in inp:
            s["seated"] = _seated(inp["item"], inp["seat"], p["seat_tol"], p["seat_tol_deg"])
        if s["broken"]:
            return None
        if "trigger" in inp and s["seated"] and bool(inp.get("enable", True)):
            q = inp["trigger"]
            if (p["trigger_below"] is not None and q < p["trigger_below"]) or (
                p["trigger_above"] is not None and q > p["trigger_above"]
            ):
                s["intact"] = [False] * self.n
                return self._finish(inp["t"], "position")
        if p["break_force"] is not None:
            hit = False
            for i, f in enumerate(inp["forces"]):
                if not s["intact"][i]:
                    continue
                fn = math.sqrt(f[0] * f[0] + f[1] * f[1] + f[2] * f[2])
                if fn > s["peak_force_n"]:
                    s["peak_force_n"] = fn
                s["_over"][i] = s["_over"][i] + dt if fn > p["break_force"] else 0.0
                if s["_over"][i] >= p["hold_s"]:
                    hit = True
                    if p["per_weld"]:
                        s["intact"][i] = False
            if hit:
                if not p["per_weld"]:
                    s["intact"] = [False] * self.n
                return self._finish(inp["t"], "force")

    def command(self, verb, inp, **kw):
        s = self.s
        if verb == "break":
            if s["broken"]:
                return dict(ok=False, reason="already_broken")
            s["intact"] = [False] * self.n
            out = self._finish(inp.get("t", 0.0), "command")
        elif verb == "rebond":
            # Re-test even if the blade has remained closed throughout.
            if self._ready is not None:
                self._ready.invalidate()
            s.update(intact=[True] * self.n, break_time=-1.0, cause="", _over=[0.0] * self.n)
            out = self._finish(inp.get("t", 0.0), "")
        else:
            return super().command(verb, inp)
        for r, v in out.items():  # a command acts at once: through this behaviour's own writers
            self._writers[r](v)
        return dict(ok=True, piece_count=s["piece_count"])


@register
class PressCutter(Behavior):
    """The cutter side of a press tool (egg slicer, slicer, garlic press): while one of `items` sits in the seat under the blade
    and is not yet cut, and the blade joint is in the cutting range (resist_from down to done_at), the blade joint's dry friction
    is raised to `resist` (the cutting resistance); after the cut, or with an empty seat, it returns to its original value. The
    release itself is each item's own BondBreak. Reports what is in the seat, whether the blade is pressed home, and the counts."""

    every_s = 0.0
    contract = (
        "A limited blade joint (the closed end is fully cut); a seat frame; per cuttable item a frame and its BondBreak "
        "`broken` observable (same keys)."
    )
    inputs = dict(
        blade=In("joint_pos", "blade joint"),
        seat=In("frame_pose", "seat frame"),
        items=In("frame_pose", "{name: item frame}", many=True, required=False),
        done=In("observable", "{name: that item's BondBreak broken}", many=True, required=False),
        t=In("time"),
    )
    outputs = dict(
        resist=Out("joint_frictionloss", "dry friction of the blade joint (bind the same joint)", required=False)
    )
    params = dict(
        resist=(0.6, "N m or N", "cutting resistance"),
        resist_from=(0.9, "rad or m", "blade this close to closed starts touching"),
        done_at=(0.05, "rad or m", "this close to closed counts as pressed home"),
        open_at=(1.2, "rad or m", "this far from closed counts as opened (one full stroke)"),
        seat_tol=(0.004, "m", "item this close to the seat counts as seated"),
        seat_tol_deg=(12.0, "deg", "axis tolerance (either way)"),
    )
    observables = dict(
        loaded=Obs("str", "", "name of the item in the seat, empty if none"),
        loaded_cut=Obs("bool", "", "the seated item is cut"),
        blade_frac=Obs("float", "", "blade opening: 0 closed, 1 fully open"),
        blade_down=Obs("bool", "", "blade pressed home"),
        resisting=Obs("bool", "", "cutting resistance applied now"),
        cut_count=Obs("int", "", "items cut"),
        press_count=Obs("int", "", "strokes pressed home"),
        empty_press_count=Obs("int", "", "strokes pressed home with nothing (or a cut item) in the seat"),
        cut_log=Obs("list", "", "each cut: [time s, item]"),
    )

    # The clock is read on a press or a cut. Both require an input edge.
    watch = ("blade", "seat", "items", "done")

    def setup(self, info):
        self.shut, self.open = travel(info["blade"], "auto", self.name)
        self.sgn = 1.0 if self.open > self.shut else -1.0
        self.names = list(info.get("items", {}))
        if set(self.names) != set(info.get("done", {})):
            raise BindingError(f"behaviour {self.name} (PressCutter): items and done need the same keys")
        self.f0 = info["resist"]["frictionloss"] if "resist" in info else 0.0
        x = (info["blade"]["pos"] - self.shut) * self.sgn
        self.s.update(
            loaded="",
            loaded_cut=False,
            blade_frac=_frac(x, 0.0, abs(self.open - self.shut)),
            blade_down=x < self.p["done_at"],
            resisting=False,
            cut_count=0,
            press_count=0,
            empty_press_count=0,
            cut_log=[],
            _was={n: False for n in self.names},
            _armed=x > self.p["open_at"],
        )

    def step(self, inp, dt):
        s, p = self.s, self.p
        x = (inp["blade"] - self.shut) * self.sgn
        s["blade_frac"] = _frac(x, 0.0, abs(self.open - self.shut))
        loaded = ""
        for n in self.names:
            if _seated(inp["items"][n], inp["seat"], p["seat_tol"], p["seat_tol_deg"]):
                loaded = n
                break
        done = {n: bool(inp["done"][n]) for n in self.names}
        for n in self.names:
            if done[n] and not s["_was"][n]:
                s["cut_count"] += 1
                s["cut_log"].append([round(inp["t"], 3), n])
                del s["cut_log"][:-50]
            s["_was"][n] = done[n]
        s["loaded"], s["loaded_cut"] = loaded, bool(loaded and done[loaded])
        down = x < p["done_at"]
        if down and not s["blade_down"] and s["_armed"]:
            s["press_count"] += 1
            s["_armed"] = False
            if not loaded or (done[loaded] and s["cut_log"] and s["cut_log"][-1][0] < inp["t"] - 0.5):
                s["empty_press_count"] += 1
        if x > p["open_at"]:
            s["_armed"] = True
        s["blade_down"] = down
        res = bool(loaded) and not done[loaded] and x < p["resist_from"]
        if res != s["resisting"]:
            s["resisting"] = res
            if "resist" in self._bind:
                return dict(resist=p["resist"] if res else self.f0)


@register
class VGrip(Behavior):
    """V-shaped grip (under-cabinet jar opener, pipe-wrench style jaws): reads the contact forces between the cap and the two
    edges and reports whether the cap is wedged. Changes no physical quantity: the wedging is real friction.
    `total` is the normal force between the cap and the whole opener (toothed blade included), `blade` the one between the cap
    and the toothed blade; the other edge carries total - blade. Wedged when both edges exceed grip_force for hold_s."""

    every_s = 0.004
    contract = "The toothed blade is a child body of the opener (so the two edges' forces read apart); the cap is its own body."
    inputs = dict(
        total=In("contact_force", "[cap body, opener body]"),
        blade=In("contact_force", "[cap body, blade body]"),
        t=In("time"),
        way=In(
            "frame_pose",
            "[mouth, narrow end] on the opener: the way a cap goes in, under the plate from the mouth along the "
            "V until it is as wide as the cap (for whoever drives it; the frames' axis is the plate's face normal)",
            required=False,
            many=True,
        ),
    )
    params = dict(
        grip_force=(2.0, "N", "both edges above this normal force count as wedged"), hold_s=(0.05, "s", "for this long")
    )
    fires_on = (
        "gripped",
    )  # the observable that shows the opener did its job: a touch alone changes the forces, not this
    observables = dict(
        gripped=Obs("bool", "", "cap wedged by both edges"),
        blade_n=Obs("float", "N", "normal force on the toothed edge"),
        guide_n=Obs("float", "N", "normal force on the guide edge (top plate included)"),
        touching=Obs("bool", "", "cap touches the opener"),
        grip_count=Obs("int", "", "times wedged"),
        peak_n=Obs("float", "N", "largest value of the smaller edge force"),
        gripped_s=Obs("float", "s", "total time wedged"),
    )

    def setup(self, info):
        self.s.update(
            gripped=False, blade_n=0.0, guide_n=0.0, touching=False, grip_count=0, peak_n=0.0, gripped_s=0.0, _t=0.0
        )

    def step(self, inp, dt):
        s, p = self.s, self.p
        fb = float(inp["blade"])
        fg = max(float(inp["total"]) - fb, 0.0)
        lo = min(fb, fg)
        s.update(blade_n=fb, guide_n=fg, touching=fb + fg > 0.05, peak_n=max(s["peak_n"], lo))
        s["_t"] = s["_t"] + dt if lo > p["grip_force"] else 0.0
        g = s["_t"] >= p["hold_s"]
        if g and not s["gripped"]:
            s["grip_count"] += 1
        if g:
            s["gripped_s"] += dt
        s["gripped"] = g


@register
class BrewValve(Behavior):
    """Two-level liquid behind a valve (press-button tea jug, filter jug, drip coffee pot): how far the valve joint is lifted sets
    the flow (linear from open_at to full_at, flow_lps at full_at); water goes from the `source` container to the `sink`; when the
    infuser is not seated (seat frames bound and apart) it falls from `outlet` instead (into whatever is below, or as a spill).
    Also a steeping process: while the source holds water and leaves at >= steep_min_c, steep_s grows (scaled by temperature to
    steep_eff_s); every portion that flows down carries its steep_eff_s, the sink's strength is the volume-weighted mean
    (lower_steep_s), and `strength` names it water / light / medium / strong / too_strong. Strength and kind are written into the
    liquid field (container attrs["steep_s"]; kind tea once levels[0] is reached), so poured tea keeps them.
    When the source runs empty one infusion is done: steep_s resets and the same leaves steep slower (x reuse per infusion).
    Commands add_tea(grams), empty_leaves(). Water poured onto the closed infuser (the liquid field books it into the sink) is
    corrected here: with the infuser seated, the sink's extra water goes into the source when the infuser lid is open, else it is
    spilled on the lid."""

    every_s = 0.01
    fields = ("liquid",)
    contract = (
        "source and sink are container names in the liquid field (their two LiquidContainers come before this behaviour); "
        "valve is the valve (ball) joint (0 closed); outlet the frame at the valve's lower end; optional seat_a / seat_b: a "
        "frame pair on infuser and jug that coincide (within seat_tol) when seated."
    )
    inputs = dict(
        valve=In("joint_pos", "valve (ball) joint"),
        outlet=In("frame_pose", "valve outlet"),
        seat_a=In("frame_pose", "seat frame on the infuser", required=False),
        seat_b=In("frame_pose", "seat frame on the jug", required=False),
        t=In("time"),
    )
    outputs = dict(
        stream=Out("visible", "water column under the valve"),
        upper_tint=Out("value", "upper tea colour 0-1"),
        lower_tint=Out("value", "lower tea colour 0-1"),
        upper_shades=Out(
            "visible",
            "{level '0'..'4': upper liquid column of that shade}: only the current one shows, none when empty",
            many=True,
            required=False,
        ),
        lower_shades=Out("visible", "{level '0'..'4': lower liquid column of that shade}", many=True, required=False),
    )
    name_params = ("source", "sink")
    params = dict(
        source=(None, "", "upper container (required)"),
        sink=(None, "", "lower container (required)"),
        flow_lps=(0.020, "L/s", "flow with the valve fully open (press tea jug about 20 mL/s, estimate)"),
        open_at=(0.0005, "m or rad", "flow starts above this lift"),
        full_at=(0.0025, "m or rad", "fully open at this lift"),
        seat_tol=(0.006, "m", "seat frames this close count as seated"),
        leaves_g=(0.0, "g", "leaves in the infuser at the start"),
        min_leaves_g=(1.0, "g", "less counts as no leaves"),
        steep_min_c=(55.0, "degC", "no steeping below this water temperature"),
        steep_ref_c=(90.0, "degC", "reference temperature: cooler water steeps slower"),
        levels=(
            [5.0, 45.0, 100.0, 180.0],
            "s",
            "lower bounds of light / medium / strong / too_strong in effective seconds",
        ),
        reuse=(0.75, "", "steeping rate factor per extra infusion of the same leaves"),
        empty_l=(0.005, "L", "source below this is empty"),
        wet_l=(0.02, "L", "source above this starts steeping"),
    )
    observables = dict(
        upper_ml=Obs("float", "mL", "upper (infuser) volume"),
        lower_ml=Obs("float", "mL", "lower (jug) volume"),
        valve_open=Obs("bool", "", "valve open"),
        valve_frac=Obs("float", "", "valve opening 0-1"),
        flowing=Obs("bool", "", "flowing now"),
        seated=Obs("bool", "", "infuser seated in the jug"),
        steep_s=Obs("float", "s", "steeping time of this infusion"),
        steep_eff_s=Obs("float", "s", "steeping time at the reference temperature, fresh leaves"),
        upper_strength=Obs("str", "", "what the upper water would be if released now"),
        lower_steep_s=Obs("float", "s", "strength of the lower tea (volume-weighted effective seconds)"),
        strength=Obs("str", "", "lower tea: empty / water / light / medium / strong / too_strong"),
        leaves_g=Obs("float", "g", "leaves in the infuser"),
        infusions=Obs("int", "", "infusions done with these leaves"),
        drained_ml=Obs("float", "mL", "total flowed into the jug"),
        missed_ml=Obs("float", "mL", "flowed out of the valve while not seated"),
        lid_spill_ml=Obs("float", "mL", "poured onto the closed lid and spilled"),
        press_count=Obs("int", "", "valve openings"),
        log=Obs("list", "", "each infusion: [empty at s, steeped s, effective s, mL down, strength]"),
    )

    watch = ("valve", "outlet", "seat_a", "seat_b")

    def _active(self):
        # A transfer can arrive via the field with no pose change. Also
        # publish the final dry sample after a pour or an external drain.
        s, p, liquid = self.s, self.p, self.f["liquid"]
        lower = liquid.s["c"][p["sink"]]
        return (
            s["flowing"]
            or s["_wet"]
            or s["upper_ml"] != 0
            or s["lower_ml"] != 0
            or liquid.volume(p["source"]) != 0
            or liquid.volume(p["sink"]) != 0
            or lower["in_l"] != s["_in"]
            or lower["mix"] != s["_lo_mix"]
            or lower["attrs"] != s["_lo_attrs"]
        )

    def setup(self, info):
        p, lq = self.p, self.f["liquid"]
        for k in ("source", "sink"):
            if not p[k] or p[k] not in lq.s["c"]:
                raise BindingError(
                    f"behaviour {self.name} (BrewValve): parameter {k}={p[k]!r} is not a container of the liquid field; "
                    f"its LiquidContainer must come before this behaviour. Present: {sorted(lq.s['c'])}"
                )
        if ("seat_a" in info) != ("seat_b" in info):
            raise BindingError(f"behaviour {self.name} (BrewValve): bind both seat_a and seat_b, or neither")
        self.q0 = info["valve"]["qpos0"]
        self.s.update(
            upper_ml=lq.volume(p["source"]) * 1e3,
            lower_ml=lq.volume(p["sink"]) * 1e3,
            valve_open=False,
            valve_frac=0.0,
            flowing=False,
            seated=True,
            steep_s=0.0,
            steep_eff_s=0.0,
            upper_strength=LABELS[1],
            lower_steep_s=0.0,
            strength=LABELS[0] if lq.volume(p["sink"]) < 1e-4 else LABELS[1],
            leaves_g=float(p["leaves_g"]),
            infusions=0,
            drained_ml=0.0,
            missed_ml=0.0,
            lid_spill_ml=0.0,
            press_count=0,
            log=[],
            _in=lq.s["c"][p["sink"]]["in_l"],
            _cyc=0.0,
            _wet=False,
            _lo_mix={},
            _lo_attrs={},
        )

    def _label(self, sec, vol_l):
        if vol_l < 1e-4:
            return LABELS[0]
        return LABELS[1 + sum(1 for v in self.p["levels"] if sec >= v)]

    def step(self, inp, dt):
        s, p, lq = self.s, self.p, self.f["liquid"]
        up, lo = p["source"], p["sink"]
        seated = True
        if "seat_a" in inp:
            seated = float(np.linalg.norm(inp["seat_a"][0] - inp["seat_b"][0])) < p["seat_tol"]
        s["seated"] = seated
        # water poured into the sink's mouth (not through the valve): cannot reach the lower level while the infuser is seated
        cl = lq.s["c"][lo]
        stray = cl["in_l"] - s["_in"]
        if stray > 1e-9 and seated:
            m1, a1 = lq.contents(lo)  # the lower contents after the pour
            v1 = lq.volume(lo)
            got = lq.remove(lo, stray)
            cl["in_l"] -= got
            # what is taken out is the newly poured water, not the tea that was there: the lower mix and attributes were recorded
            # at the end of the last step (since then it can only have been poured out, which keeps its proportions)
            m0, a0 = s.get("_lo_mix") or m1, s.get("_lo_attrs", a1)
            v0, t0 = v1 - got, sum(m0.values())
            keep = {k: v * v0 / t0 for k, v in m0.items()} if t0 > 0 else {}
            smix = {k: v - keep.get(k, 0.0) for k, v in m1.items() if v - keep.get(k, 0.0) > 1e-12} or m1
            sattrs = {k: max((v * v1 - a0.get(k, 0.0) * v0) / got, 0.0) for k, v in a1.items()} if got > 0 else {}
            lq.set_contents(lo, m0, a0)
            if lq.s["c"][up]["closed"]:
                lq.spill(inp["seat_a"][0] if "seat_a" in inp else inp["outlet"][0], got, up, mix=smix, attrs=sattrs)
                s["lid_spill_ml"] += got * 1e3
            else:
                over = lq.add(up, got, lq.temp(lo), mix=smix, attrs=sattrs)
                if over > 1e-9:
                    lq.spill(lq.s["c"][up]["pos"], over, up, mix=smix, attrs=sattrs)
        # steeping
        Vu = lq.volume(up)
        T = lq.temp(up)
        has_tea = s["leaves_g"] >= p["min_leaves_g"]
        if Vu > p["wet_l"]:
            s["_wet"] = True
        if s["_wet"] and Vu > p["empty_l"] and has_tea and T >= p["steep_min_c"]:
            rate = (
                min(max((T - p["steep_min_c"]) / (p["steep_ref_c"] - p["steep_min_c"]), 0.15), 1.2)
                * p["reuse"] ** s["infusions"]
            )
            s["steep_s"] += dt
            s["steep_eff_s"] += dt * rate
        um, ua = lq.contents(up)
        if Vu > 0:  # what the upper water has become goes into the liquid field
            ua["steep_s"] = s["steep_eff_s"]
            if s["steep_eff_s"] >= p["levels"][0] and "water" in um:  # it tastes: the plain water counts as tea
                um["tea"] = um.get("tea", 0.0) + um.pop("water")
            lq.set_contents(up, um, ua)
        # the valve
        lift = inp["valve"] - self.q0
        f = _frac(lift, p["open_at"], p["full_at"])
        if f > 0 and not s["valve_open"]:
            s["press_count"] += 1
        s["valve_open"], s["valve_frac"] = f > 0, f
        moved = 0.0
        if f > 0 and Vu > 0:
            moved = lq.remove(up, min(p["flow_lps"] * f * dt, Vu))
            brew = dict(mix=um, attrs=ua)  # what flows down is the upper water as it is now
            if seated:
                over = lq.add(lo, moved, T, **brew)
                took = moved - over
                if over > 1e-9:
                    lq.spill(lq.s["c"][lo]["pos"], over, lo, **brew)
                s["drained_ml"] += took * 1e3
                s["_cyc"] += took * 1e3
            else:
                lq.stream(inp["outlet"][0], moved, T, source=up, **brew)
                s["missed_ml"] += moved * 1e3
        s["_in"] = cl["in_l"]
        s["_lo_mix"], s["_lo_attrs"] = lq.contents(lo)
        Vu, Vl = lq.volume(up), lq.volume(lo)
        s["lower_steep_s"] = s["_lo_attrs"].get("steep_s", 0.0) if Vl >= 1e-4 else 0.0
        if s["_wet"] and Vu <= p["empty_l"]:  # this infusion has run through
            s["log"].append(
                [
                    round(inp["t"], 2),
                    round(s["steep_s"], 1),
                    round(s["steep_eff_s"], 1),
                    round(s["_cyc"], 1),
                    self._label(s["steep_eff_s"], 1.0),
                ]
            )
            del s["log"][:-30]
            if has_tea and s["steep_s"] > 0:
                s["infusions"] += 1
            s.update(steep_s=0.0, steep_eff_s=0.0, _wet=False, _cyc=0.0)
        s.update(
            upper_ml=Vu * 1e3,
            lower_ml=Vl * 1e3,
            flowing=moved > 0,
            upper_strength=self._label(s["steep_eff_s"], Vu),
            strength=self._label(s["lower_steep_s"], Vl),
        )
        top = p["levels"][-1]
        out = dict(
            stream=moved > 0,
            upper_tint=round(min(s["steep_eff_s"] / top, 1.0), 2),
            lower_tint=round(min(s["lower_steep_s"] / top, 1.0), 2),
        )
        for role, sec, vol in (
            ("upper_shades", s["steep_eff_s"] if has_tea else 0.0, Vu),
            ("lower_shades", s["lower_steep_s"], Vl),
        ):
            if role in self._bind:  # tea colour: show the one of five liquid columns of the current shade
                lvl = sum(1 for v in p["levels"] if sec >= v) if vol > 1e-4 else -1
                out[role] = {k: (int(k) == lvl) for k in self._bind[role]}
        return out

    def command(self, verb, inp, grams=3.0, **kw):
        s = self.s
        if verb == "add_tea":
            s["leaves_g"] += float(grams)
            s["infusions"] = 0
            return dict(ok=True, leaves_g=s["leaves_g"])
        if verb == "empty_leaves":
            g = s["leaves_g"]
            s.update(leaves_g=0.0, infusions=0, steep_s=0.0, steep_eff_s=0.0)
            return dict(ok=True, removed_g=g)
        return super().command(verb, inp)


# ---------------------------------------------------------------- binding helpers (defaults: the published object names)
# Spec numbers the objects were built with, copied here.
JARS = dict(  # published jar name: (its free stand-in cap, turns to free, thread pitch m, opening torque N m, running torque N m, body radius m)
    sesame_oil_bottle=("bottle_cap_sesame_oil", 1.5, 0.003, 0.55, 0.04, 0.025),
    hawthorn_jam_jar=("jar_cap_hawthorn_jam", 0.30, 0.005, 1.10, 0.06, 0.033),
    fermented_tofu_jar=("jar_cap_fermented_tofu", 0.30, 0.005, 1.40, 0.07, 0.036),
)
TEA_PRESS = dict(
    cap_up_l=0.25, r_cup_in=0.036, z_col1=0.154, z_floor1=0.078, cap_low_l=0.38, r_in=0.044, h=0.15, bot=0.005
)
SLICER = dict(cut_torque=0.6, touch_deg=52.0)
EGG_PIECES = ("p0", "p1", "p2", "p4", "p5", "p6")  # the slices welded to the core


def bindings_jar(
    jar="hawthorn_jam_jar", P=None, twin=None, opener="jar_opener_wall", name=None, sealed=True, liquid=False
):
    """One screw-cap jar: ThreadedCap (come off / put back) + SealedCap (opening torque) + VGrip (cap wedged in the opener; none
    with opener=None). P is the jar's instance prefix (default its name), twin the prefix of its free stand-in cap (default
    "<P>_cap", an instance of the cap object of JARS). liquid=True adds a LiquidContainer (the oil bottle: nothing pours while capped)."""
    _cap, turns, pitch, tight, loose, rb = JARS[jar]
    P = P or jar
    twin = twin or f"{P}_cap"
    name = name or P
    b = [
        dict(
            name=name,
            type="ThreadedCap",
            bind=dict(
                turn=f"{P}_cap_turn",
                cap=f"{P}_cap",
                base=f"{P}_jar",
                free=f"{twin}_cap",
                cap_collide=f"{P}_cap",
                free_collide=f"{twin}_cap",
                free_qpos=f"{twin}_cap_free",
                turn_qpos=f"{P}_cap_turn",
                rise_spring=f"{P}_cap_rise",
            ),
            params=dict(turns=turns, pitch=pitch, rise_stiffness=500.0, tol=0.006, tol_deg=20.0),
        ),
        dict(
            name=f"{name}_seal",
            type="SealedCap",
            bind=dict(
                turn=f"{P}_cap_turn",
                engaged=f"{name}.engaged",
                friction=f"{P}_cap_turn",
                damping=f"{P}_cap_turn",
                pop=f"{P}_pop",
            ),
            params=dict(tight=tight, loose=loose, hand_tight=round(tight * 0.35, 3), sealed=sealed),
        ),
    ]
    if opener:
        b.append(
            dict(
                name=f"{name}_grip",
                type="VGrip",
                bind=dict(
                    total=[f"{P}_cap", f"{opener}_base"],
                    blade=[f"{P}_cap", f"{opener}_blade"],
                    way=[f"{opener}_entry", f"{opener}_seat_s"],
                ),
                params=dict(grip_force=2.0),
            )
        )
    if liquid:
        b.append(
            dict(
                name=f"{name}_oil",
                type="LiquidContainer",
                bind=dict(opening=f"{P}_mouth", closed=f"{name}.engaged"),
                params=dict(
                    capacity_l=0.20, radius=rb - 0.002, height=0.125, volume_l=0.18, initial_kind="oil", q_max=0.02
                ),
            )
        )
    return b


def bindings_tea_press(
    P="tea_press_jug", I="tea_press_infuser", name="tea_press", upper_l=0.0, lower_l=0.0, temp_c=22.0, leaves_g=0.0
):
    """Press-button tea jug: upper (infuser, <name>_upper) and lower (jug, <name>_lower) LiquidContainers and a BrewValve (<name>).
    Frames to register: '<I>_opening', '<I>_outlet', '<I>_seat', '<P>_opening', '<P>_rim'. The scene's fields need liquid and heat."""
    T = TEA_PRESS
    return [
        dict(
            name=f"{name}_upper",
            type="LiquidContainer",
            bind=dict(opening=f"{I}_opening", lid=f"{I}_lid", level=f"{I}_brew"),
            params=dict(
                capacity_l=T["cap_up_l"],
                radius=T["r_cup_in"],
                height=T["z_col1"] - T["z_floor1"],
                volume_l=upper_l,
                temp_c=temp_c,
                c_dry=90.0,
                loss_w_per_k=0.9,
                closed_loss_w_per_k=0.45,
                q_max=0.10,
            ),
        ),
        dict(
            name=f"{name}_lower",
            type="LiquidContainer",
            bind=dict(opening=f"{P}_opening", level=f"{P}_tea"),
            params=dict(
                capacity_l=T["cap_low_l"],
                radius=T["r_in"],
                height=T["h"] - T["bot"],
                volume_l=lower_l,
                temp_c=temp_c,
                c_dry=300.0,
                loss_w_per_k=0.7,
                q_max=0.06,
            ),
        ),
        dict(
            name=name,
            type="BrewValve",
            bind=dict(
                valve=f"{I}_ball",
                outlet=f"{I}_outlet",
                seat_a=f"{I}_seat",
                seat_b=f"{P}_rim",
                stream=f"{I}_stream",
                upper_shades={str(i): f"{I}_brew_c{i}" for i in range(5)},
                lower_shades={str(i): f"{P}_tea_c{i}" for i in range(5)},
            ),
            params=dict(
                source=f"{name}_upper",
                sink=f"{name}_lower",
                flow_lps=0.020,
                open_at=0.0005,
                full_at=0.0025,
                leaves_g=leaves_g,
            ),
        ),
    ]


def bindings_egg_slicer(P="egg_slicer_wire", eggs=("boiled_egg_peeled",), name="egg_slicer"):
    """Egg slicer and eggs (instance prefixes): one BondBreak per egg (named by its prefix), one PressCutter for the slicer.
    Frames to register: '<P>_cradle', '<egg>_center' (object.json frames); equalities: each egg's object.json equality ({P} -> '<egg>_')."""
    b = []
    for e in eggs:
        b.append(
            dict(
                name=e,
                type="BondBreak",
                bind=dict(
                    trigger=f"{P}_frame",
                    item=f"{e}_center",
                    seat=f"{P}_cradle",
                    welds=[f"{e}_bond_{n}" for n in EGG_PIECES],
                    whole=f"{e}_whole",
                ),
                params=dict(trigger_below=math.radians(3.0), seat_tol=0.003, seat_tol_deg=10.0),
            )
        )
    b.append(
        dict(
            name=name,
            type="PressCutter",
            bind=dict(
                blade=f"{P}_frame",
                seat=f"{P}_cradle",
                items={e: f"{e}_center" for e in eggs},
                done={e: f"{e}.broken" for e in eggs},
                resist=f"{P}_frame",
            ),
            params=dict(
                resist=SLICER["cut_torque"],
                resist_from=math.radians(SLICER["touch_deg"]),
                done_at=math.radians(3.0),
                open_at=math.radians(60.0),
                seat_tol=0.003,
                seat_tol_deg=10.0,
            ),
        )
    )
    return b

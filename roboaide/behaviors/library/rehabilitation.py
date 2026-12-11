"""Rehabilitation: folding reacher, resistance bands with wall rack, hand-training pegboard with pegs and pinch clips,
height-adjustable parallel bars, training steps with rails.

The mechanisms are real physics; these gather joints and contacts into what tasks read. The only one that writes physics is the
reacher's magnet (it drives an adhesion actuator).
    RailHeight   real: the rail sliding in its outer tube, the pull pins' heads in the inner tube's holes, the knob's cross pin dropping into
                 its slot or resting on the end face (the parked position), a person's weight carried through the pins. Computed: the step,
                 whether all four pins are in, whether the two rails are level, how far the base was pushed.
    BandStretch  real: an 8-link chain, the springs on two slide joints in series per link are the band's elasticity; the hand's pull, the
                 recoil, the sag when hung are physics. Computed: elongation, tension, reps.
    Reacher      real: the trigger drives the jaws through two joint equalities, holding is friction, the sleeve blocks the fold hinge.
                 Computed: opening, holding or not, folded or not; the magnet (2 N on the adhesion actuator while it touches a registered
                 iron item).
Counting pegs and clips on the pegboard uses RegionCount of roboaide.behaviors.devices.

Ported from an earlier prototype (not in this repository), logic unchanged; text in English, band resistance levels are
English tokens (LEVEL; the printed tags show the Chinese levels).
"""
import copy
import math

import numpy as np

from roboaide.behaviors import devices as types  # noqa: F401  RegionCount
from roboaide.behaviors.core import Behavior, In, Obs, Out, _init, _tilt, register

# spec numbers (tools/builders/fxr_spec.py at 4b4459d): band pull at 100 % elongation (N), resistance level, link joints, peg and clip colours
BAND_F100 = dict(yellow=12.7, red=16.7, green=20.6, blue=25.5, black=32.4)
LEVEL = dict(yellow="extra_light", red="light", green="medium", blue="heavy", black="extra_heavy")
BAND_JOINTS = [f"stretch{i}{s}" for i in range(8) for s in ("", "b")]
PEG_COLORS = ("red", "yellow", "blue", "green", "white")
CLIP_LEVELS = ("yellow", "red", "green", "blue", "black")


@register
class RailHeight(Behavior):
    """Height-adjustable rail with pull pins (one bar of the parallel bars, one side rail of the training steps). Reads: the step, whether the
    pins are in, whether the knobs rest in the pulled position, whether it is level with the other rail."""
    every = 5
    contract = "Vertical slide joint of the rail (0 = step 0, pitch per step); slide joint of each pull pin (0 = fully in, positive = pulled out); optional: each knob's hinge, the root body (has the base been pushed), the other rail's height_idx."
    inputs = dict(slide=In("joint_pos", "rail slide joint"), pins=In("joint_pos", "pull pins (list)", many=True), knobs=In("joint_pos", "knobs (list, same order as pins)", many=True, required=False),
                  body=In("body_pose", "base root body", required=False), other=In("observable", "the other rail's 'behaviour.height_idx'", required=False), t=In("time"))
    params = dict(pitch=(0.025, "m", "hole pitch"), n_holes=(13, "", "steps"), tol=(0.003, "m", "this close to a hole position is at a step (10 mm hole, 8 mm pin: 1 mm each way, 1 mm more under load)"),
                  pin_in=(0.0010, "m", "pin displacement below this is in its hole (about 2 mm with the pin head against the tube wall)"), pin_clear=(0.0025, "m", "above this the pin head clears the inner tube"),
                  parked_deg=(60.0, "deg", "knob turned past this rests in the pulled position"), height0=(0.70, "m", "height at step 0 (parallel bars: bar top above the floor; steps: rail above the tread nosing)"))
    observables = dict(height_idx=Obs("int", "", "step it is locked at (0..n-1); -1 with a pin out or between steps"), pos_idx=Obs("int", "", "nearest step (pins ignored)"),
                       height_m=Obs("float", "m", "height now"), locked=Obs("bool", "", "every pin in its hole and the rail at a step"),
                       pins_in=Obs("list", "", "each pin in its hole"), pins_clear=Obs("list", "", "each pin fully out (the rail can move)"), parked=Obs("list", "", "each knob resting in the pulled position"),
                       even=Obs("bool", "", "on the same step as the other rail and both locked (always false without other)"), adjust_count=Obs("int", "", "times the locked step changed"),
                       last_idx=Obs("int", "", "step it was last locked at"), moved_mm=Obs("float", "mm", "horizontal distance the base was pushed since the start"), tilt_deg=Obs("float", "deg", "base tilt"))

    def setup(self, info):
        self.q0 = info["slide"]["qpos0"]
        self.p0 = None
        _init(self, height_idx=0, pos_idx=0, locked=True, last_idx=0, height_m=self.p["height0"])

    def step(self, inp, dt):
        s, p = self.s, self.p
        x = inp["slide"] - self.q0
        i = int(round(x / p["pitch"]))
        on = 0 <= i < p["n_holes"] and abs(x - i * p["pitch"]) < p["tol"]
        pins = list(inp["pins"])
        pin_in = [bool(q < p["pin_in"]) for q in pins]
        lk = bool(on and all(pin_in))
        knobs = list(inp.get("knobs") or [])
        s.update(pos_idx=max(0, min(p["n_holes"] - 1, i)), height_m=round(p["height0"] + x, 4), locked=lk, height_idx=i if lk else -1, pins_in=pin_in,
                 pins_clear=[bool(q > p["pin_clear"]) for q in pins], parked=[bool(math.degrees(k) > p["parked_deg"]) for k in knobs])
        if lk and i != s["last_idx"]:
            s["last_idx"] = i
            s["adjust_count"] += 1
        if "other" in inp:
            o = inp["other"]
            s["even"] = bool(lk and o is not None and int(o) == i)
        if "body" in inp:
            pos, R = inp["body"]
            pos = np.asarray(pos, float)
            if self.p0 is None:
                self.p0 = pos.copy()
            s["moved_mm"] = round(float(np.linalg.norm((pos - self.p0)[:2])) * 1000, 2)
            s["tilt_deg"] = round(_tilt(np.asarray(R)), 3)

    def capture_state(self):
        return dict(s=copy.deepcopy(self.s), p0=None if self.p0 is None else self.p0.tolist())

    def restore_state(self, st):
        self.s.clear()
        self.s.update(copy.deepcopy(st["s"]))
        self.p0 = None if st["p0"] is None else np.array(st["p0"])


@register
class BandStretch(Behavior):
    """Resistance band with handles (a chain of bodies). The pull comes from the slide joints' springs (real physics); this reads the whole band's
    elongation and tension and counts a rep each time it goes above rep_hi and back below rep_lo."""
    every = 2
    contract = "Slide joints of the band's links (0 = rest length, positive = stretched, in series); the whole band's rest length and stiffness in the params."
    inputs = dict(stretch=In("joint_pos", "the links' slide joints", many=True), t=In("time"))
    params = dict(L0=(1.0, "m", "rest length of the band"), k_total=(20.6, "N/m", "stiffness of the whole band (tension at 100 % elongation / L0)"), rep_hi=(60.0, "%", "elongation past this is a full pull"),
                  rep_lo=(20.0, "%", "back below this is released"), max_pct=(200.0, "%", "above this is overstretched (real latex tubing risks snapping at 200-300 %)"),
                  color=("", "", "colour"), level=("", "", "resistance level"))
    observables = dict(elong_pct=Obs("float", "%", "elongation"), tension_n=Obs("float", "N", "band tension"), reps=Obs("int", "", "complete reps"),
                       peak_pct=Obs("float", "%", "largest elongation"), overstretch=Obs("int", "", "times overstretched"), stretched=Obs("bool", "", "being stretched (elongation > 10 %)"),
                       color=Obs("str", "", "colour"), level=Obs("str", "", "resistance level"), last_rep_time=Obs("float", "s", "time of the last rep, -1 when none"))

    def setup(self, info):
        self.up = False
        self.over = False
        _init(self, color=self.p["color"], level=self.p["level"], last_rep_time=-1.0)

    def step(self, inp, dt):
        s, p = self.s, self.p
        xs = [max(0.0, float(v)) for v in inp["stretch"]]
        e = sum(xs) / p["L0"] * 100.0
        s.update(elong_pct=round(e, 2), tension_n=round(p["k_total"] * sum(xs), 3), stretched=e > 10.0, peak_pct=round(max(s["peak_pct"], e), 2))
        if e > p["rep_hi"]:
            self.up = True
        elif e < p["rep_lo"] and self.up:
            self.up = False
            s["reps"] += 1
            s["last_rep_time"] = round(float(inp["t"]), 3)
        if e > p["max_pct"] * 0.97 and not self.over:
            self.over = True
            s["overstretch"] += 1
        elif e < p["max_pct"] * 0.8:
            self.over = False

    def capture_state(self):
        return dict(s=copy.deepcopy(self.s), up=self.up, over=self.over)

    def restore_state(self, st):
        self.s.clear()
        self.s.update(copy.deepcopy(st["s"]))
        self.up, self.over = st["up"], st["over"]


@register
class Reacher(Behavior):
    """Folding reacher. Trigger driving the jaws (joint equalities), holding things (friction) and the sleeve lock (contact) are real physics; this reads
    the opening, what is held, folded or not, locked or not, and runs the magnet in the jaw head: while the magnet touches something registered
    as iron, the adhesion actuator gets magnet_n (the real one is a permanent magnet that only holds iron)."""
    every = 1
    contract = ("Joints of the trigger, the two jaws, the fold hinge and the sleeve; the magnet's adhesion actuator (optional); contact forces between the magnet and each "
                "iron item (optional, list); contact forces between each jaw and each candidate item (optional, two lists in the same order, item names in params.items).")
    inputs = dict(trigger=In("joint_pos", "trigger"), jaw_a=In("joint_pos", "jaw a"), jaw_b=In("joint_pos", "jaw b"), fold=In("joint_pos", "fold hinge"), sleeve=In("joint_pos", "sleeve"),
                  magnet_touch=In("contact_force", "[[magnet, iron item], ...]", many=True, required=False),
                  hold_a=In("contact_force", "[[jaw a, item], ...]", many=True, required=False), hold_b=In("contact_force", "[[jaw b, item], ...]", many=True, required=False),
                  t=In("time"))
    outputs = dict(magnet=Out("actuator_target", "the magnet's adhesion actuator (N)", required=False))
    params = dict(open_deg=(40.0, "deg", "jaw opening angle (joint 0)"), pad_r=(0.058, "m", "pad centre from the jaw pivot"), pivot_y=(0.010, "m", "jaw pivot from the centre line"), pad_off=(0.010, "m", "pad face from the jaw centre line"),
                  magnet_n=(2.0, "N", "pull of the magnet when on (a 12 mm neodymium magnet holds a key with 2-3 N)"), touch_n=(0.02, "N", "contact force above this is touching"), hold_n=(0.3, "N", "both jaws pressing the same item with more than this each is holding"),
                  items=([], "", "candidate item names (same order as hold_a, hold_b)"), ferrous=([], "", "iron item names (same order as magnet_touch)"),
                  folded_deg=(150.0, "deg", "fold hinge past this is folded"), straight_deg=(3.0, "deg", "below this is straight"), locked_m=(0.004, "m", "sleeve this close to the lock position is locked"))
    observables = dict(trigger_deg=Obs("float", "deg", "trigger angle"), jaw_gap_mm=Obs("float", "mm", "distance between the two pads (from the jaw angles)"),
                       holding=Obs("str", "", "the item both jaws press on, '' when none"), magnet_item=Obs("str", "", "iron item held by the magnet, '' when none"),
                       magnet_on=Obs("bool", "", "magnet holding something"), folded=Obs("bool", "", "folded"), straight=Obs("bool", "", "straight"), locked=Obs("bool", "", "straight and sleeve locked"),
                       fold_deg=Obs("float", "deg", "fold hinge angle"), pick_count=Obs("int", "", "times it picked something (from not holding to holding)"))

    def setup(self, info):
        _init(self, straight=True, locked=True)
        self.on = False
        return dict(magnet=0.0) if "magnet" in self._bind else None

    def step(self, inp, dt):
        s, p = self.s, self.p
        qa, qb = float(inp["jaw_a"]), float(inp["jaw_b"])

        def half(q):
            ph = math.radians(p["open_deg"]) - q
            return p["pivot_y"] + p["pad_r"] * math.sin(ph) - p["pad_off"] * math.cos(ph)
        gap = (half(qa) + half(qb)) * 1000
        fd = math.degrees(float(inp["fold"]))
        straight = fd < p["straight_deg"]
        held = ""
        if "hold_a" in inp and "hold_b" in inp:
            for nm, fa, fb in zip(p["items"], inp["hold_a"], inp["hold_b"]):
                if fa > p["hold_n"] and fb > p["hold_n"]:
                    held = nm
                    break
        if held and not s["holding"]:
            s["pick_count"] += 1
        mag = ""
        if "magnet_touch" in inp:
            for nm, f in zip(p["ferrous"], inp["magnet_touch"]):
                if f > p["touch_n"]:
                    mag = nm
                    break
        s.update(trigger_deg=round(math.degrees(float(inp["trigger"])), 2), jaw_gap_mm=round(gap, 1), holding=held, magnet_item=mag, magnet_on=bool(mag),
                 fold_deg=round(fd, 2), folded=fd > p["folded_deg"], straight=straight, locked=bool(straight and float(inp["sleeve"]) < p["locked_m"]))
        on = bool(mag)
        if "magnet" in self._bind and on != self.on:
            self.on = on
            return dict(magnet=p["magnet_n"] if on else 0.0)

    def capture_state(self):
        return dict(s=copy.deepcopy(self.s), on=self.on)

    def restore_state(self, st):
        self.s.clear()
        self.s.update(copy.deepcopy(st["s"]))
        self.on = st["on"]


def bindings_pegboard(P="pegboard_training", pegs=None, clips=None, name="pegboard", regions=None):
    """Pegboard: pegs / clips are {item name: body} (the item name carries the colour, e.g. 'peg_red_3', 'clip_blue_1'); regions default to
    the pegboard's meta regions."""
    if regions is None:
        from roboaide.physics.asset import Asset
        regions = Asset("pegboard_training").meta["regions"]
    items = dict(pegs or {}, **(clips or {}))
    cp = {f"peg_{c}": f"peg_{c}" for c in PEG_COLORS}
    cp.update({f"clip_{c}": f"clip_{c}" for c in CLIP_LEVELS})
    return [dict(name=name, type="RegionCount", every=10, bind=dict(frames=dict(board=f"{P}_board"), items=items), params=dict(regions=regions, class_prefix=cp))]


def bindings_grabber(P="reacher_folding", ferrous=(), items=(), name="grabber"):
    """Reacher. ferrous: things the magnet holds {name: body}; items: things it may grip {name: body}."""
    ferrous, items = dict(ferrous), dict(items)
    b = dict(trigger=f"{P}_trigger", jaw_a=f"{P}_jaw_a", jaw_b=f"{P}_jaw_b", fold=f"{P}_fold", sleeve=f"{P}_sleeve", magnet=f"{P}_magnet")
    if ferrous:
        b["magnet_touch"] = [[f"{P}_magnet", v] for v in ferrous.values()]
    if items:
        b["hold_a"] = [[f"{P}_jaw_a", v] for v in items.values()]
        b["hold_b"] = [[f"{P}_jaw_b", v] for v in items.values()]
    return [dict(name=name, type="Reacher", bind=b, params=dict(items=list(items), ferrous=list(ferrous)))]

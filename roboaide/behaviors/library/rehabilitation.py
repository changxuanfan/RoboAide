"""Rehabilitation: folding reacher, resistance bands with wall rack, hand-training pegboard with pegs and pinch clips,
height-adjustable parallel bars, training steps with rails.

The mechanisms are real physics; these gather joints and contacts into what tasks read. The only one that writes physics is the
reacher's magnet (it drives an adhesion actuator).
    Reacher      real: the trigger drives the jaws through two joint equalities, holding is friction, the sleeve blocks the fold hinge.
                 Computed: opening, holding or not, folded or not; the magnet (2 N on the adhesion actuator while it touches a registered
                 iron item).
Counting pegs and clips on the pegboard uses RegionCount of roboaide.behaviors.devices.

Ported from an earlier prototype (not in this repository), logic unchanged; text in English.
"""
import copy
import math

from roboaide.behaviors import devices  # noqa: F401  RegionCount
from roboaide.behaviors.core import Behavior, In, Obs, Out, _init, register

# spec numbers (as the assets were built): peg and clip colours
PEG_COLORS = ("red", "yellow", "blue", "green", "white")
CLIP_LEVELS = ("yellow", "red", "green", "blue", "black")






@register
class Reacher(Behavior):
    """Folding reacher. Trigger driving the jaws (joint equalities), holding things (friction) and the sleeve lock (contact) are real physics; this reads
    the opening, what is held, folded or not, locked or not, and runs the magnet in the jaw head: while the magnet touches something registered
    as iron, the adhesion actuator gets magnet_n (the real one is a permanent magnet that only holds iron)."""
    every_s = 0.0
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
    return [dict(name=name, type="RegionCount", every_s=0.02, bind=dict(frames=dict(board=f"{P}_board"), items=items), params=dict(regions=regions, class_prefix=cp))]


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

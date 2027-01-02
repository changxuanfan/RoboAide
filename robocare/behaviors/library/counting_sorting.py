"""Counting and sorting: hardwood abacus; bean sorter with three drawers, beans, tin and scoop; pill-counting tray and
spatula. (The group's rotary weekly pillbox is not ported here.)

    Ratchet      one-way ratchet: the joint turns one way only, turning back is stopped at the nearest tooth (by a joint lower limit
                 that follows the state, not by pawl contact)
    AbacusValue  abacus reading: each bead against the beam or the frame -> the digit of each rod -> the number on the abacus
Both only read the result of real physics, or do the one small step physics does not do stably (the ratchet's check). Counting beans
in drawers and pills on the tray uses RegionCount of robocare.behaviors.devices; the bindings are in each object's meta (behaviors).
"""

import math

import numpy as np

from robocare.behaviors.core import Behavior, BindingError, In, Obs, Out, register


@register
class Ratchet(Behavior):
    """One-way ratchet (crank, clockwork, reel): the joint turns only in the positive direction; turning back is stopped at the tooth
    it just passed, at most backlash back. Done by moving the joint's lower limit forward tooth by tooth (upper limit open), not by
    pawl-and-tooth contact: a contact pawl chatters and jams at the former 2 ms step."""

    contract = "An unlimited hinge (or a long slide joint); the positive direction is the allowed one."
    inputs = dict(joint=In("joint_pos", "the joint held one way"), t=In("time"))
    outputs = dict(
        limit=Out("joint_range", "limits of the same joint (the lower limit pushed along by this behaviour)")
    )
    params = dict(
        teeth=(12, "per turn", "teeth per turn (per metre for a slide joint)"),
        backlash=(1.0, "deg or m", "backlash on a tooth"),
        free=(False, "", "True: pawl lifted, turns both ways"),
    )
    observables = dict(
        angle=Obs("float", "rad or m", "joint position now"),
        turns=Obs("float", "turns", "net forward turns since the start (by the farthest position reached)"),
        clicks=Obs("int", "", "teeth passed so far"),
        tooth=Obs("int", "", "tooth it is held on now (counted from the start)"),
    )

    watch = ("joint",)

    def setup(self, info):
        j = info["joint"]
        self.hinge = j["type"] == "hinge"
        self.pitch = (2 * math.pi if self.hinge else 1.0) / float(self.p["teeth"])
        self.back = math.radians(self.p["backlash"]) if self.hinge else float(self.p["backlash"])
        self.q0 = float(j["pos"])
        self.s.update(angle=self.q0, turns=0.0, clicks=0, tooth=0, _free=self.p["free"])
        return dict(limit=None if self.s["_free"] else (self.q0 - self.back, self.q0 + 1e6))

    def _limit(self):
        if self.s.get("_free", self.p["free"]):
            return None
        lo = self.q0 + self.s["tooth"] * self.pitch - self.back
        return lo, lo + 1e6

    def step(self, inp, dt):
        s = self.s
        q = inp["joint"]
        s["angle"] = q
        k = math.floor((q - self.q0) / self.pitch + 1e-9)
        s["turns"] = max(s["turns"], (q - self.q0) / (2 * math.pi if self.hinge else 1.0))
        if k > s["tooth"]:
            s["clicks"] += k - s["tooth"]
            s["tooth"] = k
            if (limit := self._limit()) is not None:
                return dict(limit=limit)

    def command(self, verb, inp, **kw):
        if verb not in ("release", "engage"):
            return super().command(verb, inp)
        self.s["_free"] = verb == "release"
        if verb == "engage":
            self.s["tooth"] = math.floor((inp.get("joint", self.q0) - self.q0) / self.pitch + 1e-9)
        self._writers["limit"](self._limit())
        return dict(ok=True)


@register
class AbacusValue(Behavior):
    """Abacus reading. Each bead has a slide joint (0 = against the frame, not counted; the other end = against the beam, counted). A
    lower bead counts 1, an upper bead 5; a rod's digit = lower beads at the beam + 5 x upper beads at the beam. The number reads the
    rods as decimal places from left to right (the rightmost rod is the units; unit_rod changes that). Beads half way use hysteresis:
    past on_frac of the travel they count as at the beam, back within off_frac as away."""

    every_s = 0.01
    contract = "beads per rod: first the lower beads, then the upper beads (the order of the behaviors entry in abacus_hardwood's meta)."
    inputs = dict(
        beads=In("joint_pos", "every bead joint, in the order rod x (lower..., upper...)", many=True), t=In("time")
    )
    params = dict(
        rods=(13, "", "rods"),
        lower=(5, "", "lower beads per rod"),
        upper=(2, "", "upper beads per rod"),
        unit_rod=(-1, "", "rod of the units (-1 = the rightmost)"),
        on_frac=(0.6, "", "travel fraction above this is at the beam"),
        off_frac=(0.4, "", "below this is at the frame"),
    )
    observables = dict(
        digits=Obs("list", "", "digit of each rod (left to right; a 2-over-5 abacus goes up to 15 per rod)"),
        value=Obs("int", "", "the number read as decimal places (a rod above 9 still adds by its place value)"),
        canonical=Obs("bool", "", "every rod at most 9"),
        midway=Obs("int", "", "beads stopped half way (15 %-85 % of the travel)"),
        text=Obs("str", "", "the digits as a string (rods above 9 in square brackets)"),
        last_change_time=Obs("float", "s", "time of the last change in the reading, -1 when none"),
    )

    def setup(self, info):
        p = self.p
        js = info["beads"]
        js = list(js.values()) if isinstance(js, dict) else list(js)
        per = p["lower"] + p["upper"]
        if len(js) != p["rods"] * per:
            raise BindingError(
                f"behaviour {self.name} (AbacusValue): needs {p['rods']} x {per} = {p['rods'] * per} joints, {len(js)} bound"
            )
        self.lo = np.array([j["range"][0] for j in js])
        self.span = np.array([j["range"][1] - j["range"][0] for j in js])
        if np.any(self.span <= 0):
            raise BindingError(f"behaviour {self.name} (AbacusValue): some bead joints have no travel range")
        self.on = np.zeros(len(js), bool)
        self.w = np.array(([1] * p["lower"] + [5] * p["upper"]) * p["rods"])
        self.s.update(
            digits=[0] * p["rods"], value=0, canonical=True, midway=0, text="0" * p["rods"], last_change_time=-1.0
        )
        self._eval(np.array([j["pos"] for j in js]), -1.0)

    def capture_state(self):
        import copy

        return dict(s=copy.deepcopy(self.s), on=self.on.copy())

    def restore_state(self, st):
        import copy

        self.s.clear()
        self.s.update(copy.deepcopy(st["s"]))
        self.on = st["on"].copy()

    def _eval(self, q, t):
        p, s = self.p, self.s
        f = (q - self.lo) / self.span
        self.on = np.where(self.on, f > p["off_frac"], f > p["on_frac"])
        per = p["lower"] + p["upper"]
        d = (self.on * self.w).reshape(p["rods"], per).sum(1)
        digits = [int(v) for v in d]
        unit = p["unit_rod"] % p["rods"]
        value = int(sum(v * 10 ** (unit - i) for i, v in enumerate(digits) if i <= unit))
        if digits != s["digits"] and t >= 0:
            s["last_change_time"] = t
        s["digits"], s["value"] = digits, value
        s["canonical"] = all(v <= 9 for v in digits)
        s["midway"] = int(np.count_nonzero((f > 0.15) & (f < 0.85)))
        s["text"] = "".join(str(v) if v <= 9 else f"[{v}]" for v in digits)

    def step(self, inp, dt):
        b = inp["beads"]
        self._eval(np.fromiter((b.values() if isinstance(b, dict) else b), float), inp["t"])


# ---------------------------------------------------------------- binding helpers (prefixes default to the published names)
ABACUS_RODS, ABACUS_LOWER, ABACUS_UPPER = 13, 5, 2


def bindings_abacus(P="abacus_hardwood", name="abacus"):
    """Abacus reading: the bead joints '<P>_rNN_lK' / '<P>_rNN_uK' in rod order (lower then upper beads)."""
    beads = [
        f"{P}_r{i:02d}_{d}{k}"
        for i in range(ABACUS_RODS)
        for d, n in (("l", ABACUS_LOWER), ("u", ABACUS_UPPER))
        for k in range(n)
    ]
    return [
        dict(
            name=name,
            type="AbacusValue",
            bind=dict(beads=beads),
            params=dict(rods=ABACUS_RODS, lower=ABACUS_LOWER, upper=ABACUS_UPPER),
        )
    ]


def bindings_bean_sorter(
    beans,
    P="bean_sorter_drawers",
    drawers=("sorter_drawer_small", "sorter_drawer_medium", "sorter_drawer_large"),
    name="sorter",
    regions=None,
    class_prefix=None,
):
    """Bean sorter: the crank's ratchet and the count of beans per drawer. beans: {name: body}; drawers: instance prefixes of the
    three drawers (small, medium, large; each drawer's body is '<prefix>_drawer'); regions / class_prefix: as in the sorter's meta
    (behaviors[1].params), which this copies when not given."""
    frames = dict(s=f"{drawers[0]}_drawer", m=f"{drawers[1]}_drawer", l=f"{drawers[2]}_drawer", body=f"{P}_body")
    return [
        dict(
            name=f"{name}_crank",
            type="Ratchet",
            bind=dict(joint=f"{P}_drum", limit=f"{P}_drum"),
            params=dict(teeth=12, backlash=1.0),
        ),
        dict(
            name=f"{name}_bins",
            type="RegionCount",
            every_s=0.05,
            bind=dict(frames=frames, items=dict(beans)),
            params=dict(regions=dict(regions or {}), class_prefix=dict(class_prefix or {})),
        ),
    ]

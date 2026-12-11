"""The hand-crank ceiling clothes airer (balcony).

    CrankLift   read-only: rod heights, crank turns, at top / bottom, how many items hang on each rod. The linkage and the
                self-locking are equality constraints and dry friction in the asset (real physics).
"""
import math

import numpy as np

from roboaide.behaviors.core import Behavior, In, Obs, register


@register
class CrankLift(Behavior):
    """Readings of a hand-crank lifting airer: rod heights, crank turns, all the way up / down, items hanging on each rod (an item's
    body within a band under the rod). Read-only, applies no force."""
    every = 25
    contract = "The crank is a hinge joint; each rod has a slide joint (down is positive) and a frame at the rod's middle (z along the rod)."
    inputs = dict(crank=In("joint_pos", "crank"), rods=In("joint_pos", "{rod: slide joint}", many=True), mids=In("frame_pose", "{rod: rod middle frame}", many=True),
                  items=In("body_pose", "{item: body} (hangers, clothes)", required=False, many=True))
    params = dict(z_top=(2.28, "m", "rod height at the top"), half_len=(0.55, "m", "rod half length (for counting items)"),
                  below=(0.75, "m", "items this far below a rod count as hanging on it"))
    observables = dict(rod_height_m=Obs("dict", "m", "{rod: height above the floor}"), turns=Obs("float", "turns", "crank turns since the start (lowering is positive)"),
                       at_top=Obs("bool", "", "all rods up"), at_bottom=Obs("bool", "", "all rods down"), items_on_rod=Obs("dict", "", "{rod: items hanging}"))

    def setup(self, info):
        self.c0 = float(info["crank"]["qpos0"])
        self.rng = {k: v["range"] for k, v in info["rods"].items()}
        self.s.update(rod_height_m={}, turns=0.0, at_top=True, at_bottom=False, items_on_rod={})

    def step(self, inp, dt):
        s, p = self.s, self.p
        s["turns"] = (inp["crank"] - self.c0) / (2 * math.pi)
        hs, top, bot = {}, True, True
        for k, q in inp["rods"].items():
            hs[k] = p["z_top"] - q
            lo, hi = self.rng[k]
            top &= q < lo + 0.01
            bot &= q > hi - 0.01
        s["rod_height_m"], s["at_top"], s["at_bottom"] = hs, top, bot
        cnt = {k: 0 for k in inp["mids"]}
        for it in (inp.get("items") or {}).values():
            x = np.asarray(it[0], float)
            for k, (c, R) in inp["mids"].items():
                d = x - np.asarray(c)
                ax = np.asarray(R)[:, 2]                       # the frame's z axis runs along the rod
                along = float(d @ ax)
                perp = d - ax * along
                if abs(along) < p["half_len"] and math.hypot(perp[0], perp[1]) < 0.10 and -p["below"] < perp[2] < 0.10:
                    cnt[k] += 1
                    break
        s["items_on_rod"] = cnt


AIRER = dict(z_top=2.58)                # the asset's spec: top height (m)



"""Hand-soap pump with a twist lock (a registered behaviour type).

The head is a real spring-loaded slide and the collar a real hinge with a blocked sector; the behaviour only meters the product
along the measured stroke and opens the visible stream at the outlet.
"""

import math

import numpy as np

from robocare.behaviors.core import Behavior, In, Obs, Out, register

UNLOCK_DEG = 61.0  # the collar's lug leaves the blocked sector at this angle
STROKE_START_M = 0.0026  # dead travel before the valve opens
RESET_M = 0.0006  # the head counts as returned below this travel


@register
class S04HandSoap(Behavior):
    fields = ("liquid",)
    inputs = dict(
        press=In("joint_pos", "spring-loaded dispenser slide"),
        twist=In("joint_pos", "rotating selector and mechanical lug"),
        outlet=In("frame_pose", "dispenser nozzle"),
    )
    outputs = dict(stream=Out("visible", "short stream at the dispenser outlet"))
    params = dict(
        refill_l=(0.25, "L", "initial sealed reservoir"),
        displacement_l=(0.00125, "L", "nominal displaced volume for a complete stroke"),
    )
    observables = dict(
        locked=Obs("bool", "", "selector at the physical blocked sector"),
        dispensed_l=Obs("float", "L", "total issued product"),
        remaining_l=Obs("float", "L", "product in the sealed bottle"),
        stroke_mm=Obs("float", "mm", "measured travel"),
        flowing=Obs("bool", "", "product currently leaving the spout"),
        receiver=Obs("str", "", "liquid receiver"),
    )

    def setup(self, info):
        self._outlet_body = info["outlet"].get("body")
        self.limit = float(info["press"]["range"][1])
        self.s.update(
            locked=True,
            dispensed_l=0.0,
            remaining_l=self.p["refill_l"],
            stroke_mm=0.0,
            flowing=False,
            receiver="",
            _highest=0.0,
        )
        return dict(stream=False)

    def step(self, inp, dt):
        s = self.s
        q = float(np.clip(inp["press"], 0, self.limit))
        lock = inp["twist"] < math.radians(UNLOCK_DEG)
        if q < RESET_M:
            s["_highest"] = 0.0
        highest = max(s["_highest"], q)
        advanced = max(0.0, highest - max(s["_highest"], STROKE_START_M))
        s["_highest"] = highest
        dose = (
            0.0 if lock else min(s["remaining_l"], self.p["displacement_l"] * advanced / (self.limit - STROKE_START_M))
        )
        if dose > 1.0e-9:
            caught = self.f["liquid"].stream(
                np.asarray(inp["outlet"][0]), dose, kind="soap", outlet_body=self._outlet_body
            )
            s.update(dispensed_l=s["dispensed_l"] + dose, remaining_l=s["remaining_l"] - dose, receiver=caught or "")
        old = s["flowing"]
        s.update(locked=lock, stroke_mm=1000 * q, flowing=dose > 1.0e-9)
        return dict(stream=s["flowing"]) if s["flowing"] != old else None

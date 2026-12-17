"""Check independent brake release and restored shoe contact on the empty chair."""
import numpy as np

from benchmark.services.measure import mask
from roboaide.physics import contacts

from .care import guarded
from .checks import Monitor, device

SCENE_STATE = "shower_seat"
SETUP = {"settle_s": .8}


class Brakes(Monitor):
    def __init__(self, b, setup):
        super().__init__(b, setup)
        self.state["heading"] = b.data.body("wheelchair_frame_r").xquat.tolist()
        self.state["origin"] = b.data.body("wheelchair_frame_r").xpos.tolist()
        self.pairs = [(mask(b.model, "wheelchair_shoe_" + s),
                       mask(b.model, "wheelchair_wheel_" + s)) for s in "rl"]

    def check(self, b):
        s = device(b, "wheelchair")
        frame = b.data.body("wheelchair_frame_r")
        self.veto(not (s["brake_l"] or s["brake_r"]) or np.linalg.norm(frame.xpos - self.state["origin"]) > .04
                  or np.linalg.norm((b.data.body("p_root").xpos - frame.xpos)[:2]) < .40)
        self.veto(abs(frame.xquat @ self.state["heading"])<.9998)
        table = contacts.table(b.model, b.data)
        clamped = []
        for side, (shoe, wheel) in zip("rl", self.pairs):
            force = sum(float(table.normal(i)) for i in table.rows_between(shoe, wheel) if table.active[i])
            clamped.append(bool(s["brake_" + side] and force > 2.))
            self.readings[side + "_N"] = force
        self.veto(not any(clamped))
        for i, side in enumerate("rl"):
            release = s[f"brake_{side}_deg"] < 9 and self.readings[side + "_N"] < .1 and clamped[1-i]
            if self.hold(b, side, release, .20):
                self.readings["released_" + side] = True
        return all(clamped) and all(self.readings.get("released_" + side) for side in "rl")


@guarded
def begin(b, setup):
    return Brakes(b, setup)

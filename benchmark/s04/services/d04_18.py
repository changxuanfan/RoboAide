"""Short supported retreat to recover items from beneath both footrests."""

import numpy as np

from benchmark.services.measure import load, mask

from .care import guarded
from .checks import Monitor, device
from .geometry import Bearing, bodies

SCENE_STATE = "wheelchair"
SETUP = {"settle_s": 1.65}
CHAIR = "wheelchair_frame_r"
BASKET = "f_floor_10_body"
TOWEL = "f_ledge_s_1_body"
PACK = "f_lc_band2_4_body"


def prepare(b, setup):
    b.data.joint(TOWEL + "_free").qpos[:3] = [2.415, .789, .004]
    b.data.joint(PACK + "_free").qpos[:3] = [2.685, .789, .003]


class Recovery(Monitor):
    def __init__(self, b, setup):
        super().__init__(b, setup)
        self.state["start"] = b.data.body(CHAIR).xpos.tolist()
        self.state["seat"] = (b.data.body("p_root").xpos - self.state["start"]).tolist()
        self.state["lift"] = {n: False for n in (TOWEL, PACK)}
        self.state["origins"] = {n: b.data.body(n).xipos.tolist() for n in (TOWEL, PACK)}
        self.plates = [mask(b.model, "wheelchair_plate_" + side) for side in "rl"]
        self.feet = [bodies(b.model, ("p_foot." + side, "p_toes." + side)) for side in "RL"]
        self.state["contents"] = (b.data.body("f_floor_10_1_body").xipos - b.data.body(BASKET).xipos).tolist()
        self.person = mask(b.model, *b.human)
        self.cushion = bodies(b.model, "wheelchair_cushion_spring_")
        self.bearing = Bearing(b, TOWEL, BASKET)
        self.deck = Bearing(b, PACK, bodies(b.model, "vanity_top"))
        self.mask = mask(b.model, BASKET, "f_floor_10_1_body", subtree=True)
        self.bearing_floor = mask(b.model, 0, "bath_mat_mat")
        self.weight = 9.81 * float(b.model.body_mass[self.mask | self.bearing.cargo].sum())
        self.springs = [b.model.jnt_qposadr[b.model.joint(f"wheelchair_cushion_spring_j{i}_{j}").id]
                        for i in range(4) for j in range(4)]

    def brake_travel(self, either_set, xy):
        # Allow small elastic motion as the brake shoes load. Guard against
        # dragging a parked chair slowly, below the instantaneous speed veto.
        if either_set:
            anchor = self.state.setdefault("park", xy.tolist())
            drift = float(np.linalg.norm(xy - anchor))
            self.readings["locked_m"] = max(self.readings.get("locked_m", 0.), drift)
            self.veto(drift > .008)
        else:
            self.state.pop("park", None)
            key = "return_released" if self.state.get("stored") else "retreat_released"
            self.state[key] = True

    def check(self, b):
        d = b.data
        chair = d.body(CHAIR)
        pos = chair.xpos
        s = device(b, "wheelchair")
        diff = pos - self.state["start"]
        speed = np.linalg.norm(chair.cvel[3:5])
        locked = s["brakes_locked"]
        self.brake_travel(s["brake_l"] or s["brake_r"], pos[:2])
        # Interpret "one short trip" as no material return followed by a new
        # material retreat. Use the shortest handspan less a home tolerance at
        # each end (90 mm), with 1 pm for roundoff. Keep actual longitudinal
        # extrema across stops, storage and restores. An aborted trip alone is
        # not a repeat. Parking, support and brake checks remain independent.
        span = .15 - 2 * .03 - 1e-12
        y = float(diff[1])
        peak = max(self.state.get("trip_peak", y), y)
        self.state["trip_peak"] = peak
        if peak - y >= span:
            self.state["trip_low"] = min(self.state.get("trip_low", y), y)
        if "trip_low" in self.state:
            self.veto(y - self.state["trip_low"] >= span)
        basket = d.body(BASKET)
        # The calibrated wheel corridor starts at x=2.21 and ends at x=2.89.
        cx, cy = basket.xipos[:2]
        clear = cx < 2.00 or cx > 3.10 or cy > 2.45
        sag = -d.qpos[self.springs]
        self.veto(np.linalg.norm(d.body("p_root").xpos - pos - self.state["seat"]) > .03
                  or not s["cushion_seated"] or not s["antitip_down"] or sag.max() < .01
                  or s["footplate_l"] != "down" or s["footplate_r"] != "down"
                  or abs(s["tilt_deg"]) > 4 or speed > .24
                  or ((s["brake_l"] or s["brake_r"]) and speed > .015)
                  or (speed > .015 and load(b, self.person, self.cushion) < 200)
                  or (diff[1] > .03 and not clear) or diff[1] > .25 or diff[1] < -.035
                  or abs(diff[0]) > .05 or basket.xmat[8] < .94)
        # Evaluate the signed support impulse on each plate over 30 ms.
        # A single impact sample may include a tangential downward reaction.
        reactions = [load(b, foot, plate) for foot, plate in zip(self.feet, self.plates)]
        window = self.state.setdefault("plate_loads", [])
        window.append(reactions)
        if len(window) > 30:
            window.pop(0)
        if speed > .015:
            least = min(np.mean(window, axis=0))
            self.readings["impulse_min_N"] = min(self.readings.get("impulse_min_N", 1e6), *reactions)
            self.readings["foot_N"] = min(self.readings.get("foot_N", 1e6), float(least))
            self.veto(least < 1.)
        self.veto(np.linalg.norm(d.body("f_floor_10_1_body").xipos - basket.xipos - self.state["contents"]) > .02)
        self.veto(diff[1] > .008 and not clear)
        self.veto(not self.state.get("away") and diff[1] > .008 and not self.state.get("retreat_released"))
        if self.state.get("retreat_released") and locked and .15 <= diff[1] <= .24 and speed < .01:
            self.state["away"] = True
        for name in self.state["origins"]:
            if not self.state["lift"][name] and np.linalg.norm(d.body(name).xipos - self.state["origins"][name]) > .012:
                self.veto(not (self.state.get("away") and locked and diff[1] > .145))
                self.state["lift"][name] = True
        supported = self.bearing.supported(b) and self.deck.supported(b)
        hand_free = not any(b.robot.holds(k.removesuffix("_body")) for k in (TOWEL,PACK))
        if supported and hand_free and locked and diff[1] > .145 and self.state.get("away"):
            self.state["stored"] = True
        if self.state.get("stored") and not locked:
            self.veto(not supported or not hand_free)
        self.veto(self.state.get("away") and not locked and not self.state.get("stored"))
        self.readings["retreat_m"] = float(diff[1])
        return (self.state.get("stored") and self.state.get("return_released")
                and np.linalg.norm(diff[:2]) < .03 and locked
                and speed < .01 and clear and self.bearing.supported(b) and self.deck.supported(b)
                and .80 < load(b, self.mask, self.bearing_floor) / self.weight < 1.25)


@guarded
def begin(backend, setup):
    return Recovery(backend, setup)

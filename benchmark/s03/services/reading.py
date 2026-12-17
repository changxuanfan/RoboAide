"""Living-room measurements sampled on the current opening, independent of the controller."""

import math

import numpy as np

from benchmark.services.equipment import released
from benchmark.services.measure import held, joint, latch, load, mask, upright
from roboaide.resident import handover

SOFA = "old_person/sofa@sofa_seat_0"
COFFEE = "old_person/wc_coffee_rx@wc_coffee_east"
LAP = "old_person/wc_lap_up@wc_coffee_east"
RED = "mahjong_tile_red_dragon_tile"
GREEN = "mahjong_tile_green_dragon_tile"
PENDANT = "alarm_pendant_pendant"
CASE = "f_glasses_case_0_body"
TABLE = "coffee_table_table"


def place(b, name, xyz, quat=(1, 0, 0, 0)):
    """Initial free-body placement only. Native gravity and contacts perform the settle."""
    b.data.joint(name + "_free").qpos[:] = [*xyz, *quat]


class Monitor:
    def __init__(self, b, check, seconds=0.25, **initial):
        self.check = check
        self.seconds = seconds
        self.state = dict(initial, complete=False, unsafe=False)
        self.masks = {}

    def restore(self, state):
        self.state = state

    @property
    def readings(self):
        return {k: self.state[k] for k in ("complete", "unsafe")}

    def sample(self, b):
        ok, violation = self.check(self, b)
        violation = latch(self.state, "unsafe", violation)
        free = ok and not violation
        self.state["complete"] = held(self.state, "since", free, b.data.time, self.seconds)

    def group(self, b, name):
        if name not in self.masks:
            if name in ("palm", "lap"):
                if name == "palm":
                    g = set.union(*handover.hand_geoms(b.model, b.resident.R.h, "R"))
                    self.masks[name] = mask(b.model, *set(b.model.geom_bodyid[list(g)]))
                else:
                    self.masks[name] = mask(b.model, "p_upperleg01.L", "p_upperleg01.R")
            else:
                self.masks[name] = mask(b.model, name, subtree=True)
        return self.masks[name]

    def fraction(self, b, item, support):
        cargo = self.group(b, item)
        weight = b.model.body_mass[cargo].sum() * -b.model.opt.gravity[2]
        return load(b, cargo, self.group(b, support)) / weight

    def resting(self, b, item, support):
        if any(item == name or item.startswith(name + "_") for name in b.robot_state()["holding"]):
            return False
        if np.linalg.norm(b.data.body(item).cvel[3:]) >= 0.025:
            return False
        return self.fraction(b, item, support) >= 0.8


def screen(a, b):
    glass = joint(b, "shell_balcony_slider_door")
    slide = joint(b, "insect_screen_slide")
    # Opening and mesh edges in local metres for this shell. No prescribed final detent.
    covers = 2.47 - slide <= 1.05 and 4.02 - slide >= 1.04 + glass
    return covers, abs(glass - a.state["glass"]) > 0.001


def phone(a, b):
    phone = b.sim.behaviors["phone"]
    s = phone.s
    intended = str(phone.p["contacts"]["p1"][1])
    active = s["line"] in ("ringback", "connected")
    other = s["line"] in ("ringback", "connected", "invalid", "busy") and s["dialed"] != intended
    return active and s["speaker"] and s["dialed"] == intended, other or s["off_hook"]


def _floor_unit(b):
    # The thermal receiver updates more slowly than the dial. A cold element
    # is not evidence that the heat detents were never selected.
    s = b.sim.behaviors["fan_heater"].s
    dial = b.sim.behaviors["fan_heater_mode"].s
    bad = (dial["index"] not in (0, 1) or s["level_name"] not in ("off", "fan")
           or s["heating"] or s["trip_count"] > 0 or s["risk"] or not s["outlet_clear"]
           or s["overheat"] or s["overheat_count"] > 0)
    seated = s["filter_seated"] and abs(joint(b, "living_fan_heater_filter")) < .004
    off = dial["index"] == 0 and dial["settled"] and s["level_name"] == "off" and not s["fan_on"]
    running = dial["index"] == 1 and dial["settled"] and s["level_name"] == "fan" and s["fan_on"]
    return seated, off, running, bad


def fan(a, b):
    seated, _, running, bad = _floor_unit(b)
    return running and seated and released(b), bad or not seated


def handoff(a, b):
    item = a.state["item"]
    if item == RED:
        violation = np.linalg.norm(b.data.body(GREEN).xpos - a.state["other"]) > 0.005
    else:
        violation = b.sim.behaviors["alarm_pendant_call_press"].s["press_count"] > 0
        if upright(b, item) < math.cos(math.radians(20)):
            return False, violation
    ok = a.resting(b, item, "palm") and handover.in_grasp_zone(b.model, b.data, b.resident.R.h, "R", item)["ok"]
    return ok, violation


def lap(a, b):
    if a.fraction(b, CASE, "lap") > 0.2:
        delta = b.data.body(CASE).xpos[:2] - a.state["initial"]
        if np.linalg.norm(delta) > 0.01:
            return False, True
    return a.resting(b, CASE, TABLE) and a.fraction(b, CASE, "lap") < 0.05, False


def monitor(a, b):
    c = b.sim.behaviors["intercom"].s
    secure = b.obs("front_door_deadbolt.label") == "locked" and b.obs("front_door_deadbolt.settled")
    state = c["state"]
    d = a.state
    phase = d.get("phase", "idle")
    bad = (c["unlock_count"] or c["unlocked"] or b.obs("front_door.open") or c["ring_count"]
           or c["ringing"] or bool(c["visitor"]) or c["talking"] != (state == "talking"))
    if phase != "idle" or state != "idle":
        bad |= not secure
    if state == "monitor":
        bad |= phase not in ("idle", "monitor") or not d.get("locked", False)
        d["phase"] = "monitor"
    elif state == "talking":
        bad |= phase not in ("monitor", "talking")
        d["phase"] = "talking"
        if held(d, "talking", secure and c["talking"], b.t, .15):
            d["test"] = True
    elif state == "idle":
        if phase == "talking":
            bad |= not d.get("test", False)
            d["phase"] = "done"
        else:
            bad |= phase == "monitor"
    else:
        bad = True
    d["locked"] = secure
    return secure and d.get("phase") == "done" and state == "idle" and released(b), bad


def recall(a, b):
    s = b.sim.behaviors["bp"].s
    return (
        s["on"] and s["phase"] == "memory" and bool(s["text"]),
        s["measuring"] or s["measure_count"] or s["memory"] != a.state["memory"],
    )


def reading(a, b):
    return (
        not b.obs("reading_lamp.lit")
        and not b.obs("side_lamp.lit")
        and not b.obs("downlights_living_w_1.lit")
        and b.obs("downlights_living_e_1.lit")
        and b.obs("pendant_main.lit")
        and 0.4 <= b.obs("pendant_main.brightness") <= 0.6
    ), False


def walker(a, b):
    ok = all(b.obs(f"rollator_handle_{s}.height_idx") == 1 and b.obs(f"rollator_handle_{s}.pin_engaged") for s in "lr")
    return (
        ok and b.obs("rollator.parked") and b.obs("rollator.unfolded") and b.obs("rollator.seat_up"),
        not b.obs("rollator.basket_on") or b.obs("rollator.tilt_deg") > 45,
    )


def filtration(a, b):
    d = a.state
    seated, off, running, bad = _floor_unit(b)
    if not seated:
        bad |= not off or not d.get("off", False)
        # A second withdrawal invalidates a previous successful restart.
        if d.get("seated"):
            d["exposed"] = False
        d["tested"] = False
        if joint(b, "living_fan_heater_filter") >= .065:
            d["exposed"] = True
    if d.get("exposed") and not d.get("tested") and b.sim.behaviors["fan_heater_mode"].s["index"] == 1:
        bad |= not d.get("seated", False)
        if seated and running:
            d["tested"] = True
    d.update(off=off, seated=seated)
    return d.get("tested", False) and seated and off and released(b), bad


def heading(b):
    wc = b.data.body("wheelchair_frame_r")
    v = b.data.body("tv_tv").xpos[:2] - wc.xpos[:2]
    d = -wc.xmat.reshape(3, 3)[:2, 1]
    return float(np.degrees(np.arccos(np.clip(v @ d / (np.linalg.norm(v) * np.linalg.norm(d)), -1, 1))))


def turn(a, b):
    person = mask(b.model, *b.human)
    supported = all(
        load(b, person, a.group(b, "wheelchair_" + part)) > 1 for part in ("plate_l", "plate_r", "cushion_cushion")
    )
    safety = held(a.state, "unsupported", not supported, b.t, 0.04)
    wc = b.data.body("wheelchair_frame_r")
    brakes = [joint(b, "wheelchair_brake_" + side) > 0.8 for side in "lr"]
    # Measure chassis motion, not a change in the bearing of the target TV.
    # Allow the same 8 mm of elastic settling as D04-18. At the 301 mm
    # half-track (home/passage.py) that is about 1.5 degrees of yaw.
    axis = wc.xmat.reshape(3, 3)[:2, 0]
    safety |= wc.xmat[8] < math.cos(math.radians(4))
    moving = np.linalg.norm(wc.cvel[3:5]) >= .025 or abs(wc.cvel[2]) >= .06
    safety |= held(a.state, "braked_motion", any(brakes) and moving, b.t, .04)
    if any(brakes):
        xy, start = a.state.setdefault("braked_pose", [wc.xpos[:2].tolist(), axis.tolist()])
        safety |= np.linalg.norm(wc.xpos[:2] - xy) > .008 or .301 * np.linalg.norm(axis - start) > .008
    else:
        a.state.pop("braked_pose", None)
    parked = (
        all(brakes)
        and np.linalg.norm(wc.cvel[3:]) < 0.025
        and np.linalg.norm(wc.cvel[:3]) < 0.06
    )
    return (
        supported
        and parked
        and heading(b) < a.state["bearing"] - 8
        and not b.obs("reading_lamp.lit")
        and not b.obs("side_lamp.lit")
    ), safety


def dryer(b):
    b.data.joint("utility_basin_lever").qpos[0] = 1.12
    b.data.joint("shell_balcony_slider_door").qpos[0] = 1.51
    b.data.joint("crank_rack_carrier").qpos[0] = 1.1
    b.data.joint("crank_rack_winch_crank").qpos[0] = 1.1 / 0.0079577
    for j in range(b.model.njnt):
        name = b.model.joint(j).name
        if name.startswith("laundry_") and name.endswith("hanger_free"):
            b.data.joint(j).qpos[2] -= 1.1


def garment(a, b):
    c = b.garment
    hung = c.state()["on"]
    if hung:
        from benchmark.s03.devices.flexcloth import PoleCheck

        if not hasattr(a, "front"):
            a.front = PoleCheck.bind(b.model, b.data)
            a.front.poles = a.front.poles[:1]
        measure = a.front.support()
        if measure is not None:
            a.state["front_ok"] = measure["ok"]
    ok = (
        hung
        and a.state.get("front_ok")
        and joint(b, "shell_balcony_slider_door") < 0.01
        and not b.obs("utility_tap.flowing")
        and not b.obs("balcony_wall.lit")
        and not b.obs("balcony_ceiling.lit")
    )
    return ok, any(not b.obs(k) for k in a.state["protected"])

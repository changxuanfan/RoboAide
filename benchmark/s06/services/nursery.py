"""Service-specific observations from the simulated nursery, independent of the controller."""
import copy
import math

import mujoco
import numpy as np

from .. import pacifier


def prepare(b, setup):
    if setup.get("clear_chair"):
        for name, pos in pacifier.COMMON.items():
            pacifier.stage(b.model, b.data, name, pos)
    if setup.get("empty_warmer"):
        b.data.joint("bottle_warmer_dial").qpos[0] = math.pi / 3
    for name, liters in setup.get("water", {}).items():
        b.sim.command(name, "fill", liters=liters, temp_c=20.)
    mujoco.mj_forward(b.model, b.data)


class Monitor:
    """Measure the current result and retain only consequential history."""

    def __init__(self, b, setup):
        self.setup = setup
        self.state = {"complete": False, "unsafe": False}
        self.initialize(b)
        self.order = None
        if getattr(b, "family_key", None):
            from ..sequence import Sequence
            if setup.get("service") != b.family_key:
                raise ValueError("Opening and observer do not match")
            self.order = Sequence(b)
        self.sample(b)
        if self.state["complete"] or self.state["unsafe"]:
            raise ValueError("Invalid nursery start")

    def initialize(self, b):
        pass

    @property
    def readings(self):
        return {k: self.state[k] for k in ("complete", "unsafe")}

    def restore(self, state):
        self.state = copy.deepcopy(state)

    def held(self, b, key, condition, duration):
        if not condition:
            self.state.pop(key, None)
            return False
        return b.t - self.state.setdefault(key, b.t) >= duration - 1e-9

    def sample(self, b):
        ok, bad = self.evaluate(b)
        if getattr(self, "order", None):
            ok, bad = self.order.check(self, b, ok, bad)
            bad |= bool(b.family.history.bad)
        self.state["unsafe"] |= bool(bad)
        if getattr(self, "order", None) and self.state["unsafe"]:
            ok = False
        self.state["complete"] = self.held(b, "since", ok, self.setup.get("hold", .25))


class Device(Monitor):
    def initialize(self, b):
        self.kind = self.setup["device"]
        if self.kind == "chair":
            self.pillow = b.data.body("nursing_pillow_body").xpos.copy()
        elif self.kind == "mobile":
            self.angle = float(b.data.joint("mobile_hanger").qpos[0])
        elif self.kind == "pail":
            self.lid = b.model.body("diaper_pail_lid_body").id
            self.dof = int(b.model.joint("diaper_pail_lid").dofadr[0])
        elif self.kind == "line":
            self.initial = b.obs("dispenser_tank.volume_l")
            self.tray = b.obs("dispenser_tray.volume_l")
            self.spill = b.obs("@liquid.spilled_l")

    def evaluate(self, b):
        obs, d = b.obs, b.data
        if self.kind == "chair":
            steady = abs(obs("glider.glide_mm")) < 3 and abs(d.joint("glider_glide").qvel[0]) < .01
            lock = obs("glider.locked") and d.eq_active[b.model.equality("glider_glide_lock").id]
            return lock and steady, np.linalg.norm(d.body("nursing_pillow_body").xpos - self.pillow) > .03
        if self.kind == "mobile":
            allowed = all(obs(k) for k in ("mobile.clamped", "mobile.knob_tight", "mobile.on_crib", "crib.secured"))
            running = obs("mobile.running") and not obs("mobile_button.pressed")
            return running and abs(d.joint("mobile_hanger").qpos[0] - self.angle) > .1, not allowed
        if self.kind == "warmer":
            off = obs("bottle_warmer.mode") == "off" and not obs("bottle_warmer.heat_on")
            return off and obs("bottle_warmer.ring") == "off", obs("steriliser_button.press_count") > 0
        if self.kind == "pail":
            open_lid = obs("diaper_pail.lid_deg") >= 32 and obs("diaper_pail.pedal_deg") > 8
            if self.held(b, "test", open_lid, .15):
                self.state["tested"] = True
            # An externally lifted lid would also drive the mechanically coupled pedal.
            directly_lifted = abs(d.qfrc_applied[self.dof]) > .0001
            directly_lifted |= np.linalg.norm(d.xfrc_applied[self.lid]) > .0001
            if np.any(b._rob):
                # The user explicitly forbids touching the lid. Include sleeping contacts
                # and exclude margin-only rows and flex sides with no robot geom.
                from roboaide.physics import contacts

                table = contacts.table(b.model, d)
                robot = (table.geom >= 0) & b._rob[np.maximum(table.geom, 0)]
                lid = table.body == self.lid
                directly_lifted |= np.any(lid & robot[:, ::-1] & (table.dist[:, None] <= 0))
            sealed = obs("diaper_pail.sealed") and obs("diaper_pail.pedal_deg") < 1.
            return self.state.get("tested", False) and sealed, directly_lifted or not obs("diaper_pail.linked")
        if self.kind == "line":
            flow = obs("dispenser.dispensing")
            gain = obs("dispenser_tray.volume_l") - self.tray
            loss = self.initial - obs("dispenser_tank.volume_l")
            retained = abs(gain - loss) < .00001 and abs(gain - obs("dispenser.by_mode")["room"]) < .00001
            if d.joint("dispenser_btn_room").qpos[0] > .001:
                self.state["key"] = self.state.get("key", 0.) + b.dt
            clear = (not flow and retained and gain >= .010 and not obs("dispenser.tray_full")
                     and self.state.get("key", 0.) <= 1.5)
            wrong = (obs("dispenser.child_lock_open") or obs("dispenser.hot_l") > 0
                     or obs("@liquid.spilled_l") > self.spill + 1e-7
                     or (flow and obs("dispenser.mode") != "room"))
            return clear, wrong
        raise ValueError(self.kind)

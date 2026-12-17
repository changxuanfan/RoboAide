"""Measure nursery equipment and loaded objects at the same time, regardless of action order."""

import mujoco
import numpy as np

from benchmark.services import measure
from roboaide.physics import contacts
from roboaide.resident import handover

from .nursery import Monitor
from .nursery import prepare as base_prepare

# These requests specify a closed lid at activation. D06-03 asks only
# for a loaded warmer, so it retains the ordinary completion check.
_CLOSED_START = {
    "D06-12", "D06-15", "D06-16", "D06-21", "D06-28", "D06-29",
    "X06-01", "X06-04", "X06-06", "X06-09",
}


def prepare(b, setup):
    m, d = b.model, b.data
    if setup.get("service") == "D06-12" and getattr(b, "family_key", None):
        b.set_switch("wipes_warmer_power", "on")
        b.set_switch("lotion_pump_lock", "on")
        d.joint("cart_wipes_flap").qpos[0] = 2.0
    if getattr(b, 'family_key', None) == 'D06-20':
        # Stack the toy plate on the existing puzzle, freeing a floor pocket
        # within the same chest. No object is removed or made non-colliding.
        plate, = [i for i in range(m.nbody) if m.body(i).name.startswith('chest_food_plate_')
                  and m.body_jntadr[i] >= 0 and m.jnt_type[m.body_jntadr[i]] == mujoco.mjtJoint.mjJNT_FREE]
        d.joint(int(m.body_jntadr[plate])).qpos[:3] = [1.25, .132, .264]
    if getattr(b, 'family_key', None) == 'D06-16':
        # Park the loaded hamper at the laundry area, not under the door swing.
        origin = int(m.body_jntadr[m.body('laundry_hamper_body').id])
        shift = np.array([2.10, 2.085]) - d.joint(origin).qpos[:2]
        for i in range(m.nbody):
            if m.body(i).name.startswith(('laundry_hamper_', 'hamper_old_sheet_', 'peg_sun_hat_')):
                j = int(m.body_jntadr[i])
                if j >= 0 and m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                    d.joint(j).qpos[:2] += shift
        # One parked cart, including all supplies, fits the recessed strip
        # between the dresser and wardrobe. Keep free roots and wheel joints.
        cart = int(m.body_jntadr[m.body('care_cart_cart').id])
        old = d.joint(cart).qpos[:2].copy()
        turn = np.array([[0., 1.], [-1., 0.]])
        rotation = np.array([2.**-.5, 0., 0., -2.**-.5])
        for i in range(m.nbody):
            if not m.body(i).name.startswith(('care_cart_', 'cart_')):
                continue
            j = int(m.body_jntadr[i])
            if j >= 0 and m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                pose = d.joint(j).qpos
                pose[:2] = [2.945, 3.335] + turn @ (pose[:2] - old)
                mujoco.mju_mulQuat(pose[3:], rotation, pose[3:].copy())
        d.joint('wardrobe_door_l').qpos[0] = .58
        d.joint('wardrobe_door_r').qpos[0] = .65
    if setup.get("cart_clear"):
        # Park the whole stocked cart to the east before the nappy drawer is used.
        for i in range(m.nbody):
            if m.body(i).name.startswith(("cart_", "care_cart_")):
                j = int(m.body_jntadr[i])
                if j >= 0 and m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                    d.joint(j).qpos[0] += .48
    if setup.get("open_wardrobe"):
        d.joint("wardrobe_door_r").qpos[0] = .65
    for name, value in setup.get("items", {}).items():
        j = m.body_jntadr[m.body(name).id]
        if j < 0 or m.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError(name)
        d.joint(j).qpos[:] = value
        d.joint(j).qvel[:] = 0
    base_prepare(b, setup)


class Routine(Monitor):
    def initialize(self, b):
        m, d = b.model, b.data
        self.goals = self.setup["outcomes"]
        self.actors = [m.body(k+"_root").id for k in ("ma", "mb")
                       if k == "ma" or not getattr(b, "family_key", None) or b.members]
        self.roots = d.xpos[self.actors].copy()
        self.palm = m.body("ma_wrist.R").id
        self.origin = d.xpos[self.palm].copy()
        self.hand = np.array([m.body(i).name.endswith(".R") and m.body(i).name.startswith(
            ("ma_finger", "ma_metacarpal", "ma_wrist")) for i in range(m.nbody)])
        self.infant = np.array([m.body(i).name.startswith("mb_") for i in range(m.nbody)])
        self.left = np.array([m.body(i).name.endswith(".L") and m.body(i).name.startswith(
            ("ma_finger", "ma_metacarpal", "ma_wrist")) for i in range(m.nbody)])
        self.receiving = self.setup.get("palm")
        if self.receiving:
            f = handover.sites(next(p for p in [b.resident, *b.members] if p.name == "mother").R.h, d)["receive.R"]
            self.site = measure.local(b, self.palm, f["pos"])
            self.site_axes = d.xmat[self.palm].reshape(3,3).T @ f["mat"]
            self.size = f["size"]
        self.groups = {}
        self.initial = {}
        for name, support in self.setup.get("land", {}).items():
            obj = m.body(name).id
            cargo = measure.mask(m, obj, subtree=True)
            if support == "hand":
                destination = self.hand
            else:
                destination = np.array([m.body(i).name.startswith(support) for i in range(m.nbody)])
            if not np.any(destination) or (cargo & destination).any():
                raise ValueError(name)
            self.groups[name] = (obj, cargo, destination, m.body_subtreemass[obj] * 9.81)
            self.initial[name] = d.xipos[obj].copy()
        if "cart" in self.goals:
            self.cart = m.body("care_cart_cart").id
            self.cart_position = d.xpos[self.cart].copy()
            self.supplies = np.array([i for i in range(m.nbody) if m.body(i).name.startswith("cart_")])
            self.cart_local = measure.local(b, self.cart, d.xpos[self.supplies])
        if getattr(b, "family_key", None) == "D06-25":
            self.supplies = self.supplies[m.body_rootid[self.supplies] == self.supplies]
            self.cart_local = measure.local(b, self.cart, d.xpos[self.supplies])
        self.moon_lit = bool(b.obs("night_light_lamp.lit"))
        self.startwater = b.obs("humidifier.water_l")
        self.ceiling = [f"downlight_{i}_fixed.lit" for i in range(6)]+["ceiling_main_fixed.lit"]
        self.bins = []
        for j in self.goals:
            if j == "toy":
                self.bins.append("toy_chest_lid")
            if j == "wardrobe":
                self.bins.append("wardrobe_door_r")
        self.state["met"] = {}

    def device(self, b, name):
        obs, d = b.obs, b.data
        if name == "packet_off":
            return abs(measure.joint(b, "cart_wipes_flap")) < .025, False
        if name == "pump_off":
            return obs("lotion_pump.locked"), obs("lotion_pump.dispensed_l") > 0
        if name == "wipes_off":
            return not obs("wipes_warmer.power_on") and obs("wipes_warmer.lid_shut"), obs("wipes_warmer.dry_on_s") > .001
        if name == "toy_shut":
            return obs("toy_chest_lid.open_frac") < .03, False
        if name == "wipes":
            powered = bool(obs("wipes_warmer.power_on"))
            shut = obs("wipes_warmer.lid_shut")
            unsafe = obs("wipes_warmer.dry_on_s") > .001
            if self.setup.get("service") in _CLOSED_START:
                previous = self.state.get("warmer_power", powered)
                unsafe |= powered and not previous and not shut
                self.state["warmer_power"] = powered
            return powered and obs("wipes_warmer.count") > 0 and shut, unsafe
        if name == "light":
            a = measure.joint(b, "changing_sconce_arm")
            return .44 <= a <= .83 and obs("changing_sconce_lamp.lit"), False
        if name == "pump":
            return not obs("lotion_pump.locked"), obs("lotion_pump.dispensed_l") > 0
        if name == "nappy":
            return (obs("changing_dresser.top_open_m") >= .20 and obs("changing_dresser.mid_closed")
                    and obs("changing_dresser.bottom_closed") and obs("changing_dresser.latched"),
                    not obs("changing_dresser.mid_closed") or not obs("changing_dresser.bottom_closed"))
        if name == "drawer":
            return (obs("feeding_cabinet_drawer_high_catch.open_frac") >= .50 and
                    abs(d.joint("feeding_cabinet_drawer_high").qvel[0]) < .015,
                    not obs("feeding_cabinet_drawer_low_catch.latched"))
        if name == "cool":
            return obs("ac_ac.on") and obs("ac_ac.mode") == "cool" and obs("ac_ac.setpoint_c") == 25 and obs("ac_ac.swing"), False
        if name == "warmer":
            return obs("bottle_warmer.mode") == "off" and not obs("bottle_warmer.heat_on"), False
        if name == "steriliser":
            return obs("steriliser.running") and obs("steriliser.hood_shut") and obs("steriliser.water_ok"), False
        if name == "mist":
            misting = obs("humidifier.misting")
            wrong = obs("humidifier.nozzle_to_target_deg") < 90 or obs("humidifier.distance_to_target_m") < 1.
            return (misting and obs("humidifier.mode") == "low" and obs("humidifier.tank_seated")
                    and obs("humidifier.water_l") < self.startwater,
                    misting and (wrong or obs("humidifier.mode") == "high"))
        if name == "white":
            return obs("white_noise.running") and obs("white_noise.watts") > 0, False
        if name == "moon":
            return obs("night_light_lamp.brightness") > .95 and obs("night_light_lamp.lit"), not obs("night_light_lamp.lit")
        if name == "floor":
            return not obs("floor_lamp_lamp.lit"), False
        if name == "mobile":
            return obs("mobile.running") and obs("mobile.on_crib"), not obs("mobile.clamped")
        if name == "wardrobe":
            return all(obs(f"wardrobe_door_{a}_catch.latched") for a in "lr"), False
        if name == "toy":
            return obs("toy_chest_lid.open_frac") > .88, False
        if name == "shade":
            south = all(obs(f"curtain_s_curtain_{a}.open_frac") < .12 for a in "ab")
            return south, any(obs(f"curtain_e_curtain_{a}.open_frac") < .95 for a in "ab")
        if name == "casements":
            return (all(obs(f"win_s06_e_handle{k}.label") == "locked" and
                        abs(obs(f"win_s06_e_sash{k}.open_frac")) < .015 for k in (0, 1)),
                    any(obs(f"win_s06_e_restrictor{k}.label") != "engaged" for k in (0,1)))
        if name == "packet":
            # A fully open 150-degree flap also leaves the packet accessible.
            return measure.joint(b, "cart_wipes_flap") >= 1.50, False
        if name == "cart":
            delta = d.xpos[self.cart]-self.cart_position
            relative = measure.local(b, self.cart, d.xpos[self.supplies])
            loose = np.linalg.norm(relative-self.cart_local, axis=1).max() > .04
            return -.50 <= delta[0] <= -.35 and abs(delta[1]) < .07, loose or abs(delta[2]) > .01
        if name == "ceiling":
            return all(obs(k) for k in self.ceiling), not all(obs(k) for k in self.ceiling)
        raise ValueError(name)

    def landing(self, b, name):
        m,d = b.model,b.data
        obj, cargo, destination, weight = self.groups[name]
        pos = d.xipos[obj]
        if name == "rattle_bunny_body":
            if self.held(b, "display", pos[2] >= .68, .50):
                self.state["shown"] = True
            if not self.state.get("shown"):
                return False
        j = int(m.body_jntadr[obj])
        if j < 0 or np.linalg.norm(d.joint(j).qvel[:3]) > .05:
            return False
        if name == self.receiving:
            local = (measure.local(b, self.palm, pos)-self.site) @ self.site_axes
            if np.any(abs(local) > self.size):
                return False
        if name == "clean_laundry_basket_body":
            delta = pos - self.initial[name]
            if not (.30 <= delta[0] <= .46 and abs(delta[1]) < .10):
                return False
        if name == "bottle_spare_a_body" and pos[2] > .72:
            return False
        if name in ("bottle_spare_a_body", "cup_bamboo_body", "clean_laundry_basket_body", "side_table_cup_lid"):
            if measure.upright(b, obj) < .94:
                return False
        if measure.load(b, cargo, destination) < .8*weight:
            return False
        # Signed support alone would accept a held article pressed into the target.
        t = contacts.table(m,d)
        for i in t.rows_between(cargo, ~cargo & ~destination):
            if t.active[i] and t.normal(i) > 1e-4:
                return False
        return True

    def evaluate(self, b):
        d = b.data
        bad = (np.max(np.linalg.norm(d.xpos[self.actors] - self.roots,axis=1)) > .025
               or not b.obs("crib.secured") and not self.setup.get("changing"))
        if self.receiving:
            bad |= np.linalg.norm(d.xpos[self.palm] - self.origin) > .03
        met = {}
        for name in self.goals:
            ok, violation = self.device(b, name)
            met[name] = bool(ok)
            bad |= bool(violation)
        if self.setup.get("changing"):
            t = contacts.table(b.model,d)
            active = sum(t.normal(i) for i in t.rows_between(self.left, self.infant) if t.active[i])
            bad |= active < .10
        for name in self.groups:
            met[name] = bool(self.landing(b,name))
        self.state["met"] = met
        return all(met.values()), bool(bad)

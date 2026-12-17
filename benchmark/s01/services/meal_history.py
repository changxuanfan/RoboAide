"""Secure the rolling table before a single, independently supported handoff."""
import numpy as np

from benchmark.services.equipment import released
from benchmark.services.measure import held
from roboaide.resident import handover

from .bedside_history import neighbors, skin
from .care import Monitor, offer, palm, position, resting
from .comfort import INITIAL as INITIAL
from .hand_rows import contact_loads
from .hand_rows import upward as load
from .trolley import brakes

SCENE_STATE = 'wheelchair'
OPTIONS = dict(lite=False, lighting_time='night', robot_pose='room_center')
SETUP = {'settle_s': .45}
BREAD, PLATE, TRAY = 'bread_roll_body', 'plate_small_body', 'tray_body_01_obj_00'
BOWL = 'fruit_bowl_bowl'
FRUIT = ('tangerine1_body', 'tangerine2_body')
PROTECT = ('egg_body', 'bowl_body', 'spoon_body', PLATE, BOWL, TRAY)


def prepare(b, setup):
    offer(b, 'wc_armrest_rx')


def light(b):
    m = b.sim.behaviors
    return [bool(m[n].s['lit']) for n in ('floor_lamp', 'lamp_bedside', 'ceiling_main', 'ceiling_entry', 'bed_head_light')]


def held_by_robot(b):
    return 'bread_roll' in b.robot_state()['holding']


class Meal(Monitor):
    fruit_allowed = False

    def start(self, b, setup):
        self.remember(b, *PROTECT, *FRUIT, BREAD, 'p_wrist.R')
        m = b.model
        hand, fingers = handover.hand_geoms(m, b.resident.R.h, 'R')
        self.hand = {m.body(m.geom_bodyid[i]).name for i in hand if 'wrist' not in m.body(m.geom_bodyid[i]).name}
        self.parts = {int(m.geom_bodyid[i]) for i in hand | fingers}
        self.weight = float(m.body(BREAD).mass[0]) * 9.81
        self.guard(resting(b, BREAD, PLATE) and resting(b, PLATE, TRAY) and all(resting(b, k, BOWL) for k in FRUIT))
        self.data.update(peaks=[0., 0., 0.], light=light(b), curtains=self.drapes(b), locked=False, moved=False, stable=False, choice=None,
                         sources={k: sorted(neighbors(b, k)) for k in FRUIT})

    @staticmethod
    def drapes(b):
        return [float(b.sim.behaviors[f'curtain_drape_{side}'].s['open_frac']) for side in 'lr']

    def measure(self, b):
        d = self.data
        locked = bool(brakes(b))
        self.guard(not skin(b) and light(b) == d['light'] and max(abs(x - y) for x, y in zip(self.drapes(b), d['curtains'])) < .01)
        for name in (*PROTECT, 'p_wrist.R'):
            self.fixed(b, name, .015)
        self.guard(resting(b, PLATE, TRAY))
        touching = neighbors(b, BREAD)
        self.guard(not (touching & b.human).difference(self.parts))
        self.guard(not touching.difference(self.parts, b.robot_bodies, {b.model.body(PLATE).id}))
        left = not resting(b, BREAD, PLATE)
        if (left or touching & b.robot_bodies or np.linalg.norm(position(b, BREAD) - d['initial'][BREAD]) > .005):
            self.guard(d['locked'] and locked)
            d['moved'] = True
        if d['moved']:
            self.guard(locked and b.data.xipos[b.model.body(BREAD).id, 2] > .63)
        bearing = load(b, BREAD, self.hand) / self.weight
        forces = contact_loads(b, BREAD, self.parts)
        d['peaks'] = [max(a, f) for a, f in zip(d['peaks'], forces)]
        # A conservative veto, not a calibrated local pressure estimate.
        self.guard(forces[0] < 1.2 * self.weight and forces[1] < .5 * self.weight)
        self.guard(bearing < 1.2 and not (touching & self.parts and touching & b.robot_bodies and bearing > 1.))
        received = (left and bearing >= .7 and not held_by_robot(b) and not touching.difference(self.parts) and palm(b, BREAD))
        if d['stable']:
            self.guard(received)
        for fruit in FRUIT:
            now = neighbors(b, fruit)
            changed = (bool(now & b.robot_bodies) or bool(now.difference(d['sources'][fruit]))
                       or np.linalg.norm(position(b, fruit) - d['initial'][fruit]) > .005 or not resting(b, fruit, BOWL))
            if changed:
                self.guard(self.fruit_allowed and d['stable'] and locked and received)
                if d['choice'] is None:
                    d['choice'] = fruit
                self.guard(d['choice'] == fruit and not now.intersection(b.human))
        d['stable'] = held(d, 'supported', received, b.data.time, .4)
        d['locked'] = locked
        fruit = d['choice']
        served = bool(fruit and resting(b, fruit, PLATE)) if self.fruit_allowed else fruit is None
        return locked and received and served and released(b)


class WithFruit(Meal):
    seconds = .5
    fruit_allowed = True

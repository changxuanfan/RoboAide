"""Leave the offered clip on the locked table before opening the top drawer."""
import numpy as np

from benchmark.services.equipment import released

from .bedside_history import neighbors
from .care import joint, offer, resting
from .comfort import INITIAL, Comfort
from .hat_permission import AXIS, DRAWER, LOWER, METER, counters
from .offered_start import seat
from .trolley import OPTIONS as CLEAR
from .trolley import top_drawer
from .withdrawal import Withdrawal

__all__ = ['INITIAL', 'SETUP', 'prepare', 'begin']

SCENE_STATE = 'wheelchair'
SETUP = {'settle_s': 1.25}
OPTIONS = dict(CLEAR, lighting_time='night')


def prepare(b, setup):
    offer(b, 'wc_cupped_rx')
    seat(b, 'oximeter', 'oximeter_base')


def thermometer_inside(b):
    if b.robot is not None and b.robot.holds('thermometer'):
        return False
    box = b.reg.regions['bedside_table/top_drawer']
    drawer = b.data.body(box['body'])
    item = b.model.body(METER)
    center = b.data.subtree_com[item.id]
    local = drawer.xmat.reshape(3, 3).T @ (center - drawer.xpos)
    return bool(np.all(local >= box['lo']) and np.all(local <= box['hi']))


class Clip(Withdrawal, Comfort):
    item = 'oximeter_base'
    prelocked = True
    key = 'oximeter'
    seconds = .5

    def start(self, b, setup):
        self.prepare_offer(b)
        self.data.update(axis=joint(b, AXIS), lower=joint(b, LOWER), readings=counters(b))

    def moved(self, b):
        return abs(joint(b, AXIS) - self.data['axis']) > .002

    def devices_idle(self, b):
        m = b.sim.behaviors
        clip = m['oximeter'].s
        self.guard(not any(clip[k] for k in ('on', 'press_count', 'reading_count', 'on_finger', 'measuring')))
        self.guard(counters(b) == self.data['readings'] and not any(m[k].s['measuring'] for k in ('thermo', 'thermometer')))
        self.guard(abs(joint(b, LOWER) - self.data['lower']) < .002 and not neighbors(b, METER).intersection(b.robot_bodies))

    def ready(self, b, d):
        self.guard(d['lamp'] or d['head'])
        self.devices_idle(b)
        self.guard(thermometer_inside(b))
        return self.accepted(b) and top_drawer(b) and resting(b, METER, DRAWER) and released(b)


begin = Clip

OPTIONS = dict(OPTIONS, robot_pose='door')

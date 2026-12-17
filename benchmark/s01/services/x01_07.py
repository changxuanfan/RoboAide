"""Ventilate the occupied room after washing, retaining access and privacy."""
from benchmark.home.service import configure

from .care import joint
from .x01_03 import LAMPS
from .x01_delivery import Delivery
from .x01_passage import Passage

# All three room circuits, plus the independent magnifier and night
# light. Keep the path circuit, not just an alternate dim light source.
OTHER = LAMPS + ('s04/bath_night_light', 's04/bath_magnifier')
SCENE_STATE = 'x01'
SETUP = {'settle_s': .6}


def prepare(b, setup):
    configure(b, setup, dict(opening={'s04/bath_door_door': [1.45]}, keep=['s04/bath_door_leaf']))


class Ventilation(Delivery):
    passage = True

    def configure(self, b):
        self.lane = Passage(b)
        self.guard(self.lane.clear(b, self.data))
        self.guard(abs(joint(b, 'window_lock')) < .05 and abs(joint(b, 'window_sash_in')) < .01)

    def ready(self, b, d):
        bath = b.home['worlds']['s04'].behaviors
        room = b.home['worlds']['s01'].behaviors
        opening = joint(b, 'window_sash_in')
        d.update(max_gap=max(d.get('max_gap', 0.), opening), fan=bath['s04/bath_fan'].s['running'],
                 lamps=[bath[k].s['lit'] for k in OTHER], drape=room['curtain_drape_l'].s['open_frac'])
        self.guard(d['max_gap'] < .1 and abs(joint(b, 'window_restrictor')) < .04)
        self.guard(abs(joint(b, 'window_screen')) < .01 and abs(joint(b, 'window_sash_out')) < .01)
        return (d['fan'] and not any(d['lamps']) and .045 < opening < .09
                and joint(b, 'window_lock') > 2.25 and .12 < d['drape'] < .43 and self.lane.clear(b, d))


begin = Ventilation

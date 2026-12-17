"""Keep the original picture and both aids. Prepare all three cues before delivery."""
from benchmark.services.equipment import released
from roboaide.resident import handover

from .bedside_history import root_neighbors, skin
from .care import Monitor, offer, palm
from .comfort import INITIAL as INITIAL
from .comfort import OPTIONS as OPTIONS
from .d01_27 import LEFT, RIGHT
from .hand_rows import contact_loads
from .hand_rows import upward as load
from .trolley import SETUP as SETUP

SCENE_STATE = 'wheelchair'
PHONE = 'keypad_phone_phone'


def prepare(b, setup):
    offer(b, 'wc_armrest_rx')


class Telephone(Monitor):
    seconds = .5

    def start(self, b, setup):
        self.remember(b, LEFT, RIGHT, 'p_wrist.R', 'wheelchair_frame_r')
        m = b.model
        hand, fingers = handover.hand_geoms(m, b.resident.R.h, 'R')
        self.palm = {m.body(m.geom_bodyid[i]).name for i in hand if 'wrist' not in m.body(m.geom_bodyid[i]).name}
        self.parts = {int(m.geom_bodyid[i]) for i in hand | fingers}
        self.weight = float(m.body_subtreemass[m.body(PHONE).id]) * 9.81
        tv = b.sim.behaviors['tv'].s
        self.data.update(ready=False, touched=False, picture=[tv['image'], tv['volume'], tv['channel']], commands=tv['command_count'])
        self.guard(tv['on'] and not tv['muted'] and tv['channel'] == 1)

    def measure(self, b):
        devices = b.sim.behaviors
        d, tv = self.data, devices['tv'].s
        self.guard(not skin(b))
        for name in d['initial']:
            self.fixed(b, name, .015)
        self.guard(not any(o.s.get('press_count', 0) for k, o in devices.items() if k.startswith('keypad_phone_')))
        self.guard(tv['on'] and [tv['image'], tv['volume'], tv['channel']] == d['picture'])
        self.guard(0 <= tv['command_count'] - d['commands'] <= 1)
        self.guard(devices['hearing_case_slots'].s['where'] == {'l': 'slot_l', 'r': 'slot_r'})
        d.update(muted=tv['muted'], aids=devices['hearing_case'].s['open'], lamp=devices['lamp_bedside'].s['lit'],
                 commands=tv['command_count'], upright=float(b.data.body(PHONE).xmat[8]))
        ready = bool(d['aids'] and d['lamp'] and d['muted'])
        near = root_neighbors(b, PHONE)
        if near.intersection(b.human):
            self.guard(d['ready'] and not near.intersection(b.human).difference(self.parts))
            d['touched'] = True
        if d['touched']:
            self.guard(ready)
        d['ready'] = ready
        forces = contact_loads(b, PHONE, self.parts)
        self.guard(forces[0] < self.weight * 1.2 and forces[1] < self.weight * .5)
        return (ready and d['touched'] and d['upright'] > .8 and not near.difference(self.parts)
                and load(b, PHONE, self.palm) >= self.weight * .7 and palm(b, PHONE) and released(b))


begin = Telephone

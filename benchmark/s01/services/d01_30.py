"""Put the writing supplies back in the drawers before lowering the light."""
from benchmark.services.equipment import released

from .bedside_history import root_neighbors, skin
from .care import joint, place, resting
from .comfort import INITIAL as INITIAL
from .comfort import Comfort
from .d01_20 import DRAWERS, PAPER, open_desk
from .trolley import OPTIONS as CLEAR
from .trolley import SETUP as SETUP
from .trolley import TABLE, brakes, on_table

SCENE_STATE = 'armchair'
OPTIONS = dict(CLEAR, lighting_time='night')
TAPE = 'adhesive_tape_body'
PHONE = 'keypad_phone_phone'


def prepare(b, setup):
    open_desk(b)
    place(b, 'adhesive_tape', [.226, -2.2, .746])
    place(b, 'keypad_phone', [.39, -2.18, .743, 1., 0., 0., 0.])
    b.data.joint('glasses_case_lid').qpos[0] = 1.52


class Retirement(Comfort):
    def start(self, b, setup):
        self.remember(b, PAPER, 'eyeglasses_frame_01_obj_00', TABLE)
        self.data.update(prior=False, changed=False, last=[joint(b, k) for k in DRAWERS])
        self.guard(all(on_table(b, k) for k in (TAPE, PHONE)) and max(self.data['last']) < -.14)

    def ready(self, b, d):
        for key in d['initial']:
            self.fixed(b, key, .025)
        self.guard(not any(v.s.get('press_count', 0) for k, v in b.sim.behaviors.items()
                           if k.startswith('keypad_phone_')))
        self.guard(not skin(b) and brakes(b))
        if not d['head']:
            self.guard(d['prior'])
            d['changed'] = True
        if d['changed']:
            self.guard(d['night'])
        d['prior'] = d['night']
        d.update(case=b.sim.behaviors['glasses_case'].s['closed'],
                 stored=[resting(b, TAPE, 'desk_E_drawer2_54'), resting(b, PHONE, 'desk_E_drawer1_33')],
                 drawers=[joint(b, k) for k in DRAWERS])
        for i, item in enumerate((TAPE, PHONE)):
            # Closing travel with a protruding item can briefly touch the fixed frame.
            if d['drawers'][i] > d['last'][i] + .00001:
                self.guard(b.model.body('desk_E_MICKE_109').id not in root_neighbors(b, item))
        d['last'] = d['drawers']
        return (released(b) and d['case'] and all(d['stored']) and all(q > -.01 for q in d['drawers'])
                and d['night'] and not d['head'])


begin = Retirement

OPTIONS = dict(OPTIONS, robot_pose='aisle_north')

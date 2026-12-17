"""Return the right instrument, leaving the neighboring case and drawers alone."""
from benchmark.services.equipment import released

from .bedside_history import skin
from .care import joint, place, resting
from .comfort import INITIAL as INITIAL
from .comfort import Comfort
from .hat_permission import AXIS, LOWER
from .trolley import OPTIONS as CLEAR
from .trolley import SETUP as SETUP
from .trolley import on_table

SCENE_STATE = 'semi'
OPTIONS = dict(CLEAR, lighting_time='night')
LEFT, RIGHT = 'hearing_aid_left_aid', 'hearing_aid_right_aid'
BASE, CABINET = 'hearing_aid_case_base', 'bedside_table_body_01_obj_00'


def prepare(b, setup):
    place(b, 'hearing_aid_right', [.258, -2.194, .747])


class Paired(Comfort):
    seconds = .5

    def start(self, b, setup):
        self.remember(b, LEFT, BASE, 'glasses_case_base')
        slots = b.sim.behaviors['hearing_case_slots'].s['where']
        self.guard(slots['l'] == 'slot_l' and slots['r'] not in ('slot_l', 'slot_r') and on_table(b, RIGHT))
        self.data.update(axes={a: joint(b, a) for a in (AXIS, LOWER, 'desk_PrismaticJoint_left',
                                                        'desk_PrismaticJoint_right', 'glasses_case_lid')})

    def ready(self, b, d):
        dev = b.sim.behaviors
        for name in d['initial']:
            self.fixed(b, name, .01)
        for axis, value in d['axes'].items():
            self.guard(abs(joint(b, axis) - value) < (.02 if axis == 'glasses_case_lid' else .003))
        loc = dev['hearing_case_slots'].s['where']
        d.update(pair=dict(loc), aids=dev['hearing_case'].s['open'])
        self.guard(not skin(b) and loc['l'] == 'slot_l' and (d['lamp'] or d['head']))
        self.guard(not dev['glasses_case'].s['open'])
        return (loc['r'] == 'slot_r' and d['aids'] and resting(b, BASE, CABINET)
                and all(resting(b, aid, BASE) for aid in (LEFT, RIGHT)) and released(b))


begin = Paired

OPTIONS = dict(OPTIONS, robot_pose='aisle_north')

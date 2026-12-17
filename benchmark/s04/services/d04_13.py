"""Raise the lid alone without changing the adjacent support rail."""
from benchmark.services.equipment import released
from benchmark.services.measure import joint
from roboaide.physics import contacts

from .checks import Monitor, device

SCENE_STATE = 'wheelchair'
SETUP = {'settle_s': .8}
OPTIONS = {'robot_pose': [3.05, 2.2, 180.]}


class Lid(Monitor):
    def check(self, b):
        rail = joint(b, 'wc_bar_fold_fold')
        latch = device(b, 'catch_wc_bar_fold_fold')['latched']
        self.veto(abs(rail - self.state.setdefault('rail', rail)) > .05
                  or self.state.setdefault('latched', latch) != latch)
        self.veto(abs(joint(b, 'toilet_seat')) > .05 or device(b, 'wc')['flush_count'])
        if joint(b, 'toilet_lid') <= 1.52 or abs(b.data.joint('toilet_lid').qvel[0]) >= .03 or not released(b):
            return False
        # A propped lid is not an unsupported endpoint. Only the toilet
        # assembly itself may touch it during the dwell.
        table = contacts.table(b.model, b.data)
        lid = b.model.body('toilet_lid').id
        for i, j in table.body[table.active]:
            if lid in (i, j) and not b.model.body(j if i == lid else i).name.startswith('toilet_'):
                return False
        return True


def begin(backend, setup):
    return Lid(backend, setup)

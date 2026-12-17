"""Engage every brake on the stationary occupied bed."""
from benchmark.services.equipment import released

from .care import Monitor, joint

SCENE_STATE = 'edge'
SETUP = {'settle_s': .45}


# The same idle travel limits as the unrequested sections in bed.Adjustment.
SUPPORT = {"bed_height": .002, "bed_backrest": .003, "bed_knee": .003}


def wheel_bodies(b):
    m = b.model
    return [m.body(m.jnt_bodyid[m.joint(f'bed_wheel_{k}').id]).name for k in range(1, 5)]


class Brakes(Monitor):
    def start(self, b, setup):
        self.remember(b, 'p_root', 'p_head', *wheel_bodies(b))
        self.data['support'] = {axis: joint(b, axis) for axis in SUPPORT}
        self.data['free'] = any(not b.sim.behaviors[f'bed_brake_{k}'].s['locked'] for k in range(1, 5))

    def measure(self, b):
        for name in self.data['initial']:
            self.fixed(b, name, .005 if name.startswith('bed_') else .02)
        for axis, tolerance in SUPPORT.items():
            self.guard(abs(joint(b, axis) - self.data['support'][axis]) < tolerance)
        return self.data['free'] and all(b.sim.behaviors[f'bed_brake_{k}'].s['locked']
                                         and abs(b.data.joint(f'bed_wheel_{k}').qvel[0]) < .02
                                         for k in range(1, 5)) and released(b)


begin = Brakes

OPTIONS = {'lite': False}

OPTIONS = dict(OPTIONS, robot_pose='room_center')

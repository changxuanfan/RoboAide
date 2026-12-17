"""Only the taller, thinner notebook travels; clear the glass doors without dropping the packets."""
import numpy as np

from benchmark.services.measure import joint, upright

from .apartment_x_visit import Cargo
from .visits import CAB, DESKBOOK, HERE, HONEY, LOUNGE, MAT, NOVEL, OATS, TABLE, visit

SCENE_STATE = 'x02'
OPTIONS = {}
SETUP = {'settle_s': .6}
EPISODES = 1
prepare, _ = visit(3)


class Notes(Cargo):
    items = (NOVEL, HONEY, OATS)

    def start(self, b):
        self.anchor(b, TABLE, MAT, LOUNGE, DESKBOOK)

    def check(self, b):
        old, book = b.data.body(DESKBOOK), b.data.body(NOVEL)
        unwanted = not self.top(b, DESKBOOK, LOUNGE) or upright(b, DESKBOOK) < .90
        if 'contrast' not in self.state:
            sizes = [np.subtract(*self.bounds(b, k)[::-1]) for k in (NOVEL, DESKBOOK)]
            self.state['contrast'] = [v.tolist() for v in sizes]
            if (sizes[0][2] <= sizes[1][2] or not self.top(b, NOVEL, LOUNGE) or unwanted
                    or np.linalg.norm(old.xipos[:2] - book.xipos[:2]) < .15):
                raise ValueError('The books must stand apart and the foreground cue must be real')
        on_mat = self.on(b, NOVEL, MAT) and np.linalg.norm(book.xipos[:2] - HERE) < .296
        shut = all(abs(joint(b, CAB + side)) < .02 for side in 'lr')
        food = all(self.on(b, n, TABLE) and upright(b, n) > .94
                   and -2.04 < b.data.body(n).xipos[0] < -1.4 and 5.54 < b.data.body(n).xipos[1] < 5.88
                   for n in (HONEY, OATS))
        return on_mat and self.on(b, MAT, TABLE) and shut and food, unwanted


begin = Notes

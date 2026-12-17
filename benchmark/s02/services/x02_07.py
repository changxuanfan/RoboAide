"""Books on the top, table lamp lit, portable heater upright and switched off."""
from math import radians

from benchmark.home.service import configure
from benchmark.services.measure import upright

from .apartment_x_visit import Cargo
from .kitchen import place
from .visits import DESKBOOK, FLOORHEAT, LOUNGE, MAT, MODE, NOVEL, SET, TABLE

SCENE_STATE = 'x02'
SETUP = {'settle_s': .6}
BOOKS = (DESKBOOK, NOVEL)
LAMP = 's03/side_lamp_lamp'


def prepare(b, setup):
    for key in BOOKS:
        place(b, key, SET[7][key])
    configure(b, setup, dict(opening={MODE: radians(50.)}, keep=[*BOOKS, MAT, LAMP, FLOORHEAT, LOUNGE]))


class Reading(Cargo):
    items = BOOKS

    def start(self, b):
        self.anchor(b, TABLE, LOUNGE, MAT, LAMP)

    def check(self, b):
        world = b.sim.rooms['s03'].behaviors
        heater = world['s03/fan_heater'].s
        dial = world['s03/fan_heater_mode'].s
        off = (dial['settled'] and dial['index'] == 0 and heater['level_name'] == 'off'
               and not (heater['fan_on'] or heater['heating']))
        bad = (not heater['tip_switch'] or upright(b, FLOORHEAT) < .94 or heater['trip_count'] or heater['heating'] or dial['index'] not in (0, 1)
               or any(self.touches(b, k, FLOORHEAT) for k in BOOKS))
        top = all(self.on(b, k, LOUNGE) and b.data.body(k).xipos[2] > .4 for k in BOOKS)
        return off and top and world['s03/side_lamp'].s['lit'], bad


begin = Reading

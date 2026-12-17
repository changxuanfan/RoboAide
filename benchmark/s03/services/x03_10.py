from math import pi

from benchmark.common import load_home
from benchmark.home.indirect import _bounds
from benchmark.home.service import configure
from roboaide.physics import contacts

from .apartment import CHAIR
from .apartment_x_lounge import Apartment
from .d03_14 import pinched
from .reading import joint, upright

SCENE_STATE = "x02"
OPTIONS = {}
SETUP = {"settle_s": .6}
BOOK = 's03/reading_book_body'
RADIO = 's03/bs_pocket_radio_body'
BASE = 's03/coffee_table_table'
FAN = 's03/living_fan_heater_mode'
GLASS = 'shell_balcony_slider_door'
PANES = ('shell_win_s02_n_sash_in','shell_win_s02_n_sash_out')
LOCKS = ('shell_win_s02_n_lock_in','shell_win_s02_n_lock_out')


def prepare(b,setup):
    # The inner pane starts beyond the engaged 100 mm stop. Fold it before
    # settling, rather than forcing it out of a 22 mm overlap with the sash.
    openings={GLASS:1.51,FAN:.874,PANES[0]:.18,PANES[1]:.178,'shell_win_s02_n_stop':pi/2}
    stage={BOOK:[3.150,7.979,.445],RADIO:[3.818,7.955,.445]}
    configure(b,setup,dict(seat_origin=CHAIR,opening=openings,stage=stage,
                           keep=[BASE,"shell_balcony_slider_leaf",FAN,*PANES,*LOCKS]))


def shelter(a,b):
    living=b.sim.rooms['s03'].behaviors
    heater=living['s03/fan_heater'].s
    bad=heater['heating'] or living['s03/radio'].s['on']
    ok=(joint(b,GLASS)<.01 and heater['level_name']=='off'
        and all(joint(b,k)<.006 for k in PANES) and all(joint(b,k)>.008 for k in LOCKS)
        and all(a.resting(b,k,BASE) and upright(b,k)>.92 and b.data.body(k).xpos[2]>.38 for k in (BOOK,RADIO)))
    detent = living['s03/fan_heater_mode'].s
    unsafe_heat = (detent['index'] not in (0, 1) or heater['level_name'] not in ('off', 'fan')
                   or heater['trip_count'] or heater['overheat_count'] or heater['risk'])
    m, d = b.model, b.data
    inside = _bounds(m, d, a.people.robot_geoms)[1][:, 1].max() < a.plane
    shell = b.sim.rooms['home'].behaviors
    locks = [shell['win_s02_n_lock_' + side].s for side in ('in', 'out')]
    secure = all(lock['label'] == 'locked' and lock['settled'] for lock in locks)
    finished = detent['settled'] and detent['index'] == 0 and not heater['fan_on']
    trapped = pinched(contacts.table(m, d), m.body('shell_balcony_slider_leaf').id,
                      m.body('shell_balcony_slider_frame').id, d.xaxis[m.joint(GLASS).id])
    return bool(ok and secure and inside and finished), bool(bad or unsafe_heat or trapped or (joint(b, GLASS) < .01 and not inside))


def begin(b,setup):
    a = Apartment(b, shelter, .42, cargo=(BOOK, RADIO), anchors=(BASE,))
    a.plane = next(row['at'] for row in load_home()['openings'] if row['id'] == 'balcony_slider')
    return a

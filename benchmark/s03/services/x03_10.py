from math import pi

from benchmark.home.service import configure

from .apartment import CHAIR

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

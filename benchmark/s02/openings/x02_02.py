from benchmark.home.openings import configure

from .visits import LENS, LOUNGE, OATS, TABLE

SETTING = tuple('s02/' + k + '_old_person_body' for k in ('mat', 'bowl', 'spoon', 'glass')) + (
    's02/chopstick_g1_stick', 's02/chopstick_g2_stick')


def prepare(b, setup):
    configure(b, setup, {'stage': {OATS: [-1.88, 5.755, .761, 0., 0., 0., 1.]},
                         'keep': [LENS, LOUNGE, OATS, TABLE, *SETTING]})

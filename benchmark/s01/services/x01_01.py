from benchmark.home.service import configure

SCENE_STATE = 'x01'
SETUP = {'settle_s': .6}
OCCUPIED = (1, 0)
EPISODES = len(OCCUPIED)
CUP = 'lidded_cup_cup'
BLOCKER = 's02/glass_old_person_body'
GUEST = 's02/glass_nv_a012_body'
SAUCERS = ('s02/saucer_nv_a01_3_body', 's02/saucer_nv_a01_4_body')
RESIDENT = (-1.558, 5.365)
GUESTS = ((-1.475, 5.812), (-2.183, 5.524))


def prepare(b, setup):
    episode = setup['episode']
    if type(episode) is not int or not 0 <= episode < EPISODES:
        raise ValueError('Unknown breakfast opening')
    occupied = GUESTS[OCCUPIED[episode]]
    configure(b, setup, dict(stage={CUP: [.264, 2.373, .451], BLOCKER: [*RESIDENT, .761],
                                    GUEST: [*occupied, .781],
                                    SAUCERS[0]: [*GUESTS[0], .761], SAUCERS[1]: [*GUESTS[1], .761]}, hinge=1.62))

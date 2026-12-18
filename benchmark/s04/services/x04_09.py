from benchmark.home.service import configure

from .storage import lay

SCENE_STATE = 'x04'
SETUP = {'settle_s': .7}
STOOL = 's04/shower_stool_stool'
PAPER = 'newspaper1_paper'
HAT = 'beanie_body'
SCRAP = 'paper_ball0_body'
PACK = 's04/f_lc_band2_4_body'
BIN = 's04/f_floor_14_'
WOOD = 'wooden_stool_body'
GRIP = 'grip_dynamometer_dial_frame'
BUCKETS = [BIN + 'bk_' + side + '_bucket' for side in 'lr']


def prepare(b, setup):
    configure(b, setup, dict(stage={STOOL: [-3.035, .825, .0006], PAPER: [-3.035, .825, .452],
                                   SCRAP: [-2.74, 1.25, .034], HAT: [-2.981, .874, .47]},
                             keep=[PACK, BIN + 'lid_l', BIN + 'body', *BUCKETS, WOOD, GRIP]))
    lay(b, {PACK: (-2.195, .705, .471)})

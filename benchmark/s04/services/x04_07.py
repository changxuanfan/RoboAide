from benchmark.home.service import configure

from .storage import lay

SCENE_STATE = "x04"
SETUP = {"settle_s": .7}
PURSE = "on_shoe_bench_seat_00_coin_purse_2_body"
BRUSH = "s04/f_v_drawer_top_5_body"
BALM = "s04/f_shelf_e0_2_body"
DRAWER = "s04/vanity_drawer_top"
MIRROR = "s04/mirror_cabinet_door"


def prepare(b, setup):
    configure(b, setup, dict(stage={BALM: [-2.908, -.342, 1.4838]}, keep=[DRAWER, MIRROR, PURSE, BRUSH]))
    lay(b, {BRUSH: (-2.503, .143, .667)})

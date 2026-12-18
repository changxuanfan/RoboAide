from benchmark.home.service import configure

from .apartment_x import DISH

SCENE_STATE = 'x01'
TISSUE = 'on_shoe_bench_seat_01_tissue_pocket_pack_body'
SETUP = {'settle_s': .6}
DRAWERS = ('s04/vanity_drawer_top', 's04/vanity_drawer_bottom')
DOOR = 's04/mirror_cabinet_door'
PASTE = 's04/wash_toothpaste_body'


def prepare(b, setup):
    contents = {TISSUE: [.264, 2.35, .451]}
    for i in range(b.model.njnt):
        name = b.model.joint(i).name
        if name.startswith('s04/f_v_drawer_') and name.endswith('_free'):
            q = b.data.joint(i).qpos.copy()
            q[1] += .045
            contents[b.model.body(b.model.jnt_bodyid[i]).name] = q.tolist()
    configure(b, setup, dict(stage=contents, opening={**dict.fromkeys(DRAWERS, [.045]), DOOR: [.35],
                                      's04/bath_door_door': [1.45]},
                             keep=[*DRAWERS, DOOR, DISH, PASTE, 's04/bath_door_leaf']))

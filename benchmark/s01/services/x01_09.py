from benchmark.home.service import configure

from .x01_03 import DRAWERS

SCENE_STATE = 'x01'
SETUP = {'settle_s': 1.2}
BAR = 's04/wc_bar_fold_fold'
SPARE = 'on_shoe_bench_seat_01_tissue_pocket_pack_body'
STOOL = 's04/shower_stool_stool'
CONTENTS = ('dish_towel_body', 'shoe_bench_E_drawer_2', 'pack_soap_pack', 'in_shoe_bench_drawer_01_sponge_3_body',
            'in_shoe_bench_drawer_06_sponge_2_body')


def prepare(b, setup):
    contents = {SPARE: [.155, 2.44, .365], STOOL: [-4.93, .865, .0025, 1., 0., 0., 0.]}
    for i in range(b.model.njnt):
        name = b.model.joint(i).name
        if name.startswith('s04/f_v_drawer_') and name.endswith('_free'):
            q = b.data.joint(i).qpos.copy()
            q[1] += .045
            contents[b.model.body(b.model.jnt_bodyid[i]).name] = q.tolist()
    configure(b, setup, dict(stage=contents,
                            opening={**dict.fromkeys(DRAWERS, [.045]),
                                     's04/bath_door_door': [1.45], BAR: [0.]},
                            keep=[*CONTENTS, *DRAWERS, 's04/bath_door_leaf', 's04/wc_bar_fold_rail']))

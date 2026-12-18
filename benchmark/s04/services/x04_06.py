from benchmark.home.service import configure

from .x04_10 import bedside_cluster

SCENE_STATE = 'x04'
SETUP = {'settle_s': .7}
POCKET = 'on_shoe_bench_seat_01_tissue_pocket_pack_body'
CLOCK = 'alarm_clock_wshelf_body'
PHOTO = 'photo_frame_wshelf_body_01_obj_00'
STOOL = 's04/shower_stool_stool'


def prepare(b, setup):
    configure(b, setup, dict(stage={CLOCK: [-3.035, .825, .452], STOOL: [-3.035, .825, .0006]},
                             keep=[*bedside_cluster(b), POCKET, PHOTO, 'night_light_rocker',
                                   'bed_head_light_rocker', 'switch_door_rocker0', 'switch_door_rocker1'],
                             opening={'night_light_rocker': 0.}))

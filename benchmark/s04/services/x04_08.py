from benchmark.home.service import configure

SCENE_STATE = 'x04'
SETUP = {'settle_s': .7}
STOOL = 's04/shower_stool_stool'
SHOES = ['cloth_shoe_' + side + '_body' for side in ('left', 'right')]
SLIP = ['slipper_' + side + '_body' for side in ('left', 'right')]
START = {STOOL: [-2.65, 1.17, .0006], SHOES[0]: [-.84, 1.47, .001], SHOES[1]: [-.70, 1.47, .001],
         SLIP[0]: [-.43, .90, .001], SLIP[1]: [-.20, .96, .001]}


GROCERIES = ('shopping_bag_body', 'in_shopping_bag_00_drink_box_1_body',
             'in_shopping_bag_01_bread_brioche_body', 'in_shopping_bag_02_apple_green_body')


def beside_stool():
    # Keep the loaded floor arrangement from the real bedroom wheelchair
    # opening. The default HOME unload puts this group at the vacated seat,
    # inside the very turn the resident is asking us to reopen.
    from benchmark.s01 import room
    floor = room.settled('wheelchair')
    return {n: list(floor[n + '_free'][1]) for n in GROCERIES}


def prepare(b, setup):
    joints = ['switch_door_rocker1', 'switch_door_rocker0', 'switch_bath_rocker0',
              's04/bath_switch_rocker0', 's04/mirror_switch_rocker0', 'bed_head_light_rocker']
    configure(b, setup, dict(stage={**START, **beside_stool()}, keep=joints, opening={joints[0]: 0.}))

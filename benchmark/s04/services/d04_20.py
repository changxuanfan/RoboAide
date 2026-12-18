SCENE_STATE = "shower_seat_rx"
SETUP = {"settle_s": .8}
ITEM = "f_shower_sh0_3_body"


def prepare(b, setup):
    # Crosswise over the right metacarpals. The brush is free to settle;
    # neither fingers nor the wrist are posed by this service.
    b.data.joint(ITEM + "_free").qpos[:] = [.586969, 2.142571, .798129, .5**.5, 0., 0., .5**.5]

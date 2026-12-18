SCENE_STATE = "wheelchair"
SETUP = {"settle_s": 1.65}
TOWEL = "f_ledge_s_1_body"
PACK = "f_lc_band2_4_body"


def prepare(b, setup):
    b.data.joint(TOWEL + "_free").qpos[:3] = [2.415, .789, .004]
    b.data.joint(PACK + "_free").qpos[:3] = [2.685, .789, .003]

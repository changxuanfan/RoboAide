from . import reading as r

SCENE_STATE = "empty"
OPTIONS = dict(resident=r.SOFA)
SETUP = dict(settle_s=0.78)
UP = ("garden_seed_jar_body", "garden_plant_food_vial")
LOW = ("garden_sponge_body", "garden_sponge_2_body", "bal_sprinkler_sprinkler")


def prepare(b, setup):
    for k, pos in zip(
        UP + LOW,
        ([4.254, 5.095, 0.445], [4.30, 4.953, 0.445], [3.77, 5.075, 0.445], [3.65, 5.07, 0.445], [3.54, 5.075, 0.499]),
        strict=True,
    ):
        b.data.joint(k + "_free").qpos[:3] = pos

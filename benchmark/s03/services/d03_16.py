"""Both stools, two physical tiers of the garden shelf, and its original occupants."""

from . import reading as r
from .device_clear import clear_g1
from .s03_checks import disturbed, lost, mark

SCENE_STATE = "empty"
OPTIONS = dict(resident=r.SOFA)
SETUP = dict(settle_s=0.78)
SHELF = "bal_garden_shelf_shelf"
UP = ("garden_seed_jar_body", "garden_plant_food_vial")
LOW = ("garden_sponge_body", "garden_sponge_2_body", "bal_sprinkler_sprinkler")
STOOLS = ("tea_stool_a_body", "tea_stool_b_body")


def prepare(b, setup):
    for k, pos in zip(
        UP + LOW,
        ([4.254, 5.095, 0.445], [4.30, 4.953, 0.445], [3.77, 5.075, 0.445], [3.65, 5.07, 0.445], [3.54, 5.075, 0.499]),
        strict=True,
    ):
        b.data.joint(k + "_free").qpos[:3] = pos
    # The garden shelf is beside the stools, not in the utility cabinet.


def tidy(a, b):
    bad = disturbed(b, a.state["fixed"], 0.012) or any(lost(b, k, 0.34) for k in UP + LOW)
    ready = clear_g1(b)
    for item in UP + LOW:
        z = b.data.body(item).xipos[2] - b.data.body(SHELF).xpos[2]
        level = 0.35 if item in UP else 0.0
        ready &= 0 < z - level < 0.115 and a.resting(b, item, SHELF)
        if item in UP:
            ready &= r.upright(b, item) > 0.91
    return ready, bad


def begin(b, setup):
    # The closed vial, cap_lift and cap are a welded subtree. Only its
    # free placement joint may move; there is no cap motion to grade.
    vial = r.mask(b.model, UP[1], subtree=True)
    if b.model.body_jntnum[vial].sum() != 1:
        raise ValueError("Expected the closed, rigid plant food asset")
    occupants = tuple(
        b.model.body(i).name
        for i in range(b.model.nbody)
        if b.model.body(i).name.startswith(("garden_clothespin_", "garden_hanger_"))
    )
    # The two original potted plants are shelf occupants too, not decoration.
    occupants += ("f_plant_0_body", "f_plant_0x_body")
    if len(occupants) != 11:
        raise ValueError("The shelf protections require the original occupants")
    return r.Monitor(b, tidy, 0.42, fixed=mark(b, STOOLS + occupants))

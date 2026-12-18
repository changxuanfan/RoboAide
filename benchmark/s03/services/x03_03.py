from benchmark.home.service import configure

SCENE_STATE = "x02"
OPTIONS = {}
SETUP = {"settle_s": 0.6}
LENS = "s03/f_magnifier_1_body"
BELL = "s03/f_call_bell_1_body"
BOWL = "s02/bowl_rice_body"
EXISTING = "s02/bowl_old_person_body"
GLASSES = ("s02/glass_old_person_body", "s02/glass_nv_a01_body")
SPOONS = ("s02/spoon_old_person_body", "s02/spoon_2_body")
STAGE = {
    # Park the empty high chair beside the sideboard, clear of the approach.
    "s02/high_chair_chair": [-1.145, 3.85, .001],
    BELL: [5.929, 4.617, .851],
    LENS: [-1.504, 5.573, .761],
    SPOONS[0]: [-3.706, 4.935, .9084],
    SPOONS[1]: [-3.63, 5.025, .901],
    GLASSES[0]: [-3.708, 5.18, .9015],
    GLASSES[1]: [-3.601, 5.19, .9015],
}


def prepare(b, setup):
    # Keep the native x02 dining pose. Moving this chair into the lounge would
    # put the right-hand lunch setting several metres away from its user.
    configure(b, setup, dict(stage=STAGE, keep=[BOWL, EXISTING]))

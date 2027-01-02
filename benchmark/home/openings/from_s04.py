"""Cross-room requests that start in the bathroom."""

import json
from pathlib import Path

from robocare.harness.service import OpeningSpec

from .placement import configure
from .starts import xyz

OPENINGS = {
    "H04-01": OpeningSpec(".from_s04.after_shower"),
    "H04-02": OpeningSpec(".from_s04.purse"),
    "H04-03": OpeningSpec(".from_s04.rinse"),
    "H04-04": OpeningSpec(".from_s04.passage"),
    "H04-05": OpeningSpec(".from_s04.reading"),
}

STOOL = "s04/shower_stool_stool"
SHOES = ["cloth_shoe_" + side + "_body" for side in ("left", "right")]


def after_shower(b, setup):
    # Start with the handset resting on the stool. The hose ball joints
    # come from the same settled pose to avoid stretching the tether.
    pose = json.loads((Path(__file__).parents[2] / "s04" / "data" / "shower_hose.json").read_text())
    stage = {
        "blanket_fold_blanket": [0.22, -0.45, 0.437, 0.707106, -0.000706, -0.000706, 0.707106],
        STOOL: xyz("s04", pose.pop("shower_stool_stool_free")),
        "s04/shower_hand_hand": xyz("s04", pose.pop("shower_hand_hand_free")),
        "s04/f_ledge_s_1_body": xyz("s04", [2.852, 2.78, 1.005]),
        SHOES[0]: [-0.78, 0.80, 0.001],
        SHOES[1]: [-0.63, 0.80, 0.001],
    }
    joints = {"s04/" + key: value for key, value in pose.items()}
    joints["s04/shower_column_lever"] = 0.82
    keep = [
        "s04/shower_column_lever",
        "s04/shower_column_hose_00",
        "s04/clean_clothes_body",
        "bed_Lift_frame",
        "pillow_body",
        "bed_handset_handset",
    ]
    configure(b, setup, dict(stage=stage, opening=joints, keep=keep))


POCKET = "on_shoe_bench_seat_01_tissue_pocket_pack_body"
DISH = "on_shoe_bench_soap_dish_body"
MUG = "on_shoe_bench_tooth_mug_body"


def purse(b, setup):
    # The flat purse is directly below the key hook. Leave the neighboring
    # medicine storage and the catch on the vanity drawer intact.
    stage = {
        "s04/f_v_drawer_top_5_body": xyz("s04", [0.592566, 2.13616, 0.80004, 1.0, 0.0, 0.0, 0.0]),
        "on_shoe_bench_seat_00_coin_purse_2_body": [0.22, 2.646, 0.481, 0.707107, 0.707107, 0.0, 0.0],
        "in_cupboard_lower_02_coin_purse_1_body": [-0.16, 2.571, 0.478, 0.707107, -0.707107, 0.0, 0.0],
        POCKET: [0.08, 2.361, 0.451],
        "paperbag_body": [-0.69, 0.41, 0.001],
        "sanitizer_dispenser_bottle": [0.295, 2.394, 0.451],
    }
    # Use the side cabinet support pose from the loaded bathroom shelf.
    # The apartment's shower-seat start otherwise embeds the wipes in it.
    stage["s04/f_sc_shelf_1_body"] = xyz("s04", [0.14833, 0.74699, 0.48373, 0.70411, -0.08057, -0.03979, 0.70438])
    keep = [
        "keys_keys",
        "s04/shower_seat_seat",
        "s04/f_sc_shelf_3_pack",
        "s04/f_sc_shelf_2_body",
        *(f"s04/f_sc_shelf_3_s{i}_sheet" for i in range(3)),
    ]
    configure(b, setup, dict(stage=stage, keep=keep))


def rinse(b, setup):
    from benchmark.s04.openings.handovers import brushes

    # Only the original bathroom tumbler has a liquid receiver.
    stage = {
        STOOL: xyz("s04", [2.27, 1.60, 0.0006]),
        "s04/rinse_tumbler_tumbler": [-0.2, 2.372, 0.451],
        MUG: [0.237, 2.355, 0.451],
    }
    stage.update({"s04/" + body: xyz("s04", pos) for body, pos in brushes(0.306).items()})
    configure(b, setup, dict(stage=stage, keep=[DISH]))


def passage(b, setup):
    from benchmark.shared import care

    stage = {
        STOOL: xyz("s04", [2.85, 1.47, 0.0006]),
        SHOES[0]: [-0.84, 1.06, 0.001],
        SHOES[1]: [-0.70, 1.06, 0.001],
        "slipper_left_body": [-0.43, 0.90, 0.001],
        "slipper_right_body": [-0.20, 0.96, 0.001],
        "paperbag_body": [-0.69, 0.41, 0.001],
        POCKET: [-0.17, 2.49, 0.528],
        "s03/tote_bag_tote": [1.13, 3.15, 0.001],
    }
    # The grocery bag would otherwise block the turn even with the stool
    # moved. Keep its load together at the usual bedroom wheelchair start.
    floor = care.settled("wheelchair")
    for n in (
        "shopping_bag_body",
        "in_shopping_bag_00_drink_box_1_body",
        "in_shopping_bag_01_bread_brioche_body",
        "in_shopping_bag_02_apple_green_body",
    ):
        stage[n] = list(floor[n + "_free"][1])
    configure(b, setup, dict(stage=stage, keep=["mask_box_box"]))


def reading(b, setup):
    stage = {
        STOOL: xyz("s04", [2.36, 1.18, 0.0006]),
        "s04/f_wc_shelf_high_4_body": xyz("s04", [2.36, 1.18, 0.454]),
    }
    configure(b, setup, dict(stage=stage))

import numpy as np

from . import reading as r
from .s03_checks import clear, disturbed, mark

SCENE_STATE = "empty"
OPTIONS = dict(resident=r.SOFA)
SETUP = dict(settle_s=0.91)
REAR = "rollator_four_wheel_rear"
BENCH = "entry_bench_bench"
TOYS = ("f_toy_bus_0_body", "f_toy_bus_0x_body", "f_toy_car_0_body", "f_toy_car_0x_body", "f_toy_boat_0_body")


def prepare(b, setup):
    # Both hand grips are on the rear frame's +Y side. At the generic start
    # they already face the bench. Turn the matched walker and basket together.
    r.place(b, REAR, [7.75, 0.32, 0.001], [0.0, 0.0, 0.0, 1.0])
    r.place(b, "rollator_basket_hooked_basket", [7.75, 0.34041, 0.301], [0.0, 0.0, 0.0, 1.0])
    for k, (x, y) in zip(TOYS, [(7.476, 0.855), (7.762, 0.804), (7.583, 0.957), (7.927, 1.032), (8.002, 0.77)]):
        r.place(b, k, [x, y, 0.004])
    for k, y in zip(("slippers_right_body", "slippers_left_body"), (0.16, 0.358)):
        b.data.joint(k + "_free").qpos[:3] = [6.525, y, 0.004]


def berth(a, b):
    d = b.data
    if "wheels" not in a.masks:
        a.masks["wheels"] = r.mask(
            b.model, *["rollator_four_wheel_" + k for k in ("wheel_r", "wheel_l", "cwheel_r", "cwheel_l")]
        )
        a.masks["toys"] = r.mask(b.model, *TOYS)
    frame = d.body(REAR)
    rel = frame.xpos - d.body(BENCH).xpos
    bad = not b.obs("rollator.basket_on") or b.obs("rollator.tilt_deg") > 40
    # Reject actual wheel support over a plaything. Side brushes are allowed.
    if not bad and min(d.body(k).xpos[2] for k in TOYS) < 0.24:
        w = float(b.model.body_subtreemass[b.model.body(REAR).id]) * -b.model.opt.gravity[2]
        bad = r.load(b, a.masks["wheels"], a.masks["toys"]) > w * 0.05
    ok = (
        0.06 < rel[0] < 0.26
        and -0.85 < rel[1] < -0.59
        and abs(rel[2]) < 0.02
        and frame.xmat[4] > 0.93
        and np.linalg.norm(frame.cvel[3:]) < 0.019
        and all(b.obs("rollator.parked_" + s) for s in "lr")
        and b.obs("rollator.parked")
        and all(
            d.body(k).xpos[0] > d.body(BENCH).xpos[0] and d.body(k).xpos[2] > 0.44 and a.resting(b, k, BENCH)
            for k in TOYS
        )
    )
    bad |= disturbed(b, a.state["tote"], 0.018)
    placed = all(
        d.body(k).xpos[0] > d.body(BENCH).xpos[0] and d.body(k).xpos[2] > 0.44 and a.resting(b, k, BENCH) for k in TOYS
    )
    if b.obs("rollator.parked") and not a.state["was_parked"] and not a.state["toys_ready"]:
        bad = True
    a.state.update(was_parked=b.obs("rollator.parked"), toys_ready=placed)
    return ok and placed and clear(a, b, REAR, *TOYS), bad


def begin(b, setup):
    return r.Monitor(
        b, berth, 0.52, tote=mark(b, ["tote_bag_tote"]), was_parked=b.obs("rollator.parked"), toys_ready=False
    )

from . import reading as r

SCENE_STATE = "empty"
OPTIONS = dict(resident=r.SOFA)
SETUP = dict(settle_s=0.91)
REAR = "rollator_four_wheel_rear"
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

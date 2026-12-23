"""Set up the entry bench, porch and hallway before settling."""
import math

from benchmark.objects.lounge import parcel

from . import place


def mail(b, setup):
    # A single tray order and exposed top sheet for this request.
    parcel.prepare(b.data, 1)
    b.data.joint("shell_front_door_deadbolt").qpos[0] = math.pi / 2


def walker(b, setup):
    # Turn the walker and its separately supported basket together.
    half_turn = [0., 0., 0., 1.]
    place(b, "rollator_four_wheel_rear", [7.75, .324, .001], half_turn)
    place(b, "rollator_basket_hooked_basket", [7.75, .34441, .301], half_turn)
    place(b, "f_toy_car_0_body", [7.561, .772, .004])
    place(b, "f_toy_boat_0_body", [7.816, .916, .004])


def ramp(b, setup):
    from benchmark.home.openings import stage_hinge

    # The existing heavy porch planter keeps the door open against its closer.
    stage_hinge(b.model, b.data, "shell_front_door_", 1.65)
    place(b, "porch_palm_body", [9.317, .763, .002])
    b.data.eq_active[b.model.equality("hang_stick_umbrella").id] = False
    q = math.sqrt(.5)
    place(b, "stick_umbrella_tartan_shaft", [6.931, .655, .052], [q, 0., -q, 0.])
    place(b, "umbrella_stand_stand", [6.32, .219, .002])
    for name, point in (("foyer_flat_l_body", [7.835, .891, .003]),
                        ("foyer_flat_r_body", [7.993, .764, .003]),
                        ("shoes_outdoor_left_body", [8.665, .631, .003]),
                        ("shoes_outdoor_right_body", [8.483, .753, .003])):
        place(b, name, point)


def keys(b, setup):
    q = math.sqrt(.5)
    place(b, parcel.SPARE, [5.396, 1.57, 1.1092], [q, q, 0., 0.])
    place(b, "rollator_basket_hooked_basket", [7.809, 1.667, .455], [q, 0., 0., q])

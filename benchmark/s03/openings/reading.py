SOFA = "old_person/sofa@sofa_seat_0"
COFFEE = "old_person/wc_coffee_rx@wc_coffee_east"
LAP = "old_person/wc_lap_up@wc_coffee_east"
RED = "mahjong_tile_red_dragon_tile"
GREEN = "mahjong_tile_green_dragon_tile"
PENDANT = "alarm_pendant_pendant"
CASE = "f_glasses_case_0_body"


def place(b, name, xyz, quat=(1, 0, 0, 0)):
    """Initial free-body placement only. Native gravity and contacts perform the settle."""
    b.data.joint(name + "_free").qpos[:] = [*xyz, *quat]


def dryer(b):
    b.data.joint("utility_basin_lever").qpos[0] = 1.12
    b.data.joint("shell_balcony_slider_door").qpos[0] = 1.51
    b.data.joint("crank_rack_carrier").qpos[0] = 1.1
    b.data.joint("crank_rack_winch_crank").qpos[0] = 1.1 / 0.0079577
    for j in range(b.model.njnt):
        name = b.model.joint(j).name
        if name.startswith("laundry_") and name.endswith("hanger_free"):
            b.data.joint(j).qpos[2] -= 1.1


def open_balcony(b, setup):
    b.data.joint("shell_balcony_slider_door").qpos[0] = 1.51

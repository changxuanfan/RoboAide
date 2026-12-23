"""Laundry area with a clear approach from the living room."""
import math

from . import place


def rail(b, setup):
    b.data.joint("shell_balcony_slider_door").qpos[0] = 1.51
    # Keep the resident beside the laundry area, clear of the hanging
    # garment. Move the loaded tea table indoors as one assembly.
    for name in ("tea_table_table", "tea_enamel_mug_body", "tea_plate_body", "tea_sugar_body",
                 "tea_bowl_body", "tea_lemon_body", "tea_orange_body", "side_thermos_cup_bottle",
                 "f_kiwifruit_1_body", "f_pitaya_1_body"):
        b.data.joint(name + "_free").qpos[:2] += [-2.05, -3.08]
    place(b, "bal_mop_bucket_bucket", [1.44, 2.52, .002])
    from benchmark.shared.care import move_seated
    move_seated(b.data, (1.86, 4.58), -90.)
    place(b, "bal_periwinkle_a_body", [2.42, 4.17, .002])


def seat(b, y=4.452):
    b.data.joint("shell_balcony_slider_door").qpos[0] = 1.51
    place(b, "bal_mop_bucket_bucket", [4.232, 4.237, .002])
    place(b, "f_dustbin_0_body", [4.234, 4.635, .001])
    # Move the already seated assembly from the coffee table onto the balcony.
    delta = [2.652, y, .004] - b.data.joint("wheelchair_frame_r_free").qpos[:3]
    for name in ("wheelchair_frame_r_free", "wheelchair_cushion_cushion_free", "p_root"):
        b.data.joint(name).qpos[:3] += delta
    place(b, "bal_sprinkler_sprinkler", [3.180, 5.029, .058])


def surface(b):
    seat(b)
    # Bring the C-table beside the offered hand. Its usual contents
    # rest on the vacant entry bench.
    place(b, "old_person_c_table_table", [2.303, 5.024, .025], [1., 0., 0., 0.])
    place(b, "ctable_pills_base", [7.802, 1.613, .454])
    place(b, "ctable_hearing_case_base", [7.815, 1.738, .454])


def washer(b, setup):
    surface(b)
    b.data.joint("bal_washer_door").qpos[0] = .7
    b.data.joint("bal_washer_drawer").qpos[0] = .12
    place(b, "laundry_bag_mesh_bag", [2.339, 4.876, .824])


def detergent(b, setup):
    surface(b)
    place(b, "basin_spray_body", [2.308, 4.969, .681])
    place(b, "basin_sponge_body", [2.411, 4.899, .681])
    place(b, "dosing_cap_laundry_liquid_cap", [1.343, 4.987, .916], [0., 1., 0., 0.])


def cane(b, setup):
    seat(b, 4.257)
    place(b, "tea_stool_a_body", [2.814, 4.872, .022])
    place(b, "tea_stool_b_body", [2.217, 4.852, .022])
    place(b, "basin_spray_body", [1.868, 4.395, .003])
    place(b, "basin_sponge_body", [1.902, 4.25, .002])
    # The elastic cord remains connected, with alternate sections folded back.
    q = math.sqrt(.5)
    place(b, "walking_cane_folding_seg1", [2.389, 4.83, .027], [q, 0., -q, 0.])
    for i in (1, 2, 3):
        a = (-1)**i * math.radians(158) / 2
        b.data.joint(f"walking_cane_folding_cord{i}").qpos[0] = .065
        b.data.joint(f"walking_cane_folding_bend{i}").qpos[:] = [math.cos(a), math.sin(a), 0., 0.]

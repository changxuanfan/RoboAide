import math

TIN = "console_tiffin_body"


def prepare(b, setup):
    b.data.joint(TIN + "_free").qpos[:3] = [7.91, 1.08, 0.004]
    b.data.joint("shell_front_door_deadbolt").qpos[0] = math.pi / 2

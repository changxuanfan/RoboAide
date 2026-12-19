import math


def prepare(b, setup):
    # The request is to dim, not brighten, the already lit pendant.
    b.data.joint("shell_switch_panel_living_2_knob").qpos[0] = math.radians(240)

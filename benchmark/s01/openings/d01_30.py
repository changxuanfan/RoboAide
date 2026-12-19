from .care import open_desk, place


def prepare(b, setup):
    open_desk(b)
    place(b, 'adhesive_tape', [.226, -2.2, .746])
    place(b, 'keypad_phone', [.39, -2.18, .743, 1., 0., 0., 0.])
    b.data.joint('glasses_case_lid').qpos[0] = 1.52

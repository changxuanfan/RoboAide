import mujoco

from .meals import BOWL, DUMPLING, GARLIC, SPARE

PLACE_SPOON = "spoon_nv_b01_body"
TARGET = {10: "spoon_body", 11: DUMPLING, 22: GARLIC}


def arrange(n, b, setup):

    from .kitchen import place, prepare

    mujoco.mj_forward(b.model, b.data)
    if n == 10:
        # The extended-hand room has no default diner setting. Use the same model
        # of placemat and resident spoon as the ordinary dining room.
        place(b, "mat_n_body", (3.771, 2.552, 0.770))
        place(b, PLACE_SPOON, (3.819, 2.564, 0.793))
        place(b, TARGET[10], (4.167, 2.69, 0.769))
    elif n == 11:
        place(b, DUMPLING, (3.990, 2.451, 0.833))
        place(b, BOWL, (3.673, 2.665, 0.796))
        place(b, SPARE, (3.88, 2.667, 0.805))
    else:
        prepare(n, b, setup)
    mujoco.mj_forward(b.model, b.data)

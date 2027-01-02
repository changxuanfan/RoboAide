OBJECT = "pacifier_body"
CART_POINT = (2.769654, 2.7403875, 0.59154)
COMMON = {
    "mother_slipper_l_body": (2.7697205, 0.2098595, 0.002494),
    "mother_slipper_r_body": (2.965229, 0.210106, 0.003007),
    "nursing_pillow_body": (3.25, 1.5485075, 0.002),
}
FRAMES = ("cart_slot", "feeding_slot")


def stage(model, data, body, xyz):
    """Only for episode construction. Use the calibrated root, not a visual AABB approximation."""
    joint = model.body_jntadr[model.body(body).id]
    data.joint(joint).qpos[:] = (*xyz, 1.0, 0.0, 0.0, 0.0)
    data.joint(joint).qvel[:] = 0.0

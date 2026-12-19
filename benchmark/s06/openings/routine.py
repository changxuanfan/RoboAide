import mujoco
import numpy as np

from .nursery import prepare as base_prepare


def prepare(b, setup):
    m, d = b.model, b.data
    if setup.get("service") == "D06-12" and getattr(b, "family_key", None):
        b.set_switch("wipes_warmer_power", "on")
        b.set_switch("lotion_pump_lock", "on")
        d.joint("cart_wipes_flap").qpos[0] = 2.0
    if getattr(b, 'family_key', None) == 'D06-20':
        # Stack the toy plate on the existing puzzle, freeing a floor pocket
        # within the same chest. No object is removed or made non-colliding.
        plate, = [i for i in range(m.nbody) if m.body(i).name.startswith('chest_food_plate_')
                  and m.body_jntadr[i] >= 0 and m.jnt_type[m.body_jntadr[i]] == mujoco.mjtJoint.mjJNT_FREE]
        d.joint(int(m.body_jntadr[plate])).qpos[:3] = [1.25, .132, .264]
    if getattr(b, 'family_key', None) == 'D06-16':
        # Park the loaded hamper at the laundry area, not under the door swing.
        origin = int(m.body_jntadr[m.body('laundry_hamper_body').id])
        shift = np.array([2.10, 2.085]) - d.joint(origin).qpos[:2]
        for i in range(m.nbody):
            if m.body(i).name.startswith(('laundry_hamper_', 'hamper_old_sheet_', 'peg_sun_hat_')):
                j = int(m.body_jntadr[i])
                if j >= 0 and m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                    d.joint(j).qpos[:2] += shift
        # One parked cart, including all supplies, fits the recessed strip
        # between the dresser and wardrobe. Keep free roots and wheel joints.
        cart = int(m.body_jntadr[m.body('care_cart_cart').id])
        old = d.joint(cart).qpos[:2].copy()
        turn = np.array([[0., 1.], [-1., 0.]])
        rotation = np.array([2.**-.5, 0., 0., -2.**-.5])
        for i in range(m.nbody):
            if not m.body(i).name.startswith(('care_cart_', 'cart_')):
                continue
            j = int(m.body_jntadr[i])
            if j >= 0 and m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                pose = d.joint(j).qpos
                pose[:2] = [2.945, 3.335] + turn @ (pose[:2] - old)
                mujoco.mju_mulQuat(pose[3:], rotation, pose[3:].copy())
        d.joint('wardrobe_door_l').qpos[0] = .58
        d.joint('wardrobe_door_r').qpos[0] = .65
    if setup.get("cart_clear"):
        # Park the whole stocked cart to the east before the nappy drawer is used.
        for i in range(m.nbody):
            if m.body(i).name.startswith(("cart_", "care_cart_")):
                j = int(m.body_jntadr[i])
                if j >= 0 and m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                    d.joint(j).qpos[0] += .48
    if setup.get("open_wardrobe"):
        d.joint("wardrobe_door_r").qpos[0] = .65
    for name, value in setup.get("items", {}).items():
        j = m.body_jntadr[m.body(name).id]
        if j < 0 or m.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError(name)
        d.joint(j).qpos[:] = value
        d.joint(j).qvel[:] = 0
    base_prepare(b, setup)

from .handling import prepare as _prepare


def prepare(b, setup):
    _prepare(b, setup)
    if getattr(b, 'family_key', None) == 'D06-16':
        arm = b.data.joint('changing_sconce_arm')
        arm.qpos[0] = .74
        arm.qvel[0] = 0.

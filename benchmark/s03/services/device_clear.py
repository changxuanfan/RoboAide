"""Device release in S03, counting only the owner's feet as rug supports."""

from roboaide.physics import contacts

_G1_FEET = frozenset(("robot/left_ankle_roll_link", "robot/right_ankle_roll_link"))


def clear_g1(b):
    """Exclude every active non-floor robot contact, including the rug above the ankles."""
    if b.robot_state()["holding"]:
        return False
    table = contacts.table(b.model, b.data)
    for i, j in table.body[table.active]:
        if (i in b.robot_bodies) == (j in b.robot_bodies):
            continue
        link, env = (i, j) if i in b.robot_bodies else (j, i)
        name = b.model.body(env).name
        if not env or name.startswith("world__cell"):
            continue
        if name in ("rug_living_rug", "runner_foyer_rug") and b.model.body(link).name in _G1_FEET:
            continue
        return False
    return True

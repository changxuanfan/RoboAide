"""X06 opening only: translate the free rollator and its hanging basket together."""

from math import dist, isfinite

_SERVICES = frozenset(f"X06-{n:02d}" for n in range(1, 11))
_REAR = "s03/rollator_four_wheel_rear"
_BASKET = "s03/rollator_basket_hooked_basket"
_BAY = (1.005, -0.755)  # rear origin in HOME coordinates, not the S03 local frame


def foyer_opening(b, setup, spec):
    """Add two xyz entries to a detached stage before configure() and the normal settle."""
    if setup.get("service") not in _SERVICES:
        return spec
    if b.t or "shell_door_s06_" not in spec.get("doors", {}):
        raise ValueError("Expected a fresh nursery entrance opening")
    stage = dict(spec["stage"])
    if any(name in stage or name + "_free" in spec.get("opening", {}) for name in (_REAR, _BASKET)):
        raise ValueError("Conflicting rollator placement")

    # Reject a different source placement, including a detached basket. The
    # reference is a guard, not a replacement for the two actual free poses.
    rear, basket = (tuple(b.data.joint(name + "_free").qpos) for name in (_REAR, _BASKET))
    for pose, origin in ((rear, (7.25, 3.29, 0.0)), (basket, (7.25, 3.26967, 0.300))):
        if (
            len(pose) != 7
            or not all(map(isfinite, pose))
            or dist(pose[:3], origin) > 0.001
            or dist(pose[3:], (1.0, 0.0, 0.0, 0.0)) > 0.001
        ):
            raise ValueError("Unexpected rollator or basket opening pose")

    # Three coordinates leave both quaternions and all mechanism joints intact.
    # configure() keeps each staged tree awake; neither gets a permanent lock.
    x, y = _BAY
    stage[_REAR] = [x, y, rear[2]]
    stage[_BASKET] = [x + (basket[0] - rear[0]), y + (basket[1] - rear[1]), basket[2]]
    return dict(spec, stage=stage)

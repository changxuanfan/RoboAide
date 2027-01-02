"""Let loaded tableware settle before switching to contact-driven wake-up."""

import mujoco

from robocare.physics import speed


def settle(backend, setup, *items):
    m = backend.model
    setup["tableware"] = {}
    for name in items:
        body = m.body(name).id
        tree = int(m.body_treeid[body])
        if tree < 0:
            raise ValueError("Expected a dynamic tabletop item")
        setup["tableware"][body] = int(m.tree_sleep_policy[tree])
        m.tree_sleep_policy[tree] = int(mujoco.mjtSleepPolicy.mjSLEEP_NEVER)


def begin_capture(backend, setup):
    # A light pinch can produce a pressure spike if contact itself first
    # wakes the loaded support. Start solving as the fingers approach.
    items = setup.pop("tableware")
    fingers = getattr(backend.robot, "hand_bodies", None)
    if not fingers or not backend.sleep:
        return  # retain continuous solving without a known hand layout
    m = backend.model
    backend.approach = speed.approach_guard(m, items, fingers)
    for body, policy in items.items():
        m.tree_sleep_policy[m.body_treeid[body]] = policy

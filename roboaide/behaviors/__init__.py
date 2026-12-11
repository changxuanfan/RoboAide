"""Stateful object behaviours: real joints drive scripted phenomena.

Usage:
    from roboaide.behaviors import World
    world = World(model, data, bindings, frames=..., fields=...)
    every physics step: mujoco.mj_step(model, data); world.step()
    world.observables()  ->  {'behaviour.key': value, '@field.key': value}
"""
from . import devices as types
from . import fields  # the behaviour types S01 binds; types S01 does not bind are not imported here
from .core import (
    IN_KINDS,
    OUT_PHYS,
    OUT_VIS,
    TYPES,
    Behavior,
    BindingError,
    In,
    Obs,
    Out,
    Port,
    Timeline,
    World,
    describe_types,
    register,
    visual_state_at,
)

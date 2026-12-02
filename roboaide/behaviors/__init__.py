"""Stateful object behaviours: real joints drive scripted phenomena.

Usage:
    from roboaide.behaviors import World
    world = World(model, data, bindings, frames=..., fields=...)
    every physics step: mujoco.mj_step(model, data); world.step()
    world.observables()  ->  {'behaviour.key': value, '@field.key': value}
"""
from .core import BindingError, In, Out, Obs, Port
from .core import World, Behavior, register, TYPES, describe_types, IN_KINDS, OUT_PHYS, OUT_VIS
from .core import Timeline, visual_state_at
from . import fields, devices as types          # the behaviour types S01 binds; types S01 does not bind are not imported here

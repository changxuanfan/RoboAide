"""Rainbow Robotics RB-Y1 (type A, version 1.2).

    from roboaide.robots import rby1a
    spec = rby1a.build()                         # the patched whole-robot MjSpec, root body base (free joint world_j), can be attached to a scene directly
    drv = rby1a.Driver(model, data, prefix="robot/")
    drv.base_velocity(0.5, 0.0, 0.0, 2.0)        # common interface: returns dict(status, reason, applied)
    ...every simulation step: drv.step(); mujoco.mj_step(model, data)

Calls with the manufacturer's semantics (rby1-sdk) are in native.py: JointPositionCommandBuilder, CartesianCommandBuilder,
ImpedanceControlCommandBuilder, GravityCompensationCommandBuilder, SE2VelocityCommandBuilder, CommandHeaderBuilder (control_hold_time),
FinishCode; SimRobot(driver, step).send_command(rc).get() advances the simulation until the command ends.
The model patches and the source of every number are in patch.py; the specifications are in rby1a/specs.yaml.
"""
from . import native
from .driver import Driver
from .native import (
                     BodyComponentBasedCommandBuilder,
                     CartesianCommandBuilder,
                     CommandHeaderBuilder,
                     ComponentBasedCommandBuilder,
                     GravityCompensationCommandBuilder,
                     ImpedanceControlCommandBuilder,
                     JointPositionCommandBuilder,
                     RobotCommandBuilder,
                     RobotCommandFeedback,
                     SE2VelocityCommandBuilder,
                     SimRobot,
)
from .patch import CAMERA, GROUPS, HOME, JOINTS, build

NAME = "rby1a"

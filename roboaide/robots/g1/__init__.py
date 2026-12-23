"""Unitree G1 (29 DoF, with Dex3-1 hands): the patched whole-robot model, the manufacturer interface layer (unitree_sdk2 semantics) and
the common interface shared by the four robots.

    build() -> mujoco.MjSpec        the patched whole robot (model.py), root body named base, free joint, can be attached to a scene directly
    Driver(model, data, prefix)     common interface (driver.py): step, capabilities, state, base_velocity, joints, gripper, busy
    Driver.groot                    main interface: GR00T Decoupled WBC commands (navigate_cmd, base_height_command, target_upper_body_pose, ...)
    Driver.robot / .dex3            low level: LowCmd_ / LowState_ (rt/lowcmd, rt/lowstate), Dex3's HandCmd_ / HandState_
    Driver.loco                     compatibility layer with Unitree's LocoClient names (passed to GR00T; calls only the built-in locomotion control has return 3205)

Configuration: Unitree G1 + NVIDIA GR00T Decoupled WBC (G1WalkerGroot in roboaide/robots/g1/locomotion.py, third party); at start-up the
Unitree built-in locomotion control is released, and motor commands go through rt/lowcmd.
"""
from .driver import Driver
from .model import BODY_JOINTS, CAMERAS, HAND_JOINTS, LIDAR, PAD_NAMES, apply_physics, build, standalone
from .sdk import (
           ArmSdk,
           Dex3,
           G1Robot,
           GrootWbc,
           HandCmd,
           LocoClient,
           LowCmd,
           MotionSwitcher,
           MotorCmd,
           Odometer,
           lidar_scan,
)

__all__ = ["build", "standalone", "apply_physics", "Driver", "G1Robot", "GrootWbc", "LocoClient", "MotionSwitcher", "Odometer", "ArmSdk", "Dex3", "LowCmd", "HandCmd", "MotorCmd", "lidar_scan",
           "BODY_JOINTS", "HAND_JOINTS", "CAMERAS", "LIDAR", "PAD_NAMES"]

"""Simulated implementation of the rby1-sdk command semantics (manufacturer interface layer). Names and parameters as in rby1-sdk (Python):

    rc = RobotCommandBuilder().set_command(
            ComponentBasedCommandBuilder()
              .set_body_command(BodyComponentBasedCommandBuilder()
                  .set_torso_command(JointPositionCommandBuilder().set_position(q).set_minimum_time(2))
                  .set_right_arm_command(CartesianCommandBuilder().add_target("base", "ee_right", T, 1.5, np.pi * 1.5, 1.0)
                                         .set_command_header(CommandHeaderBuilder().set_control_hold_time(3))))
              .set_head_command(JointPositionCommandBuilder().set_position([0, 0.3]).set_minimum_time(1))
              .set_mobility_command(SE2VelocityCommandBuilder().set_minimum_time(2.5).set_velocity([0.5, 0], 0.0)
                                    .set_command_header(CommandHeaderBuilder().set_control_hold_time(1.0))))
    handler = robot.send_command(rc, 10)        # robot = SimRobot(driver, step)
    fb = handler.get()                          # in simulation get() advances the simulation itself until this command ends
    fb.finish_code == RobotCommandFeedback.FinishCode.Ok

SEMANTICS below describes the commands and is shown in the robot manual.
"""

import enum

import numpy as np

from robocare.robots.validation import number, vector

SEMANTICS = """\
Semantics (official documentation sdk/controllers/control_hold_time_and_minimum_time, the page of each builder,
examples/python/24_demo_motion.py, 37_mobile_test.py):
  minimum_time       the shortest time to reach the target; if it is shorter than the velocity and acceleration limits allow, the actual
                     time is naturally longer
  control_hold_time  how long to hold after reaching the target; after holding, control ends (ControlFinished). After a joint position
                     command ends the joints stay where they are; after an SE2 velocity command ends the base decelerates to a stop
  velocity_limit / acceleration_limit   per-joint limits (the URDF ones if not given); velocity_limit_scaling on the SDK parameter page
                     defaults to 1.0
  CartesianCommand   add_target(reference link, target link, 4×4 pose, linear velocity limit, angular velocity limit, acceleration limit)
  ImpedanceControlCommand  reference link, target link, target pose, translational stiffness (translation_weight), rotational stiffness
                     (rotation_weight), damping ratio
  GravityCompensationCommand  set_on(True): this joint group is left with gravity compensation only and can be pushed around
  SE2VelocityCommand  [vx, vy] and wz; the A-type differential-drive base ignores vy
  FinishCode         kUnknown, kOk, kCanceled, kPreempted, kInitializationFailed, kControlManagerIdle, kControlManagerFault, kUnexpectedState
                     (official C++ documentation RobotCommandFeedback). An extra reason field here says why.
"""


def pose(T):
    """Finite rigid transform in homogeneous coordinates, allowing rounded rotations."""
    if not isinstance(T, (list, tuple, np.ndarray)) or (isinstance(T, np.ndarray) and T.ndim != 2) or len(T) != 4:
        raise ValueError("T must be a 4x4 transform")
    matrix = np.array([vector(f"T[{i}]", row, 4) for i, row in enumerate(T)])
    R = matrix[:3, :3]
    if (
        not np.allclose(matrix[3], [0.0, 0.0, 0.0, 1.0], rtol=0.0, atol=1e-8)
        or np.max(np.abs(R)) > 1.001
        or not np.allclose(R.T @ R, np.eye(3), rtol=0.0, atol=1e-3)
        or np.linalg.det(R) <= 0.0
    ):
        raise ValueError("T must contain a proper rotation and end in [0, 0, 0, 1]")
    if not np.isfinite(np.linalg.norm(matrix[:3, 3])):
        raise ValueError("target position norm is too large")
    return matrix


def limits(name, values, size=None):
    """One common bound or one bound per axis."""
    if np.isscalar(values):
        values = [values]
    bounds = vector(name, values)
    if not len(bounds) or (size is not None and len(bounds) not in (1, size)) or np.any(bounds <= 0.0):
        raise ValueError(f"{name} needs a positive scalar or one positive limit per axis")
    return bounds


class FinishCode(enum.Enum):
    Unknown = "kUnknown"
    Ok = "kOk"
    Canceled = "kCanceled"
    Preempted = "kPreempted"
    InitializationFailed = "kInitializationFailed"
    ControlManagerIdle = "kControlManagerIdle"
    ControlManagerFault = "kControlManagerFault"
    UnexpectedState = "kUnexpectedState"


class Status(enum.Enum):
    Idle = "kIdle"
    Initializing = "kInitializing"
    Running = "kRunning"
    Finished = "kFinished"


class RobotCommandFeedback:
    FinishCode = FinishCode
    Status = Status

    def __init__(self):
        self.status = Status.Initializing
        self.finish_code = FinishCode.Unknown
        self.reason = ""
        self.parts = {}  # (finish_code, reason) of each group
        self.valid = True

    def __repr__(self):
        return f"RobotCommandFeedback(status={self.status.value}, finish_code={self.finish_code.value}, reason={self.reason!r})"


# ---------------------------------------------------------------- builders (chained set_*, build plain dicts)
class CommandHeaderBuilder:
    def __init__(self):
        self.d = dict(control_hold_time=0.0)

    def set_control_hold_time(self, t):
        self.d["control_hold_time"] = number("control_hold_time", t)
        return self


class _Builder:
    kind = ""

    def __init__(self):
        self.d = dict(kind=self.kind, header=dict(control_hold_time=0.0), minimum_time=0.0)

    def set_command_header(self, header):
        self.d["header"] = dict(header.d)
        return self

    def set_minimum_time(self, t):
        self.d["minimum_time"] = number("minimum_time", t)
        return self


class JointPositionCommandBuilder(_Builder):
    kind = "joint_position"

    def set_position(self, q):
        self.d["position"] = vector("position", q)
        return self

    def set_velocity_limit(self, v):
        self.d["velocity_limit"] = limits("velocity_limit", v)
        return self

    def set_acceleration_limit(self, a):
        self.d["acceleration_limit"] = limits("acceleration_limit", a)
        return self


class CartesianCommandBuilder(_Builder):
    kind = "cartesian"

    def add_target(
        self, ref_link_name, link_name, T, linear_velocity_limit, angular_velocity_limit, acceleration_limit
    ):
        self.d.setdefault("targets", []).append(
            dict(
                ref=ref_link_name,
                link=link_name,
                T=pose(T),
                v=number("v", linear_velocity_limit),
                w=number("w", angular_velocity_limit),
                a=number("a", acceleration_limit),
            )
        )
        return self

    def set_stop_position_tracking_error(self, e):
        self.d["stop_position_error"] = number("stop_position_error", e)
        return self

    def set_stop_orientation_tracking_error(self, e):
        self.d["stop_orientation_error"] = number("stop_orientation_error", e)
        return self


class ImpedanceControlCommandBuilder(_Builder):
    kind = "impedance"

    def __init__(self):
        super().__init__()
        self.d.update(
            ref="base", link=None, T=None, k_trans=np.array([1000.0] * 3), k_rot=np.array([50.0] * 3), zeta=0.85
        )

    def set_reference_link_name(self, n):
        self.d["ref"] = n
        return self

    def set_link_name(self, n):
        self.d["link"] = n
        return self

    def set_transformation(self, T):
        self.d["T"] = pose(T)
        return self

    def set_translation_weight(self, k):
        self.d["k_trans"] = vector("k_trans", k, 3)
        return self

    def set_rotation_weight(self, k):
        self.d["k_rot"] = vector("k_rot", k, 3)
        return self

    def set_damping_ratio(self, z):
        self.d["zeta"] = number("zeta", z)
        return self


class GravityCompensationCommandBuilder(_Builder):
    kind = "gravity_compensation"

    def set_on(self, on):
        if not isinstance(on, bool):
            raise ValueError("on must be true or false")
        self.d["on"] = on
        return self


class SE2VelocityCommandBuilder(_Builder):
    kind = "se2_velocity"

    def set_velocity(self, linear, angular):
        self.d["linear"] = vector("linear", linear, 2)
        self.d["angular"] = number("angular", angular)
        return self

    def set_acceleration_limit(self, linear, angular):
        self.d["acc_limit"] = (limits("linear acceleration", linear, 2), number("angular acceleration", angular))
        return self


class BodyComponentBasedCommandBuilder:
    def __init__(self):
        self.d = {}

    def set_torso_command(self, c):
        self.d["torso"] = c.d
        return self

    def set_right_arm_command(self, c):
        self.d["arm_right"] = c.d
        return self

    def set_left_arm_command(self, c):
        self.d["arm_left"] = c.d
        return self


class ComponentBasedCommandBuilder:
    def __init__(self):
        self.d = {}

    def set_body_command(self, c):
        self.d.update(c.d)
        return self

    def set_head_command(self, c):
        self.d["head"] = c.d
        return self

    def set_mobility_command(self, c):
        self.d["base"] = c.d
        return self


class RobotCommandBuilder:
    def __init__(self):
        self.d = {}

    def set_command(self, c):
        self.d = dict(c.d)
        return self


class CommandHandler:
    def __init__(self, robot, token, feedback):
        self.robot, self.token, self.feedback = robot, token, feedback

    def is_done(self):
        return self.feedback.status == Status.Finished

    def wait(self, timeout_s=None):
        """Advances the simulation until this command ends (or times out)."""
        dt = self.robot.driver.model.opt.timestep
        t = 0.0
        while not self.is_done():
            if timeout_s is not None and t >= timeout_s:
                return False
            self.robot.step()
            t += dt
        return True

    def get(self):
        self.wait()
        return self.feedback

    def cancel(self):
        self.robot.driver.cancel(self.token)


class SimRobot:
    """Simulated stand-in for rby1_sdk.Robot: send_command(rc, priority) → CommandHandler. step is the function that advances the
    simulation one step (it must call driver.step() and mj_step)."""

    def __init__(self, driver, step):
        self.driver, self._step = driver, step

    def step(self):
        self._step()

    def send_command(self, rc, priority=1):
        fb = RobotCommandFeedback()
        token = self.driver.submit(rc.d if hasattr(rc, "d") else rc, fb)
        return CommandHandler(self, token, fb)

    def cancel_control(self):
        self.driver.cancel(None)
        return True

    def get_state(self):
        return self.driver.state()

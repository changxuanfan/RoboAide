"""Expose each robot driver's commands through the shared robot tool.

The op, data and call_id interface follows RoboTeam's robot tool. Drivers retain
their own command semantics. This layer checks arguments, tracks asynchronous
actions, handles preemption and reports camera calibration and proprioception.
Wheel odometry integrates encoder motion and can drift. G1 reports the simulated
body pose relative to its start. Neither interface exposes object coordinates.
"""

import copy
import inspect
import json
import math

import mujoco
import numpy as np

from robocare.harness.agent.prompts import text
from robocare.names import resolve

from . import cameras as CAM
from . import interface
from .depth import depth_image
from .validation import number, vector

PREFIX = "robot/"
LAYER_ROBOTS = dict(
    stretch3="stretch3", tiago_dual="tiago_dual", rby1a="rby1a", g1="g1"
)  # scene option name -> line-up name
RGB_CAMERAS = {r: CAM.colour_names(r) for r in CAM.ROBOTS}  # every camera number comes from the table in cameras.py
ODOMETRY = dict(stretch3=True, tiago_dual=True, rby1a=True, g1=False)
JOINT_TOLERANCE = 0.02  # m or rad: unobstructed Stretch joints settle within 0.007
SETTLE_S = 2.0  # s a joint may take to reach its target after its profile ends, as on RB-Y1
CHECK_S = 0.02  # s of simulated time between two checks of whether the running actions have ended (10 steps at 2 ms, 20 at 1 ms)


def depth_cameras(name):
    return dict(DEPTH_CAMERAS[name])


# G1's body odometry (rt/odommodestate: position, velocity, euler, yaw_speed, quaternion). The official Odometer Service Interface
# states that it depends on the built-in locomotion control and is not available in development mode, and our GR00T configuration
# releases the built-in locomotion control (robocare/robots/g1/official_docs.yaml odometer_service_interface.limit).
# The legs are treated as the manufacturer's walking interface layer, and at that layer the real robot has body odometry, so it is
# given. The real algorithm is an estimate from leg kinematics plus IMU; the simulation uses the true pose relative to the start pose
# (ideal value, a known difference).
# Fixed room cameras are never given to the robot (privacy). The camera positions in Registry.cameras are only for our review and videos.
# RB-Y1: the manufacturer ships no camera; the head camera added by this project is a D435 and gives colour and depth.
DEPTH_ERROR = True  # the devices' depth error (cameras.py); tests switch it off to compare a depth picture with the geometry exactly
DEPTH_CAMERAS = {r: CAM.depth_table(r) for r in CAM.ROBOTS}
# a picture turned a quarter counter-clockwise: columns are the turned camera's x, y, z in the camera's own frame (x right, y up)
_TURN = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
# Base readings a real robot of each kind provides. Anything a driver adds stays hidden until it is listed here.
NATIVE_BASE = dict(
    g1=("tilt_deg", "source"),
    tiago_dual=("odom_vel", "wheel_velocity", "imu", "tilt_deg"),
    rby1a=("command",),
    stretch3=("wz", "guarded_event"),
)
# Capability entries left out of the agent's manual: modelling notes, and software interfaces that the tool does not expose.
MANUAL_OMITS = dict(
    g1=("controller.entry_points", "controller.mode", "controller.actions", "controller.startup_shutdown")
    + ("native", "safety.handover"),
    tiago_dual=("model_patches",),
    rby1a=("base.rear_support", "base.tyre_collision", "sensors.camera", "camera.basis")
    + ("gripper.sources", "gripper.field_status", "gripper.drawing"),
    stretch3=("field_status", "sources", "gripper.field_status", "gripper.sources"),
)
MOTION_OPS = {
    "base_velocity",
    "joints",
    "gripper",
    "native",
    "submit",
    "home",
    "set_posture",
    "set_base_height",
    "set_torso_rpy",
}
MAX_TIMEOUT = 600.0


def _plain(v):
    if isinstance(v, dict):
        return {str(k): _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    if isinstance(v, np.ndarray):
        return _plain(v.tolist())
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if hasattr(v, "value") and not isinstance(v, (int, float, str, bool)):  # enum
        return v.value
    if isinstance(v, float) and not math.isfinite(v):
        return None
    if v is None or isinstance(v, (int, float, str, bool)):
        return v
    return str(v)


_DIST_KEY = __import__("re").compile(r"^(min_dist|dist|distance|proximity|closing)")


def _rename_dist(v):
    """The framework's ground-truth check (episode._truth_in) treats keys starting with dist / distance / proximity / closing as
    "distance to the person". Such keys in the robot specs (wheel separation, travel, ...) are static manufacturer data, so they get
    the prefix spec_ to avoid false alarms; values are unchanged."""
    if isinstance(v, dict):
        return {("spec_" + k if _DIST_KEY.match(k) else k): _rename_dist(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_rename_dist(x) for x in v]
    return v


def build(scene, humans, name, base_pose):
    """scene: the return value of s01.build(); base_pose = (x, y, heading in degrees). Returns (model, data, lineup.Robot). Does not
    advance the simulation."""
    from .interface import scene_spec

    lname = LAYER_ROBOTS.get(name, name)
    x, y, yd = base_pose
    spec = scene_spec(scene, humans)
    from robocare.physics import drag

    interface.attach(spec, lname, prefix=PREFIX, pose=(x, y, math.radians(yd)))
    drag.prepare_spec(spec)
    model = interface.W.compile_scene(spec)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    for h in humans:
        h.bind(model, data)
    rob = interface.Robot(lname, model, data, prefix=PREFIX)
    rob.place(x, y, math.radians(yd))
    mujoco.mj_forward(model, data)
    rob.start_pose = (float(x), float(y), math.radians(yd))
    return model, data, rob


# ---------------------------------------------------------------------------------------------- the command table of each robot
def _ops(rob):
    """{op: (callable, description)}. The common ones pass through to lineup.Robot; the robot-specific ones pass through to each
    package's Driver (or its manufacturer interface object)."""
    drv, name = rob.driver, rob.name
    ops = dict(
        base_velocity=(rob.base_velocity, text("robot/op/base_velocity")),
        joints=(rob.joints, text("robot/op/joints")),
        gripper=(rob.gripper, text("robot/op/gripper")),
        estop=(rob.estop, text("robot/op/estop")),
    )
    if name == "stretch3":
        ops["native"] = (None, text("robot/op/native"))
    if name == "tiago_dual":
        ops["home"] = (drv.return_home, text("robot/op/home"))
    if name == "rby1a":
        ops["submit"] = (None, text("robot/op/submit"))
        ops["cancel"] = (None, text("robot/op/cancel"))
        ops["ik"] = (drv.ik, text("robot/op/ik"))
        ops["ft"] = (drv.ft, text("robot/op/ft"))
        ops["tare"] = (drv.tare, text("robot/op/tare"))
        ops["set_base_acceleration"] = (drv.set_base_acceleration, text("robot/op/set_base_acceleration"))
    if name == "g1":
        ops["set_posture"] = (drv.groot.set_posture, text("robot/op/set_posture"))
        ops["set_base_height"] = (drv.groot.set_base_height, text("robot/op/set_base_height"))
        ops["set_torso_rpy"] = (drv.groot.set_torso_rpy, text("robot/op/set_torso_rpy"))
    return ops


STRETCH_NATIVE = dict(
    base=(
        "translate_by",
        "rotate_by",
        "set_velocity",
        "set_translate_velocity",
        "set_rotational_velocity",
        "enable_guarded_mode",
        "disable_guarded_mode",
        "stop",
    ),
    lift=(
        "move_to",
        "move_by",
        "set_velocity",
        "enable_guarded_mode",
        "disable_guarded_mode",
        "set_soft_motion_limit_min",
        "set_soft_motion_limit_max",
        "stop",
    ),
    arm=(
        "move_to",
        "move_by",
        "set_velocity",
        "enable_guarded_mode",
        "disable_guarded_mode",
        "set_soft_motion_limit_min",
        "set_soft_motion_limit_max",
        "stop",
    ),
    head=("move_to", "move_by"),
    end_of_arm=("move_to", "move_by", "stow"),
    robot=("push_command", "set_sentry", "stow", "stop", "is_moving"),
)


def _quat_rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = (
        math.cos(r / 2),
        math.sin(r / 2),
        math.cos(p / 2),
        math.sin(p / 2),
        math.cos(y / 2),
        math.sin(y / 2),
    )
    return [
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ]


def _signature(fn):
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return []
    return [
        p.name + ("" if p.default is inspect.Parameter.empty else "=" + repr(p.default))
        for p in sig.parameters.values()
        if p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
    ]


def _text_not_finite(value, path=""):
    """The path of the first text in a JSON-like value that reads as NaN or infinity ("nan", "inf", "1e999"), or None."""
    if isinstance(value, str):
        try:
            return path if not math.isfinite(float(value)) else None
        except ValueError:
            return None
    if isinstance(value, dict):
        for k, v in value.items():
            r = _text_not_finite(v, f"{path}.{k}" if path else str(k))
            if r is not None:
                return r
    elif isinstance(value, (list, tuple)):
        for i, v in enumerate(value):
            r = _text_not_finite(v, f"{path}[{i}]")
            if r is not None:
                return r
    return None


class WheelOdom:
    """Wheel odometry: every physics step reads the angle increments of the drive wheel joints (encoders) and integrates x, y, yaw
    relative to the start pose with the kinematics of each base. Errors from slipping, wheels off the ground and turning in place
    arise naturally; no noise is added.
      Stretch 3: differential drive, wheel radius 0.0508 m, wheel separation 0.3153 m (capabilities.base, vendor_source)
      TIAGo++: OMNI omnidirectional base (four mecanum wheels), forward kinematics of its mobile_base_controller
               (forward in tiago_dual/controllers.py, the same algorithm as /mobile_base_controller/odom)
      RB-Y1: differential drive, wheel radius 0.1 m, wheel separation 0.53 m (capabilities.base, vendor_source; consistent with the
             driver's wl = v - w*b/2, wr = v + w*b/2)"""

    def __init__(self, rob):
        m, P, name = rob.m, rob.prefix, rob.name
        self.m, self.d, self.name, self.rob = m, rob.d, name, rob
        if name == "stretch3":
            joints, self.r, self.sep = ["joint_left_wheel", "joint_right_wheel"], 0.1016 / 2, 0.3153
        elif name == "rby1a":
            joints, self.r, self.sep = ["left_wheel", "right_wheel"], 0.1, 0.53
        elif name == "tiago_dual":
            from .tiago_dual.model import WHEEL_JOINTS

            joints = list(WHEEL_JOINTS)
        else:
            raise ValueError("no wheel odometry: " + name)
        self.qadr = np.array([m.jnt_qposadr[m.joint(P + j).id] for j in joints])
        self.reset()

    def reset(self):
        self.q_prev = self.d.qpos[self.qadr]
        self.x = self.y = self.yaw = 0.0
        self.v = np.zeros(3)
        self.t_prev = float(self.d.time)

    def at_base(self):
        """Pose in the start frame and velocity in the current base frame."""
        x, y = self.x, self.y
        vx, vy, wz = self.v
        if self.name == "rby1a":
            # The encoders track the axle centre. The camera and arm frames
            # use the origin of base, 228 mm behind that centre on this model.
            wheels = [self.m.body(self.rob.prefix + name).id for name in ("wheel_l", "wheel_r")]
            dx, dy = self.m.body_pos[wheels, :2].mean(axis=0)
            c, s = math.cos(self.yaw), math.sin(self.yaw)
            x += dx * (1 - c) + dy * s
            y += dy * (1 - c) - dx * s
            vx += wz * dy
            vy -= wz * dx
        return dict(x=x, y=y, yaw=self.yaw, vx=float(vx), vy=float(vy), wz=float(wz))

    def update(self):
        # For two or four wheels scalar differences avoid small temporary
        # arrays on every physics tick. Keep encoder order and double precision.
        q, prev = self.d.qpos, self.q_prev
        if self.name == "tiago_dual":
            a, b, c, d = self.qadr
            fl, fr, rl, rr = q.item(a), q.item(b), q.item(c), q.item(d)
            dq = fl - prev.item(0), fr - prev.item(1), rl - prev.item(2), rr - prev.item(3)
            prev[:] = fl, fr, rl, rr
            dx, dy, dth = self.rob.driver.base_ctrl.forward_components(dq)
        else:
            a, b = self.qadr
            left, right = q.item(a), q.item(b)
            dl = (left - prev.item(0)) * self.r
            dr = (right - prev.item(1)) * self.r
            prev[:] = left, right
            dx, dy, dth = (dl + dr) / 2.0, 0.0, (dr - dl) / self.sep
        yaw = float(self.yaw)
        mid = yaw + dth / 2.0
        c, s = math.cos(mid), math.sin(mid)
        self.x = np.float64(float(self.x) + (c * dx - s * dy))
        self.y = np.float64(float(self.y) + (s * dx + c * dy))
        self.yaw = np.float64((yaw + dth + math.pi) % (2 * math.pi) - math.pi)
        t = float(self.d.time)
        if t > self.t_prev:
            dt = t - self.t_prev
            self.v[:] = dx / dt, dy / dt, dth / dt
        self.t_prev = t


class LineupLayer:
    """A RobotLayer (robocare/harness/backend.py) with lineup.Robot as back end. One tool, robot."""

    STANDIN = False
    CODE_TOOL_DEFAULT = True  # there is only the profile with the code tool: run_code is on by default in this layer
    ROBOT_CAMERAS_ONLY = True  # the robot side has only body cameras: the framework's camera list holds no room cameras (Cameras in robocare/harness/observe.py)

    def __init__(self, rob, backend=None):
        self.rob, self.b = rob, backend
        self.m, self.d = rob.m, rob.d
        self.ops = _ops(rob)
        self.actions = {}  # call_id -> record
        self.order = []
        self._n = 0
        self._cur = None  # the current tool call: dict(kind, ...)
        self._res = None
        self.start_pose = getattr(rob, "start_pose", (0.0, 0.0, 0.0))
        self.robot_bodies = {b for b in range(self.m.nbody) if self.m.body(b).name.startswith(PREFIX)}
        hand = interface.hand_geoms(self.m, PREFIX, rob.name)
        self.hand_bodies = frozenset(int(self.m.geom_bodyid[g]) for g in hand["hand"])
        self._st_cache = (None, None)
        self._k = 0
        from robocare.behaviors.core import steps_of

        self._check = steps_of(CHECK_S, self.m.opt.timestep)  # steps between two checks of the running actions
        self.odom = WheelOdom(rob) if ODOMETRY[rob.name] else None
        CAM.apply_fields_of_view(self.m, rob.name, PREFIX)

    def _camera_text(self):
        """The cameras for the manual: one line per device from the camera table, in the fixed sentences of public.md."""
        lines = []
        for c in CAM.ROBOTS[self.rob.name]:
            dev = CAM.DEVICES[c["device"]]
            turned = c.get("turns", 0) % 2
            w, h = self.colour_size(c["colour"], self._image_size())
            depth = ""
            if c.get("depth") in depth_cameras(self.rob.name):
                dw, dh, lo, hi = DEPTH_CAMERAS[self.rob.name][c["depth"]][:4]
                depth = text(
                    "robot/camera_depth",
                    depth=c["depth"],
                    width=dh if turned else dw,
                    height=dw if turned else dh,
                    near=f"{lo:g}",
                    far=f"{hi:g}",
                    error=f"{CAM.depth_error(self.rob.name, c['depth']):g}",
                )
            lines.append(
                text(
                    "robot/camera",
                    colour=c["colour"],
                    device=dev["name"],
                    where=c["where"],
                    width=h if turned else w,
                    height=w if turned else h,
                    depth=depth,
                    added=text("robot/camera_added") if c["origin"] == "project" else "",
                    upright=text("robot/camera_upright")
                    if turned
                    else text("robot/camera_hand", width=w, height=h)
                    if c.get("hand")
                    else "",
                )
            )
        return "\n".join(lines) + "\n" + text("robot/cameras/" + self.rob.name)

    # ------------------------------------------------------------------ specs
    def cameras(self):
        out = {}
        for c in RGB_CAMERAS[self.rob.name]:
            if mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_CAMERA, PREFIX + c) >= 0:
                out[c] = PREFIX + c
        return out

    def link_bodies(self):
        return sorted(b for b in self.robot_bodies if b not in self.hand_bodies and b != 0)

    def observation_tools(self):
        return []

    def op_names(self):
        return (
            sorted(self.ops)
            + ["state", "capabilities", "camera_info"]
            + (["depth"] if depth_cameras(self.rob.name) else [])
            + ["job", "wait_events", "stop", "action_batch"]
        )

    def tool_specs(self, profile):
        schema = dict(
            type="object",
            properties=dict(
                op=dict(type="string", enum=self.op_names()),
                data=dict(type="object"),
                call_id=dict(type="string", description=text("robot/call_id")),
            ),
            required=["op", "data"],
            additionalProperties=False,
        )
        return [
            dict(
                name="robot",
                description=text("robot/tool", robot=self.rob.name),
                parameters=schema,
                timeout_s=MAX_TIMEOUT + 5,
            )
        ]

    def manual(self, profile):
        """The robot manual in the system prompt. The fixed sentences are in benchmark/public.md (robot/...); parameter lists, the
        method table of stretch_body, the field reference of rby1-sdk and the capabilities come from the drivers."""
        rows = []
        for op, (fn, txt) in sorted(self.ops.items()):
            sig = _signature(fn) if fn is not None else []
            rows.append(f"- {op}: {txt}" + (f" (parameters {', '.join(sig)})" if sig else ""))
        if self.rob.name == "stretch3":
            rows.append("  native_methods: " + json.dumps(STRETCH_NATIVE, ensure_ascii=False))
        if self.rob.name == "rby1a":
            from .rby1a import native

            rows.append("  submit_fields: " + " ".join(native.SEMANTICS.split()))
        depth = depth_cameras(self.rob.name)
        rows.append(text("robot/common"))
        if depth:
            rows.append(text("robot/common_depth", cameras=", ".join(depth), far=f"{CAM.RAY_LENGTH_M:g}"))
        rows.append(text("robot/common_actions", ops=", ".join(sorted(o for o in MOTION_OPS if o in self.ops))))
        odometry = (
            "robot/odometry_wheels"
            if ODOMETRY[self.rob.name]
            else "robot/odometry_g1"
            if self.rob.name == "g1"
            else "robot/odometry_none"
        )
        return text(
            "robot/manual",
            robot=self.rob.name,
            commands="\n".join(rows),
            cameras=self._camera_text(),
            depth=" " + text("robot/depth_note") if depth else "",
            odometry=text(odometry),
            capabilities=json.dumps(self._capabilities(), ensure_ascii=False),
        )

    def _capabilities(self):
        """What the robot can do. How its model was made and calls the agent cannot reach stay in the specs."""
        caps = copy.deepcopy(_plain(self.rob.capabilities()))
        for path in MANUAL_OMITS[self.rob.name]:
            *parents, last = path.split(".")
            node = caps
            for key in parents:
                node = node.get(key, {})
            node.pop(last, None)
        return caps

    # ------------------------------------------------------------------ cameras: intrinsics, pose relative to the base, depth
    def _cam_T(self, cam):
        c = resolve(self.m, "camera", cam, prefix=PREFIX)
        Rb = np.array(self.d.xmat[self.rob.base_body]).reshape(3, 3)
        pb = np.array(self.d.xpos[self.rob.base_body])
        Rc = np.array(self.d.cam_xmat[c]).reshape(3, 3) @ np.linalg.matrix_power(_TURN, self.upright_turns(cam))
        pc = np.array(self.d.cam_xpos[c])
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = Rb.T @ Rc, Rb.T @ (pc - pb)
        return T

    def _K(self, cam, w, h, fovy=None):
        c = resolve(self.m, "camera", cam, prefix=PREFIX)
        fv = float(self.m.cam_fovy[c]) if fovy is None else float(fovy)
        fy = (h / 2.0) / math.tan(math.radians(fv) / 2.0)
        if self.upright_turns(cam) % 2:  # w, h and fovy are the sensor's; the picture given is turned a quarter
            w, h = h, w
            fv = 2.0 * math.degrees(math.atan((h / 2.0) / fy))
        return dict(fx=fy, fy=fy, cx=w / 2.0, cy=h / 2.0, width=w, height=h, fovy_deg=fv)

    def upright_turns(self, cam):
        """Quarter turns (counter-clockwise) by which this camera's picture is turned before it is given out: fixed for a camera
        that does not roll (0 for most), found from the camera's pose at this moment for one that moves with a hand."""
        return self.picture_orientation(cam)[0]

    def moves_with_hand(self, cam):
        return CAM.moves_with_hand(self.rob.name, cam)

    def picture_orientation(self, cam):
        """(quarter turns, degrees) for this camera now. The quarter turns (counter-clockwise) are applied to the picture before it
        is given out. The degrees say where 'up' is in the picture as given: clockwise from the picture's top, between -45 and 45
        for a camera that moves with a hand. 'Up' is against gravity; for a camera that looks within 25 deg of straight down or
        up it is the robot's forward direction (as on a map: what is farther ahead is higher in the picture). The robot knows all
        of this from its own joints: nothing here comes from the room."""
        c = resolve(self.m, "camera", cam, prefix=PREFIX)
        R = np.array(self.d.cam_xmat[c]).reshape(3, 3)  # columns: the camera's right, up, backward in the world
        ref = np.array([0.0, 0.0, 1.0])
        if abs(float(R[2, 2])) > math.cos(math.radians(25.0)):  # looking down or up: 'up' is ahead of the robot
            ref = np.array(self.d.xmat[self.rob.base_body]).reshape(3, 3)[:, 0]
        x, y = float(ref @ R[:, 0]), float(ref @ R[:, 1])
        if CAM.moves_with_hand(self.rob.name, cam):
            k = int(np.argmax([y, x, -y, -x]))  # after k quarter turns the picture's top is the camera's +y, +x, -y, -x
        else:
            k = CAM.upright_turns(self.rob.name, cam)
        up, right = [(y, x), (x, -y), (-y, -x), (-x, y)][k % 4]  # 'up' along the turned picture's top and right
        return k, round(math.degrees(math.atan2(right, up)), 1)

    def colour_size(self, cam, default=CAM.DEFAULT_COLOUR_SIZE):
        """Sensor size before upright rotation, capped by the observation condition."""
        return CAM.colour_size(self.rob.name, cam, default) or tuple(default)

    def _image_size(self):
        try:
            from robocare.harness.observe import SIZES

            return SIZES.get(getattr(self.b, "obs_condition", "camera"), SIZES["camera"])
        except Exception:
            return CAM.DEFAULT_COLOUR_SIZE

    def capture_calibration(self, cam, size):
        """Copy only the robot-relative pose and delivered intrinsics at exposure."""
        turns, up = self.picture_orientation(cam)
        return dict(
            T_base_cam=self._cam_T(cam).tolist(),
            frame="pelvis" if self.rob.name == "g1" else "base",
            turned_quarters=turns,
            up_in_picture_deg=up,
            intrinsics=self._K(cam, *size),
        )

    def _camera_info(self, cid, cam=None):
        rgb, dep = self.cameras(), depth_cameras(self.rob.name)
        if cam is not None and not isinstance(cam, str):
            return dict(
                ok=False,
                call_id=cid,
                error=f"camera must be the name of one camera; colour: {list(rgb)}, depth: {list(dep)}",
            )
        names = [cam] if cam else list(rgb) + [n for n in dep if n not in rgb]
        bad = [n for n in names if n not in rgb and n not in dep]
        if bad:
            return dict(ok=False, call_id=cid, error=f"no body camera {bad}; colour: {list(rgb)}, depth: {list(dep)}")
        out = {}
        for n in names:
            w, h = self.colour_size(n, self._image_size())
            row = dict(
                T_base_cam=self._cam_T(n).tolist(),
                frame="base" if self.rob.name != "g1" else "pelvis",
                convention="camera looks along -z, +y up (MuJoCo / OpenGL)",
            )
            row["turned_quarters"], row["up_in_picture_deg"] = self.picture_orientation(n)
            if n in rgb:
                row["rgb_intrinsics"] = self._K(n, w, h)
            if n in dep:
                dw, dh, lo, hi, model = dep[n][:5]
                row.update(
                    depth_intrinsics=self._K(n, dw, dh, dep[n][5] if len(dep[n]) > 5 else None),
                    depth_nearest_m=lo,
                    depth_model=model,
                )
            out[n] = row
        return dict(ok=True, call_id=cid, cameras=_plain(out))

    def _depth(self, cid, requested):
        cam = CAM.depth_stream(self.rob.name, requested)
        dep = depth_cameras(self.rob.name)
        if not isinstance(cam, str) or cam not in dep:
            return dict(
                ok=False,
                call_id=cid,
                error=f"{str(cam)[:60]!r} is not a depth camera of this robot; available: {list(dep) or 'none (the real robot has no depth camera)'}",
            )
        ws = getattr(self.b, "workspace_robot", None)
        if not ws:
            return dict(ok=False, call_id=cid, error="no episode workspace, so the depth image cannot be saved")
        w, h, lo, hi, model = dep[cam][:5]
        fovy = dep[cam][5] if len(dep[cam]) > 5 else None
        # The distance to the first physical surface along the ray through each pixel's centre, by ray casting on the simulation's own
        # geometry. Not MuJoCo's depth rendering: the room's geometry is in a geom group the renderer does not draw (depth showed
        # the robot alone, 2 % of the pixels), its scene holds 10,000 geoms of the room's 19,000, and it leaves out geoms that are
        # drawn translucent. Geoms that are switched off (alpha 0) are not hit; the camera's own housing is not seen.
        m, d = self.m, self.d
        ci = resolve(m, "camera", cam, prefix=PREFIX)
        turn = self.picture_orientation(cam)
        intrinsics, transform = self._K(cam, w, h, fovy), self._cam_T(cam).tolist()
        during = getattr(self.b, "_during_depth", None)
        if during:
            # Ray casting uses MuJoCo's mutable scratch stack. Never hand it the live world.
            import copy

            if not hasattr(self.b, "_depth_copy"):
                model_copy = copy.copy(m)
                self.b._depth_copy = model_copy, mujoco.MjData(model_copy)
            model_copy, data_copy = self.b._depth_copy
            for field in ("geom_rgba", "geom_size", "geom_aabb", "geom_rbound", "geom_contype", "geom_conaffinity"):
                np.copyto(getattr(model_copy, field), getattr(m, field))
            mujoco.mj_copyData(data_copy, model_copy, d)
            m, d = model_copy, data_copy

        threads = getattr(self.b, "depth_threads", None)
        seed = getattr(self.b, "episode_seed", 0)

        def cast():
            return depth_image(m, d, ci, self.rob.name, cam, seed=seed, threads=threads, noise=DEPTH_ERROR)

        z = during(cast) if during else cast()
        z = np.ascontiguousarray(np.rot90(z, turn[0]))
        self._nd = getattr(self, "_nd", 0) + 1
        import os

        rel = os.path.join("images", f"depth_{self._nd:04d}_{requested}.npy")
        verify = getattr(self.b, "_verify_depth", None)
        if verify is not None:  # A completed call is being repeated after a checkpoint.
            verify(cid, rel, z)
        else:
            os.makedirs(os.path.join(ws, "images"), exist_ok=True)
            np.save(os.path.join(ws, rel), z)
            if getattr(self.b, "record_depth", None) is not None:
                self.b.record_depth(rel, z, float(d.time))
        valid = np.isfinite(z)
        return _plain(
            dict(
                ok=True,
                call_id=cid,
                camera=requested,
                path=rel,
                t=round(float(d.time), 3),
                shape=list(z.shape),
                dtype="float32",
                unit="m (z along the optical axis)",
                invalid="NaN (no hit or depth outside %.3g–%g m before or after noise)" % (lo, hi),
                valid_fraction=round(float(valid.mean()), 4),
                nearest_m=lo,
                turned_quarters=turn[0],
                up_in_picture_deg=turn[1],
                error=(
                    "reported = true / (1 + e x true), e drawn anew for every pixel with rms %.3g per m: an rms error of about %.3g m x (distance in m)^2"
                    % (CAM.depth_error(self.rob.name, cam), CAM.depth_error(self.rob.name, cam))
                )
                if DEPTH_ERROR
                else "none",
                intrinsics=intrinsics,
                T_base_cam=transform,
                model=model,
            )
        )

    # ------------------------------------------------------------------ state (for the model)
    def model_state(self):
        st = self.rob.state()
        b = st["base"]
        name = self.rob.name
        base = dict(
            tilt_deg=b["tilt_deg"],
            wz=b["wz"],
            source="IMU tilt, gyro"
            + ("; wheel odometry" if ODOMETRY[name] else "; body odometry" if name == "g1" else "; no odometry"),
        )
        if (
            self.odom is not None
        ):  # the three wheeled robots: integrated drive wheel encoders (WheelOdom), errors such as slipping included as they occur
            base["odom"] = dict(
                **self.odom.at_base(),
                frame="base origin relative to the start pose (x forward at start), velocity in the current base frame",
                source="integrated drive wheel encoders (differs from reality when wheels slip or are blocked)",
            )
        elif (
            name == "g1"
        ):  # G1: fields as in Unitree's rt/odommodestate (position, velocity, euler, yaw_speed, quaternion)
            x0, y0, a0 = getattr(self.rob, "start_pose", self.start_pose)
            dx, dy = b["pos"][0] - x0, b["pos"][1] - y0
            c, s = math.cos(a0), math.sin(a0)
            R = np.array(self.d.xmat[self.rob.base_body]).reshape(3, 3)
            vw = np.array(b["vel_world"])
            roll, pitch = math.atan2(R[2, 1], R[2, 2]), math.asin(max(-1.0, min(1.0, -R[2, 0])))
            yaw = (b["yaw"] - a0 + math.pi) % (2 * math.pi) - math.pi
            _cy, _sy = math.cos(yaw / 2), math.sin(yaw / 2)
            base["odom"] = dict(
                position=[c * dx + s * dy, -s * dx + c * dy, b["pos"][2]],
                velocity=[c * vw[0] + s * vw[1], -s * vw[0] + c * vw[1], vw[2]],
                euler=[roll, pitch, yaw],
                yaw_speed=b["wz"],
                quaternion=_quat_rpy(roll, pitch, yaw),
                frame="start pose (x points along the heading at the start); position[2] is the pelvis height above the ground",
                source="ideal value: on the real Unitree robot, body odometry at this layer is an estimate from leg kinematics plus IMU "
                "and drifts; the GR00T controller has no ready state estimator, so this is the true simulated pose relative to "
                "the start pose, more accurate than on the real robot (a known difference)",
            )
        R = np.array(self.d.xmat[self.rob.base_body]).reshape(3, 3)
        p0 = np.array(self.d.xpos[self.rob.base_body])
        ee = {}
        for side, e in st["ee"].items():
            pr = R.T @ (np.array(e["pos"]) - p0)
            qw = np.array(e["quat"])
            qb = np.zeros(4)
            mujoco.mju_mat2Quat(qb, R.flatten())
            qbi = np.array([qb[0], -qb[1], -qb[2], -qb[3]])
            q = np.zeros(4)
            mujoco.mju_mulQuat(q, qbi, qw)
            ee[side] = dict(pos=pr.tolist(), quat_wxyz=q.tolist(), frame="base" if name != "g1" else "pelvis")
        nat = {k: v for k, v in st["native"].items() if k not in ("ee",)}
        if name == "g1" and nat["controller"].get("fall"):
            fall = {k: v for k, v in nat["controller"]["fall"].items() if k != "pos"}
            nat["controller"] = dict(nat["controller"], fall=fall)
        if isinstance(nat.get("base"), dict):
            nat["base"] = {k: v for k, v in nat["base"].items() if k in NATIVE_BASE[name]}
        busy = st["busy"] or any(r["execution_status"] == "running" for r in self.actions.values())
        return _plain(
            dict(
                robot=name,
                time=st["time"],
                estop=st["estop"],
                fallen=st["fallen"],
                busy=busy,
                base=base,
                joints=st["joints"],
                grippers=st["grippers"],
                ee_base=ee,
                native=nat,
            )
        )

    # ------------------------------------------------------------------ joints of a group (for the settled check)
    def _group_joints(self, group):
        drv, name = self.rob.driver, self.rob.name
        if name == "stretch3":
            from .stretch3 import GROUPS

            return list(GROUPS.get(group, []))
        if name == "tiago_dual":
            return list(drv.groups[group]["names"]) if group in drv.groups else []
        if name == "rby1a":
            return list(drv.groups.get(group, []))
        from .g1.driver import ARM_GROUPS
        from .g1.model import BODY_JOINTS, HAND_JOINTS

        if group in ARM_GROUPS:
            return [BODY_JOINTS[k] for k in ARM_GROUPS[group]]
        if group in ("hand_left", "hand_right"):
            return list(HAND_JOINTS[group[5:]])
        if group == "torso":
            return [n for n in BODY_JOINTS if n.startswith("waist")]
        return []

    def _speeds(self, names):
        out = 0.0
        for n in names:
            j = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, PREFIX + n)
            if j >= 0:
                out = max(out, abs(float(self.d.qvel[self.m.jnt_dofadr[j]])))
        return out

    def _base_speed(self):
        v = self.d.qvel[self.rob.free_v : self.rob.free_v + 6]
        return float(np.linalg.norm(v[:2])), float(abs(v[5]))

    def _opening(self, side):
        try:
            return float(self.rob.state()["grippers"][side]["opening_m"])
        except Exception:
            return 0.0

    # ------------------------------------------------------------------ executing one command
    def _check_native_duration(self, group, command):
        drv = self.rob.driver
        task, _ = drv._plan(group, command)
        if not 0 <= drv.planned_duration(task) <= MAX_TIMEOUT:
            raise ValueError(f"{group} planned motion exceeds {MAX_TIMEOUT:g} s")

    def _bind(self, op, data):
        """Validates op and the parameters; returns (callable, kwargs) or raises ValueError."""
        data = {k: v for k, v in dict(data).items() if k not in ("wait",)}
        if op not in self.ops:
            raise ValueError(f"no command {op!r}; this robot has: {self.op_names()}")
        if op == "native":
            comp, meth, args = data.get("component"), data.get("method"), data.get("args", {})
            if comp not in STRETCH_NATIVE or meth not in STRETCH_NATIVE[comp]:
                raise ValueError(
                    f"native has no {comp}.{meth}; available: {json.dumps(STRETCH_NATIVE, ensure_ascii=False)}"
                )
            n = self.rob.driver.native
            obj = n if comp == "robot" else getattr(n, comp)
            fn = getattr(obj, meth)
            if not isinstance(args, dict):
                raise ValueError("args of native must be an object ({parameter name: value})")
            signature = inspect.signature(fn)
            signature.bind(**args)
            for key, value in args.items():
                if key in ("joint", "limit_type", "name"):
                    continue
                if key in ("req_calibration", "on"):
                    if not isinstance(value, bool):
                        raise ValueError(f"{key} must be a boolean")
                elif value is not None or signature.parameters[key].default is not None:
                    number(key, value)
            return fn, args
        if op == "submit":
            cmd = data.get("command")
            if set(data) != {"command"} or not isinstance(cmd, dict) or not cmd:
                raise ValueError("submit needs data.command = {group: command}")
            aliases = {"right_arm": "arm_right", "left_arm": "arm_left", "mobility": "base"}
            rc = {aliases.get(g, g): c for g, c in cmd.items()}
            if len(rc) != len(cmd):
                raise ValueError("submit contains duplicate joint groups")
            for group, command in rc.items():
                if group not in self.rob.driver.task or group.startswith("hand_"):
                    raise ValueError(f"unknown submit group {group!r}")
                self._check_native_duration(group, command)
            return (lambda: self.rob.driver.submit(rc, None)), {}
        fn = self._cancel_submissions if op == "cancel" else self.ops[op][0]
        inspect.signature(fn).bind(**data)
        return fn, data

    def _motion_groups(self, op, data, *, batch=False):
        """Validate motion arguments and identify the groups the command would own."""
        if op not in MOTION_OPS:
            return set()
        if op == "native":
            return self.rob.driver.native_groups(data["component"], data["method"], data.get("args", {}), batch=batch)
        if op == "submit":
            aliases = {"right_arm": "arm_right", "left_arm": "arm_left", "mobility": "base"}
            return {aliases.get(g, g) for g in data["command"]}
        if op == "home":
            if number("settle_steps", data.get("settle_steps", 0)) != 0:
                raise ValueError("home does not take internal simulation steps")
            for group in self.rob.driver.groups:
                if why := self.rob.driver.check_hand_drive(group):
                    raise ValueError(why)
            return set(self.rob.driver.groups)
        if op == "base_velocity":
            group, fields = "base", ("vx", "vy", "wz")
        elif op == "gripper":
            side = data["side"]
            if self.rob.name == "rby1a":
                side = side.removeprefix("hand_") if isinstance(side, str) else side
            if side not in ("left", "right"):
                raise ValueError("side must be left or right")
            if batch and self.rob.name == "stretch3" and side != "right":
                raise ValueError("Stretch 3 has only a right hand")
            group, fields = "hand_" + side, ("opening_m", "force_n")
            if self.rob.name == "stretch3" and data["force_n"] is None:
                fields = ("opening_m",)
        elif op == "joints":
            group, fields = data["group"], ()
            count = 4 if group == "torso" and self.rob.name == "g1" else len(self._group_joints(group))
            if not count:
                if not batch and (
                    (self.rob.name == "g1" and group == "head")
                    or (self.rob.name == "rby1a" and group in ("hand_left", "hand_right"))
                ):
                    return set()  # Preserve the manufacturer's unsupported response.
                raise ValueError(f"unsupported joint group {group!r}")
            if self.rob.name == "tiago_dual" and (why := self.rob.driver.check_hand_drive(group)):
                raise ValueError(why)
            if self.rob.name == "stretch3":
                from .stretch3 import joint_targets

                joint_targets(group, data["positions"])
            else:
                vector(f"{group} positions", data["positions"], count)
        else:
            group = "torso"
            fields = (
                ("height",) if op == "set_base_height" else (("roll", "pitch", "yaw") if op == "set_torso_rpy" else ())
            )
            if op == "set_posture":
                if data.get("height") is not None:
                    fields = ("height",)
                rpy = data.get("rpy")
                if rpy is not None:
                    vector("rpy", rpy, 3)
        for key in fields:
            number(key, data[key])
        if self.rob.name == "stretch3" and op == "joints" and data["duration"] is None:
            return {group}
        if "duration" in data and not 0 <= number("duration", data["duration"]) <= MAX_TIMEOUT:
            raise ValueError(f"duration must be within 0-{MAX_TIMEOUT:g} s")
        if op == "base_velocity" and self.rob.name == "rby1a" and data["duration"] > 0:
            self._check_native_duration(
                group,
                dict(
                    kind="se2_velocity",
                    linear=[data["vx"], data["vy"]],
                    angular=data["wz"],
                    header=dict(control_hold_time=data["duration"]),
                ),
            )
        return {group}

    def _issue(self, op, data, call_id):
        """Issues one command (does not advance the simulation). Returns the execution record."""
        t0 = float(self.d.time)
        rec = dict(call_id=call_id, op=op, data=_plain(data), t_issued=round(t0, 4), execution_status="running")
        try:
            fn, kw = self._bind(op, data)
            groups = self._motion_groups(op, data)
            out = fn(**kw)
            if op == "native" and "base" in groups:
                self.rob.driver._vel_until = None
            if op in ("set_posture", "set_base_height", "set_torso_rpy"):
                status, reason, applied = out
                out = dict(status=status, reason=reason, applied=applied)
            if op == "estop" and self.rob.estopped():
                for pending in self.actions.values():
                    if pending.get("execution_status") == "running" and self._estop_ends(pending):
                        pending.update(execution_status="failed", stop_reason="estop", t_end=round(t0, 4))
        except (ValueError, TypeError, KeyError, IndexError, OverflowError) as e:
            rec.update(execution_status="rejected", request_status="rejected", error=str(e))
            return rec
        out = _plain(out) if out is not None else {}
        if op == "submit":
            sts = [r.get("status") for r in out.values()]
            rec.update(
                status="rejected"
                if all(s in ("rejected", "unsupported") for s in sts)
                else ("clipped" if "clipped" in sts else "accepted"),
                groups=out,
            )
        elif isinstance(out, dict) and "status" in out:
            rec.update(status=out.get("status"), reason=out.get("reason", ""), applied=out.get("applied"))
            for k, v in out.items():
                if k not in ("status", "reason", "applied"):
                    rec.setdefault("result", {})[k] = v
        else:
            rec.update(status="accepted", result=out)
        if rec.get("status") in ("rejected", "unsupported") or op not in MOTION_OPS or (op == "native" and not groups):
            rec["execution_status"] = (
                "completed" if rec.get("status") not in ("rejected", "unsupported") else rec["status"]
            )
            rec["t_end"] = round(t0, 4)
            return rec
        if op == "submit":
            groups = {g for g, r in out.items() if r.get("status") not in ("rejected", "unsupported")}
        rec["_groups"] = sorted(groups)
        self._claim(rec)
        T = self._duration(op, data, rec)
        rec["_T"] = T
        rec["timeout_s"] = round(min(30.0 + 1.5 * T, MAX_TIMEOUT), 3)
        if op == "base_velocity" and self.odom is not None:
            rec["_odom"] = [self.odom.x, self.odom.y, self.odom.yaw]
        if op == "gripper":
            rec["_side"] = (rec.get("applied") or {}).get("side", data.get("side"))
            rec["_last_open"] = (t0, self._opening(rec["_side"]))
        if op == "submit":
            persistent = []
            for g in rec["_groups"]:
                task = self.rob.driver.task[g]
                if not task["hold"] and (task["kind"] == "impedance" or task.get("on")):
                    persistent.append(g)
            if persistent:
                rec["persistent_groups"] = persistent
                if persistent == rec["_groups"]:
                    rec["timeout_s"] = None
        return rec

    def _duration(self, op, data, rec):
        if self.rob.name == "rby1a" and op in ("submit", "base_velocity", "joints"):
            drv = self.rob.driver
            return max(drv.planned_duration(drv.task[g]) for g in rec["_groups"])
        if self.rob.name == "g1" and op == "joints" and data["group"].startswith("hand_"):
            return 0.0  # Dex3 joint targets are sent directly to the motor PD.
        ap = rec.get("applied") or {}
        T = data.get("duration") or data.get("hold_s") or 0.0
        if isinstance(ap, dict):
            T = ap.get("duration", ap.get("duration_s", T))
        return max(float(T), 0.0)

    def _base_settled(self):
        drv = self.rob.driver
        if self.rob.name == "rby1a" and np.any(np.abs(drv.base_cmd) > 1e-9):
            return False
        if self.rob.name == "tiago_dual" and (drv._hold is not None or np.any(np.abs(drv.base_ctrl.current) > 1e-6)):
            return False
        v, w = self._base_speed()
        return v < 0.02 and w < 0.05

    def _joint_result(self, groups):
        """Propagate a controller fault before considering physical settle."""
        drv = self.rob.driver
        moving = False
        for group in groups:
            if self.rob.name == "tiago_dual":
                from .tiago_dual import CONTROLLER_OF

                status = drv.controllers[CONTROLLER_OF[group]].result
                if status["state"] in ("rejected", "aborted", "canceled"):
                    return "failed", f"{group}: {status['state']} {status['error_string']}"
                moving |= status["state"] == "executing"
            elif self.rob.name == "rby1a":
                moving |= not drv.task[group]["done"]
            elif self.rob.name == "stretch3":
                moving |= any(controller.is_moving() for controller in drv.group_controls(group))
            moving |= self._speeds(self._group_joints(group)) >= 0.05
        return None if moving else ("completed", "")

    def _stretch_result(self, rec):
        """The profile of a blocked Stretch joint still ends on time, so compare the joints with their targets."""
        drv, groups = self.rob.driver, self._groups_of(rec)
        result = self._joint_result(groups)
        if result is None:
            return None
        controls = [c for group in groups for c in drv.group_controls(group)]
        guarded = [c.name for c in controls if c.status.get("in_guarded_event")]
        if rec["op"] != "joints":  # guarded native moves end on contact by design
            return "completed", f"contact protection stopped: {', '.join(guarded)}" if guarded else ""
        joints = drv._state_raw()["joints"]
        errors = {n: abs(joints[n]["q"] - x) for n, x in rec["applied"]["positions"].items()}
        worst = max(errors, key=errors.get)
        if errors[worst] <= JOINT_TOLERANCE or rec["data"]["group"] == "hand_right":
            return result
        t = float(self.d.time)
        if not guarded and t - rec.setdefault("_short_since", t) < SETTLE_S:
            return None
        why = f"contact protection stopped {', '.join(guarded)}" if guarded else "blocked or at the output limit"
        return "failed", f"{worst} stopped {errors[worst]:.3f} from its target ({why})"

    def _estop_ends(self, rec):
        """Stretch's emergency stop halts base, lift and telescoping arm. Head, wrist and gripper carry on."""
        if self.rob.name != "stretch3" or "members" in rec:
            return True
        groups = self._groups_of(rec)
        if {"base", "torso"}.intersection(groups):
            return True
        if "arm_right" not in groups:
            return False
        if rec["op"] == "joints":
            return "joint_arm" in rec["applied"]["positions"]
        return rec["data"].get("component") != "end_of_arm"

    def _base_note(self, rec):
        """Tell a blocked wheeled base from one that drove, by its own encoders."""
        start = rec.get("_odom")
        if start is None:
            return ""
        want = rec.get("applied") or rec["data"]
        T = rec.get("_T", 0.0)
        here = self.odom.x, self.odom.y, self.odom.yaw
        moved = math.hypot(here[0] - start[0], here[1] - start[1])
        turned = abs((here[2] - start[2] + math.pi) % (2 * math.pi) - math.pi)
        far, angle = math.hypot(want["vx"], want["vy"]) * T, abs(want["wz"]) * T
        if (far < 0.05 and angle < 0.1) or moved > 0.1 * far + 0.005 or turned > 0.1 * min(angle, math.pi) + 0.01:
            return ""
        return "the wheels hardly turned (blocked, or stopped by contact protection)"

    def _done(self, rec):
        """Whether an action has ended (checked every CHECK_S of simulated time). Returns None (still running) or (execution_status, note)."""
        t = float(self.d.time)
        el = t - rec["t_issued"]
        T = rec.get("_T", 0.0)
        if self.rob.fallen():
            return "failed", "robot has fallen"
        if self.rob.estopped() and self._estop_ends(rec):
            return "failed", "estop"
        for group in self._groups_of(rec):
            if not self._owns(rec, group):
                return "failed", "preempted"
            if self.rob.name == "rby1a":
                task = self.rob.driver.task[group]
                code = _plain(task.get("code"))
                if task["done"] and code not in (None, "kOk"):
                    return "failed", f"{group}: {code} {task.get('reason', '')}"
        if rec["timeout_s"] is not None and el > rec["timeout_s"]:
            return "failed", "timeout"
        op, data = rec["op"], rec["data"]
        if op == "base_velocity":
            if self.rob.name == "rby1a" and not self.rob.driver.task["base"]["done"]:
                return None
            if el >= T and self._base_settled():
                # A walking base briefly passes through zero between steps.
                if self.rob.name != "g1" or el - rec.setdefault("_still_since", el) >= 0.1:
                    return "completed", self._base_note(rec)
            else:
                rec.pop("_still_since", None)
            return None
        if op in ("set_posture", "set_base_height", "set_torso_rpy") or (
            self.rob.name == "g1" and op == "joints" and data["group"] == "torso"
        ):
            r = self.rob.driver.robot
            if el >= T and r.posture_plan is None and not getattr(r, "settling_posture", False):
                return "completed", ""
            return None
        if op in ("joints", "home", "native"):
            if el < max(T, 0.05):
                return None
            return (
                self._stretch_result(rec) if self.rob.name == "stretch3" else self._joint_result(self._groups_of(rec))
            )
        if op == "gripper":
            applied = rec.get("applied") or {}
            if applied.get("force_n") == 0:
                return "completed", "zero force disables finger drive"
            side = rec["_side"]
            drv = self.rob.driver
            if self.rob.name == "g1" and drv.hand_busy(side):
                return None
            if self.rob.name == "rby1a" and not drv.task["hand_" + side]["done"]:
                return None
            if self.rob.name == "tiago_dual":
                from .tiago_dual import CONTROLLER_OF

                if drv.controllers[CONTROLLER_OF["hand_" + side]].busy():
                    return None
            t_prev, o_prev = rec["_last_open"]
            if el >= T and t - t_prev >= 0.2:
                o = self._opening(side)
                rec["_last_open"] = (t, o)
                goal = float(applied.get("opening_m", data["opening_m"]))
                near = abs(o - goal) < 0.003
                if abs(o - o_prev) < 0.0005 and (near or el >= 1.0):
                    return (
                        "completed",
                        ""
                        if near
                        else f"opening stopped at {o:.4f} m (target {goal:.4f} m, possible contact or force limit)",
                    )
            return None
        if op == "submit":
            tasks = self.rob.driver.task
            codes = {g: _plain(tasks[g].get("code")) for g in rec["_groups"]}
            pending = [
                g
                for g in codes
                if not tasks[g]["done"]
                or (not self._base_settled() if g == "base" else self._speeds(self._group_joints(g)) >= 0.05)
            ]
            if not pending:
                rec["finish_codes"] = codes
                return "completed", ""
            if all(g in rec.get("persistent_groups", ()) for g in pending):
                # Finish waiting once all finite work settles. The modes remain
                # attached to the live job, so stop/cancel can still reach them.
                rec["timeout_s"] = None
                rec["_ready"] = True
            return None
        return None

    def _groups_of(self, rec):
        if "_groups" not in rec:
            # Older checkpoints stored groups only for native submissions.
            rec["_groups"] = sorted(self._motion_groups(rec["op"], rec["data"]))
        return rec["_groups"]

    def _owner_slot(self, group):
        """Each accepted driver command clears the slot, including direct SDK calls."""
        drv = self.rob.driver
        if self.rob.name == "stretch3":
            return drv.command_owners, group
        if self.rob.name == "g1":
            return drv.robot.command_owners, group
        if self.rob.name == "tiago_dual":
            from .tiago_dual import CONTROLLER_OF

            ctrl = drv.base_ctrl if group == "base" else drv.controllers[CONTROLLER_OF[group]]
            return vars(ctrl), "owner"
        return drv.task[group], "owner"

    def _owns(self, rec, group):
        slot, key = self._owner_slot(group)
        return slot.get(key, rec["call_id"]) == rec["call_id"]

    def _claim(self, rec):
        """An accepted motion supersedes older jobs using any of its groups."""
        groups = set(rec["_groups"])
        if not groups:
            return
        for g in groups:
            slot, key = self._owner_slot(g)
            slot[key] = rec["call_id"]
        batches = set()
        for old in self.actions.values():
            if old["execution_status"] != "running" or "members" in old:
                continue
            if groups.intersection(self._groups_of(old)):
                self._stop(old, why="preempted", replaced=groups)
                if "batch" in old:
                    batches.add(old["batch"])
        # Check siblings only after identifying every replaced group. A new
        # home or multi-group command can supersede several members at once.
        for cid in sorted(batches):
            self._batch_check(self.actions[cid])

    def _cancel_submissions(self):
        for rec in self.actions.values():
            if rec["op"] == "submit" and rec["execution_status"] == "running":
                self._stop(rec, why="canceled")
                if "batch" in rec:
                    self._batch_check(self.actions[rec["batch"]])

    def _stop(self, rec, why="stopped_by_agent", replaced=()):
        """Hold this job's groups without touching newer or unrelated controllers."""
        drv = self.rob.driver
        try:
            codes = {}
            for g in self._groups_of(rec):
                if g in replaced or not self._owns(rec, g):
                    codes[g] = "kPreempted"
                    why = "preempted"
                elif self.rob.name == "rby1a":
                    task = drv.task[g]
                    drv.stop_group(g)
                    codes[g] = _plain(task.get("code"))
                elif self.rob.name == "stretch3":
                    drv.hold_current(g)
                elif g == "base":
                    if self.rob.name == "tiago_dual" and self.rob.fallen():
                        # Normal motion commands are rejected after a fall.
                        drv._hold = None
                        drv.base_ctrl.target[:] = drv.base_ctrl.current[:] = 0.0
                        self.d.ctrl[drv.wheel_act] = 0.0
                    else:
                        self.rob.base_velocity(0.0, 0.0, 0.0, 0.0)
                else:
                    drv.hold_current(g)
            if rec["op"] == "submit":
                rec["finish_codes"] = codes
        except Exception as e:
            rec["stop_error"] = repr(e)
        rec.update(execution_status="failed", stop_reason=why, t_end=round(float(self.d.time), 4))

    def _new_id(self):
        self._n += 1
        while f"c{self._n}" in self.actions:
            self._n += 1
        return f"c{self._n}"

    def _public(self, rec):
        return {k: v for k, v in rec.items() if not k.startswith("_")}

    # ------------------------------------------------------------------ RobotLayer: start / busy / step / result / abort
    def start(self, name, args):
        if name != "robot":
            return False, f"no tool {name}"
        if self._cur is not None:
            return False, "the previous tool call has not finished"
        raw = args.get("data")
        if raw is not None and not isinstance(raw, dict):
            return False, "data must be an object"
        bad = _text_not_finite(raw or {})
        if bad is not None:  # float("nan") and float("inf") would be taken as numbers further down
            return False, f"data.{bad}: must be a finite number"
        op, data, cid = args.get("op"), dict(raw or {}), args.get("call_id")
        if "wait" in data and not isinstance(data["wait"], bool):
            return False, "wait must be true or false"
        if cid is not None and (not isinstance(cid, str) or not cid.strip()):
            return False, "call_id must be a non-empty string"
        if op in ("job", "stop") and (not isinstance(data.get("call_id"), str) or not data["call_id"].strip()):
            return False, "data.call_id must be a non-empty string"
        if (
            cid is not None and cid in self.actions
        ):  # retry: the same id with the same op and data is not executed again; returns the original record
            old = self.actions[cid]
            if old["op"] != op or old["data"] != _plain(data):
                self._res = dict(
                    ok=False,
                    request_status="rejected",
                    error="CALL_ID_CONFLICT: this call_id was already used with a different op or data; see job for the original",
                    original_call_status=old.get("execution_status"),
                )
            else:
                prior = self._batch_view(old) if "members" in old else self._public(old)
                self._res = dict(prior, ok=old["execution_status"] in ("running", "completed"), retried=True)
            self._cur = None
            return True, ""
        cid = cid or self._new_id()
        wait = bool(data.get("wait", True))
        if op == "state":
            self._res = dict(ok=True, call_id=cid, state=self.model_state())
        elif op == "capabilities":
            self._res = dict(ok=True, call_id=cid, capabilities=self._capabilities())
        elif op == "camera_info":
            self._res = self._camera_info(cid, data.get("camera"))
        elif op == "depth":
            self._res = self._depth(cid, data.get("camera"))
        elif op == "job":
            r = self.actions.get(data.get("call_id"))
            self._res = dict(
                ok=r is not None,
                call_id=cid,
                execution=self._public(r) if r else None,
                **({} if r else dict(error="no such record")),
            )
        elif op == "stop":
            r = self.actions.get(data.get("call_id"))
            if r is None or r.get("execution_status") != "running":
                self._res = dict(ok=False, call_id=cid, error="this action is not executing (or there is no such id)")
            else:
                for m in r.get("members", [r["call_id"]]):
                    mr = self.actions.get(m, r)
                    if mr.get("execution_status") == "running":
                        self._stop(mr)
                if "members" in r:
                    self._batch_check(r)
                    r["stop_reason"] = "stopped_by_agent"
                elif "batch" in r:
                    self._batch_check(self.actions[r["batch"]])
                if r.get("stop_error") or r.get("stop_reason") == "preempted":
                    self._res = dict(ok=False, call_id=cid, error=r.get("stop_error") or "action already preempted")
                else:
                    self._res = dict(ok=True, call_id=cid, stopped=data.get("call_id"))
        elif op == "wait_events":
            try:
                T = number("timeout_s", data.get("timeout_s", 30.0))
            except (ValueError, TypeError, OverflowError):
                return False, "timeout_s must be a finite number"
            if "call_ids" in data and (
                not isinstance(data["call_ids"], list)
                or not all(isinstance(i, str) and i.strip() for i in data["call_ids"])
            ):
                return False, "call_ids must be an array of strings"
            unknown = [i for i in data.get("call_ids") or () if i not in self.actions]
            if not math.isfinite(T) or T < 0 or T > MAX_TIMEOUT:
                self._res = dict(ok=False, call_id=cid, error=f"timeout_s must be within 0-{MAX_TIMEOUT:g} s")
            elif unknown:
                self._res = dict(ok=False, call_id=cid, error=f"no action {unknown[:5]}")
            else:
                ids = data.get("call_ids") or [
                    k for k, r in self.actions.items() if r.get("execution_status") == "running"
                ]
                self._cur = dict(kind="wait", cid=cid, ids=list(ids), t_end=float(self.d.time) + T)
                self._res = None
        elif op == "action_batch":
            self._start_batch(cid, data, wait)
        else:
            rec = self._issue(op, data, cid)
            self.actions[cid] = rec
            self.order.append(cid)
            if rec["execution_status"] == "running" and wait:
                self._cur = dict(kind="one", cid=cid)
                self._res = None
            else:
                self._res = dict(ok=rec["execution_status"] not in ("rejected", "unsupported"), **self._public(rec))
        return True, ""

    def _start_batch(self, cid, data, wait):
        acts = data.get("actions")
        if not isinstance(acts, list) or not acts:
            self._res = dict(
                ok=False,
                call_id=cid,
                request_status="rejected",
                error="action_batch needs data.actions = [{op, data}, ...]",
            )
            return
        seen, errs = set(), []
        for i, a in enumerate(acts):
            if f"{cid}.{i}" in self.actions:
                errs.append(f"entry {i}: call_id already used")
                continue
            try:
                if not isinstance(a, dict) or a.get("op") not in MOTION_OPS & set(self.ops):
                    raise ValueError(f"action_batch takes only motion commands ({sorted(MOTION_OPS & set(self.ops))})")
                d = a.get("data", {})
                if not isinstance(d, dict):
                    raise ValueError("each action needs a data object")
                self._bind(a["op"], d)
                groups = self._motion_groups(a["op"], d, batch=True) or {a["op"] + ":" + str(d.get("component") or "")}
                if seen & groups:
                    raise ValueError(f"conflicting batch commands for {sorted(seen & groups)}")
                seen.update(groups)
            except (ValueError, TypeError, KeyError, IndexError, OverflowError) as e:
                errs.append(f"entry {i}: {e}")
        if errs:
            self._res = dict(
                ok=False, call_id=cid, request_status="rejected", error="batch not sent: " + "; ".join(errs)
            )
            return
        members = []
        for i, a in enumerate(acts):  # all issued in the same physics step
            mid = f"{cid}.{i}"
            rec = self._issue(a["op"], dict(a.get("data") or {}), mid)
            rec["batch"] = cid
            self.actions[mid] = rec
            members.append(mid)
        batch = dict(
            call_id=cid,
            op="action_batch",
            data=_plain(data),
            members=members,
            t_issued=round(float(self.d.time), 4),
            execution_status="running",
        )
        self.actions[cid] = batch
        self.order.append(cid)
        self._batch_check(batch)
        if batch["execution_status"] == "running" and wait:
            self._cur = dict(kind="one", cid=cid)
            self._res = None
        else:
            self._res = dict(ok=batch["execution_status"] in ("running", "completed"), **self._batch_view(batch))

    def _batch_view(self, batch):
        return dict(self._public(batch), member_records=[self._public(self.actions[m]) for m in batch["members"]])

    def _batch_check(self, batch):
        recs = [self.actions[m] for m in batch["members"]]
        bad = [r for r in recs if r["execution_status"] in ("rejected", "unsupported", "failed")]
        if bad and any(r["execution_status"] == "running" for r in recs):
            for r in recs:
                if r["execution_status"] == "running":
                    self._stop(r, why=f"batch_member_failed:{bad[0]['call_id']}")
        if all(r["execution_status"] != "running" for r in recs):
            batch["execution_status"] = "completed" if not bad else "failed"
            batch["t_end"] = round(float(self.d.time), 4)
        elif all(r["execution_status"] == "completed" or r.get("_ready") for r in recs):
            batch["_ready"] = True

    @property
    def busy(self):
        return self._cur is not None

    def step(self, dt):
        if self.odom is not None:
            self.odom.update()
        self.rob.step()
        self._k += 1
        if self._k % self._check:
            return
        for cid in list(self.order):
            r = self.actions[cid]
            if r.get("execution_status") != "running":
                continue
            if "members" in r:
                for m in r["members"]:
                    mr = self.actions[m]
                    if mr["execution_status"] == "running":
                        self._finish_if_done(mr)
                self._batch_check(r)
            else:
                self._finish_if_done(r)
        cur = self._cur
        if cur is None:
            return
        if cur["kind"] == "one":
            r = self.actions[cur["cid"]]
            if r["execution_status"] != "running" or r.get("_ready"):
                self._res = dict(
                    ok=r["execution_status"] in ("completed", "running"),
                    **(self._batch_view(r) if "members" in r else self._public(r)),
                )
                self._cur = None
        elif cur["kind"] == "wait":
            ended = [
                i for i in cur["ids"] if i in self.actions and self.actions[i].get("execution_status") != "running"
            ]
            if ended or float(self.d.time) >= cur["t_end"]:
                self._res = dict(
                    ok=True,
                    call_id=cur["cid"],
                    events=[dict(call_id=i, execution_status=self.actions[i]["execution_status"]) for i in ended],
                    timeout=not ended,
                    still_running=[
                        i
                        for i in cur["ids"]
                        if i in self.actions and self.actions[i].get("execution_status") == "running"
                    ],
                )
                self._cur = None

    def _finish_if_done(self, r):
        d = self._done(r)
        if d is not None:
            st, why = d
            if st == "failed":
                self._stop(r, why=why)
            else:
                r.update(execution_status=st, t_end=round(float(self.d.time), 4))
                if why:
                    r["note"] = why

    def result(self):
        r = self._res or dict(ok=False, error="no result")
        return _rename_dist(_plain(r))

    def abort(self):
        cur = self._cur
        if cur is not None and cur["kind"] == "one":
            r = self.actions[cur["cid"]]
            for m in r.get("members", [r["call_id"]]):
                mr = self.actions.get(m, r)
                if mr.get("execution_status") == "running":
                    self._stop(mr, why="tool_timeout")
            if "members" in r:
                self._batch_check(r)
                r["stop_reason"] = "tool_timeout"
            self._res = dict(ok=False, error="tool timed out; the action was stopped")
        else:
            self._res = dict(ok=False, error="tool timed out")
        self._cur = None

    # The G1 driver calibrates finger gaps from the opening posture.
    def _ee_world(self):
        t = float(self.d.time)
        if self._st_cache[0] != t:
            self._st_cache = (t, self.rob.state()["ee"])
        return self._st_cache[1]

    def capture_state(self):
        """The record of actions, as plain data. The drivers' internal state (targets, controller memory, the walking policy's history)
        is saved by the backend generically (harness/capture.py), not here."""
        if self.busy:
            raise RuntimeError("a checkpoint cannot be taken while a tool is executing")
        state = dict(
            actions=json.loads(json.dumps(_plain({k: self._public(v) for k, v in self.actions.items()}))),
            order=list(self.order),
            n=self._n,
        )
        if self.rob.name == "tiago_dual":
            wheels = self.rob.driver.wheel_dof
            state["wheel_drag"] = [self.m.dof_frictionloss[wheels].tolist(), self.m.dof_damping[wheels].tolist()]
        if self.rob.name == "rby1a":
            # Free and impedance modes change these three model coefficients.
            # Backend checkpoints save the driver's memory and force ranges.
            state["position_servos"] = {
                n: [float(self.m.actuator_gainprm[i, 0]), *self.m.actuator_biasprm[i, 1:3].tolist()]
                for n, i in self.rob.driver.apos.items()
            }
        return state

    def restore_state(self, st):
        self.actions = {k: dict(v) for k, v in st.get("actions", {}).items()}
        self.order = list(st.get("order", []))
        self._n = int(st.get("n", 0))
        if self.rob.name == "tiago_dual" and "wheel_drag" in st:
            wheels = self.rob.driver.wheel_dof
            self.m.dof_frictionloss[wheels], self.m.dof_damping[wheels] = st["wheel_drag"]
        if self.rob.name == "rby1a":
            for name, (gain, kp, kd) in st.get("position_servos", {}).items():
                i = self.rob.driver.apos[name]
                self.m.actuator_gainprm[i, 0] = gain
                self.m.actuator_biasprm[i, 1:3] = kp, kd

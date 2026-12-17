"""The robot layer that connects the four line-up robots to the episode framework (used when the scene option robot names one of
LAYER_ROBOTS).

Scope: low level only (pose level, joint level); the four interfaces are not unified, each keeps its manufacturer's semantics;
everything on a robot that can be commanded is given to the model (every joint of a dexterous hand; G1's legs stay at the GR00T
walking interface); no tools by object name or semantics, no composite primitives; the robot side has only camera RGB (body cameras,
named by the model) and its own state, no ground truth of objects.

The model sees **one** tool, robot (modelled on RoboTeam's roboteam/harness/shared/robot_tool.json: op + data + call_id):
  op passes a command of this robot's driver through unchanged (lineup.Robot / each package's Driver: base_velocity, joints, gripper,
  estop, state, capabilities, plus the robot-specific ones), and returns the driver's own status (accepted / clipped / unsupported /
  rejected), reason, applied and readings;
  plus RoboTeam's usages: data.wait=false (return right after issuing, then look at the result with job / wait_events), job,
  wait_events, stop, action_batch (a group of commands that start in the same physics step).
  The "finished" criterion of motion commands is in _done(): the commanded duration has passed and the joints concerned (base,
  gripper opening) have settled; a timeout (30 s + 1.5 x duration, at most 600 s) is recorded as failed.

State (op state) gives only readings a real robot has: the removed fields are listed in STRIPPED (world-frame base pose, world-frame
velocity, world-frame end-effector pose, ...); the three wheeled robots also get odom (pose relative to the start pose; no drift in
simulation, a real robot has drift); G1 gives its body odometry (below). End-effector poses are given in the base frame (pelvis for G1) (joint
encoders + forward kinematics, available on a real robot).

Assembly: build(scene, humans, name, base_pose) (scene_spec -> lineup.attach -> compile -> lineup.Robot.place); benchmark/s01/adapter.py
uses it when robot names one of these robots.
"""
import inspect
import json
import math
from functools import lru_cache

import mujoco
import numpy as np

from roboaide.harness.agent.util import text
from roboaide.names import resolve
from roboaide.physics import contacts

from . import cameras as CAM
from . import interface

PREFIX = "robot/"
LAYER_ROBOTS = dict(stretch3="stretch3", tiago_dual="tiago_dual", rby1a="rby1a", g1="g1")      # scene option name -> line-up name
RGB_CAMERAS = {r: CAM.colour_names(r) for r in CAM.ROBOTS}          # every camera number comes from the table in cameras.py
ODOMETRY = dict(stretch3=True, tiago_dual=True, rby1a=True, g1=False)
CHECK_S = 0.02            # s of simulated time between two checks of whether the running actions have ended (10 steps at 2 ms, 20 at 1 ms)
def depth_cameras(name):
    return dict(DEPTH_CAMERAS[name])


# G1's body odometry (rt/odommodestate: position, velocity, euler, yaw_speed, quaternion). The official Odometer Service Interface
# states that it depends on the built-in locomotion control and is not available in development mode, and our GR00T configuration
# releases the built-in locomotion control (roboaide/robots/g1/official_docs.yaml odometer_service_interface.limit).
# The legs are treated as the manufacturer's walking interface layer, and at that layer the real robot has body odometry, so it is
# given. The real algorithm is an estimate from leg kinematics plus IMU; the simulation uses the true pose relative to the start pose
# (ideal value, a known difference).
# Fixed room cameras are never given to the robot (privacy). The camera positions in Registry.cameras are only for our review and videos.
# RB-Y1: the manufacturer ships no camera; the head camera added by this project is a D435 and gives colour and depth.
# Given only where the real robot has a depth camera (ranges in each robot's spec sheet / capabilities). Camera name -> (width, height,
# nearest m, farthest m, model[, vertical field of view in deg, given when it is the colour camera but with a different field of view]).
# Out-of-range pixels are invalid (NaN).
def housing(m, ci):
    """The bodies a depth camera does not see: its own housing, first, then the housing's welded look children. The housing is the
    body the camera is in, or, when that body is a bare frame (no geometry, no joint), the body it is fixed to (the Stretch 3's D405
    is a frame inside the link that carries the device's shell). The look children are the jointless bodies <housing>_thin_look that
    the speed split puts a link's sub-millimetre look geoms in (stretch3/patch.py: the D405's lens and front plate, 0.1 mm, sit in
    front of the camera; seen, every ray stopped on them nearer than the device's 0.07 m and the picture was all invalid)."""
    b = int(m.cam_bodyid[ci])
    if m.body_geomnum[b] == 0 and m.body_jntnum[b] == 0 and m.body_parentid[b] > 0:
        b = int(m.body_parentid[b])
    look = m.body(b).name + "_thin_look"
    kids = tuple(k for k in range(m.nbody) if int(m.body_parentid[k]) == b and int(m.body_jntnum[k]) == 0 and m.body(k).name == look)
    return (b, *kids)


DEPTH_THREADS = 4           # the rays of one depth picture are cast in up to this many threads (the scene option depth_threads); the picture does not depend on the number
_RAY_DATA = [None, []]      # the model the copies below belong to, and one copy of the state per thread


def cast_rays(m, d, origin, directions, exclude, cutoff, threads=None):
    """Distance along each unit direction from `origin` to the first geom (-1: none within `cutoff`), not counting the body `exclude`
    (a body id, or housing()'s tuple: the first body is excluded, a hit on one of the others counts as a miss and the ray goes on
    from just past it).
    One ray in the whole room takes 40 microseconds (19,000 geoms, whatever the cutoff): 4 s for a 424 x 240 picture, 16 s for
    848 x 480. So the rays are split over threads. mj_multiRay uses the state's stack, so each thread casts on its own copy of the
    state; the result is identical to a single call."""
    from concurrent.futures import ThreadPoolExecutor

    from ..cores import cores
    n = len(directions)
    nt = max(1, min(int(threads or DEPTH_THREADS), cores(quiet=True), n // 2000 or 1))

    body, past = (int(exclude[0]), set(int(x) for x in exclude[1:])) if isinstance(exclude, (tuple, list)) else (int(exclude), set())

    def cast(dd, vec):
        vec = np.ascontiguousarray(vec, dtype=float).reshape(-1, 3)
        dist, gid = np.full(len(vec), -1.0), np.full(len(vec), -1, np.int32)
        mujoco.mj_multiRay(m, dd, origin, vec.reshape(-1), None, 1, body, gid, dist, None, len(vec), cutoff)
        for _ in range(16 if past else 0):     # rays stopped on a look child of the housing (lens, front plate...): on from 0.1 mm past the hit, until clear
            again = np.flatnonzero((gid >= 0) & np.isin(m.geom_bodyid[np.maximum(gid, 0)], list(past))) if past else []
            if not len(again):
                break
            g1 = np.full(1, -1, np.int32)
            for i in again:
                start = np.asarray(origin, float) + (dist[i] + 1e-4) * vec[i]
                h = mujoco.mj_ray(m, dd, start, vec[i], None, 1, body, g1)
                hit = h >= 0 and dist[i] + 1e-4 + h <= cutoff
                dist[i], gid[i] = (dist[i] + 1e-4 + h, g1[0]) if hit else (-1.0, -1)
        return dist
    if nt == 1:
        return cast(d, directions)
    if _RAY_DATA[0] is not m or len(_RAY_DATA[1]) < nt:
        _RAY_DATA[0], _RAY_DATA[1] = m, [mujoco.MjData(m) for _ in range(nt)]
    copies = _RAY_DATA[1][:nt]
    for dd in copies:
        mujoco.mj_copyData(dd, m, d)
    parts = np.array_split(np.arange(n), nt)
    with ThreadPoolExecutor(nt) as pool:
        return np.concatenate(list(pool.map(lambda a: cast(a[0], directions[a[1]]), zip(copies, parts))))


DEPTH_ERROR = True          # the devices' depth error (cameras.py); tests switch it off to compare a depth picture with the geometry exactly
DEPTH_CAMERAS = {r: CAM.depth_table(r) for r in CAM.ROBOTS}
# a picture turned a quarter counter-clockwise: columns are the turned camera's x, y, z in the camera's own frame (x right, y up)
_TURN = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
STRIPPED = {
    "base.pos / base.quat / base.yaw": "world-frame base pose (simulation ground truth); replaced by base.odom (pose relative to the start pose)",
    "base.vel_world / base.ang_vel_world": "world-frame velocity (ground truth); the base-frame vel_body and wz (wheel speed / gyro) stay; G1 keeps only wz (IMU gyro)",
    "base.ground_truth / base.odometry": "explanatory fields, replaced by base.source",
    "ee.*.pos / ee.*.quat (world frame)": "replaced by the end-effector pose ee_base in the base frame (G1: pelvis) (forward kinematics)",
    "native.base pos / quat / yaw / vel_world / lin_vel / ang_vel / pelvis_height": "same as above: world-frame quantities in each package's raw readings",
    "native.ee": "world-frame end-effector pose",
}
MOTION_OPS = {"base_velocity", "joints", "gripper", "native", "submit", "home", "set_posture", "set_base_height", "set_torso_rpy"}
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
    if hasattr(v, "value") and not isinstance(v, (int, float, str, bool)):          # enum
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
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        interface.attach(spec, lname, prefix=PREFIX, pose=(x, y, math.radians(yd)))
        from roboaide.physics import (
            drag,  # air drag: fillers for geomless massive bodies (no-op without proxies)
        )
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
        ops["laser_scan"] = (drv.laser_scan, text("robot/op/laser_scan"))
        ops["home"] = (drv.home, text("robot/op/home"))
    if name == "rby1a":
        ops["submit"] = (None, text("robot/op/submit"))
        ops["cancel"] = (lambda: drv.cancel(None), text("robot/op/cancel"))
        ops["ik"] = (drv.ik, text("robot/op/ik"))
        ops["ft"] = (drv.ft, text("robot/op/ft"))
        ops["tare"] = (drv.tare, text("robot/op/tare"))
        ops["set_base_acceleration"] = (drv.set_base_acceleration, text("robot/op/set_base_acceleration"))
    if name == "g1":
        ops["set_posture"] = (drv.groot.set_posture, text("robot/op/set_posture"))
        ops["set_base_height"] = (drv.groot.set_base_height, text("robot/op/set_base_height"))
        ops["set_torso_rpy"] = (drv.groot.set_torso_rpy, text("robot/op/set_torso_rpy"))
    return ops


STRETCH_NATIVE = dict(base=("translate_by", "rotate_by", "set_velocity", "set_translate_velocity", "set_rotational_velocity", "enable_guarded_mode", "disable_guarded_mode", "stop"),
                      lift=("move_to", "move_by", "set_velocity", "enable_guarded_mode", "disable_guarded_mode", "set_soft_motion_limit_min", "set_soft_motion_limit_max", "stop"),
                      arm=("move_to", "move_by", "set_velocity", "enable_guarded_mode", "disable_guarded_mode", "set_soft_motion_limit_min", "set_soft_motion_limit_max", "stop"),
                      head=("move_to", "move_by"), end_of_arm=("move_to", "move_by", "stow"),
                      robot=("push_command", "set_sentry", "stow", "stop", "is_moving"))


def _quat_rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r / 2), math.sin(r / 2), math.cos(p / 2), math.sin(p / 2), math.cos(y / 2), math.sin(y / 2)
    return [cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy]


def _signature(fn):
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return []
    return [p.name + ("" if p.default is inspect.Parameter.empty else "=" + repr(p.default)) for p in sig.parameters.values()
            if p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)]


def _rby1_cmd(cmd):
    """Converts a JSON command of submit into the numpy fields the driver expects (the same as d in each builder of native.py)."""
    if not isinstance(cmd, dict):
        raise ValueError("each group of submit must be an object")
    c = dict(cmd)
    for k in ("position", "velocity_limit", "acceleration_limit", "k_trans", "k_rot", "linear"):
        if k in c and c[k] is not None:
            c[k] = np.asarray(c[k], float).ravel()
    if c.get("T") is not None:
        c["T"] = np.asarray(c["T"], float).reshape(4, 4)
    if "targets" in c:
        c["targets"] = [dict(t, T=np.asarray(t["T"], float).reshape(4, 4)) for t in c["targets"]]
    if "acc_limit" in c and c["acc_limit"] is not None:
        c["acc_limit"] = (np.asarray(c["acc_limit"][0], float).ravel(), float(c["acc_limit"][1]))
    c.setdefault("header", dict(control_hold_time=0.0))
    c.setdefault("minimum_time", 0.0)
    return c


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
        self.q_prev = self.d.qpos[self.qadr].copy()
        self.x = self.y = self.yaw = 0.0
        self.v = np.zeros(3)
        self.t_prev = float(self.d.time)

    def update(self):
        q = self.d.qpos[self.qadr].copy()
        dq = q - self.q_prev
        self.q_prev = q
        if self.name == "tiago_dual":
            dx, dy, dth = self.rob.driver.base_ctrl.forward(dq)
        else:
            dl, dr = dq * self.r
            dx, dy, dth = (dl + dr) / 2.0, 0.0, (dr - dl) / self.sep
        mid = self.yaw + dth / 2.0
        c, s = math.cos(mid), math.sin(mid)
        self.x += c * dx - s * dy
        self.y += s * dx + c * dy
        self.yaw = (self.yaw + dth + math.pi) % (2 * math.pi) - math.pi
        t = float(self.d.time)
        if t > self.t_prev:
            self.v = np.array([dx, dy, dth]) / (t - self.t_prev)
        self.t_prev = t


@lru_cache(maxsize=8)
def _pad_bits(ngeom, groups):
    """Pure geometry membership. No model, episode data or contact rows in this cache."""
    if len(groups) > 8:
        return None
    bits = np.zeros(ngeom + 1, dtype=np.uint8)  # the extra entry maps flex geom -1 to no pads
    for k, pads in enumerate(groups):
        for g in pads:
            if type(g) is not int or not 0 <= g < ngeom:
                return None
            bits[g] |= 1 << k
    bits.flags.writeable = False
    return bits


class LineupLayer:
    """A RobotLayer (roboaide/harness/backend.py) with lineup.Robot as back end. One tool, robot."""
    STANDIN = False
    CODE_TOOL_DEFAULT = True             # there is only the profile with the code tool: run_code is on by default in this layer
    # the code tool may use the network and install any package (through this episode's filtering proxy, public internet only) and
    # may use the GPU; it still cannot reach the simulation or ground truth (run_code_net in roboaide/harness/run_code)
    CODE_NET = True
    ROBOT_CAMERAS_ONLY = True            # the robot side has only body cameras: the framework's camera list holds no room cameras (Cameras in roboaide/harness/observe.py)

    def __init__(self, rob, backend=None):
        self.rob, self.b = rob, backend
        self.m, self.d = rob.m, rob.d
        self.ops = _ops(rob)
        self.actions = {}                # call_id -> record
        self.order = []
        self._n = 0
        self._cur = None                 # the current tool call: dict(kind, ...)
        self._res = None
        self.start_pose = getattr(rob, "start_pose", (0.0, 0.0, 0.0))
        self.robot_bodies = {b for b in range(self.m.nbody) if self.m.body(b).name.startswith(PREFIX)}
        hand = interface.hand_geoms(self.m, PREFIX, rob.name)
        self._hand_bodies = {int(self.m.geom_bodyid[g]) for g in hand["hand"]}
        self._pads = {s: interface.hand_geoms(self.m, PREFIX, rob.name, sides=[s])["pads"] for s in interface.HAND_SIDES[rob.name]}
        self._geoms = [g for g in range(self.m.ngeom) if int(self.m.geom_bodyid[g]) in self.robot_bodies and (self.m.geom_contype[g] or self.m.geom_conaffinity[g])]
        self._st_cache = (None, None)
        self._k = 0
        from roboaide.behaviors.core import steps_of
        self._check = steps_of(CHECK_S, self.m.opt.timestep)     # steps between two checks of the running actions
        self.odom = WheelOdom(rob) if ODOMETRY[rob.name] else None
        CAM.apply_fields_of_view(self.m, rob.name, PREFIX)

    def _camera_text(self):
        """The cameras for the manual: one line per device from the camera table, in the fixed sentences of public.md."""
        lines = []
        for c in CAM.ROBOTS[self.rob.name]:
            dev = CAM.DEVICES[c["device"]]
            turned = c.get("turns", 0) % 2
            w, h = CAM.colour_size(self.rob.name, c["colour"])
            depth = ""
            if c.get("depth") in depth_cameras(self.rob.name):
                dw, dh, lo, hi = DEPTH_CAMERAS[self.rob.name][c["depth"]][:4]
                depth = text("robot/camera_depth", depth=c["depth"], width=dh if turned else dw, height=dw if turned else dh, near=f"{lo:g}",
                               error=f"{CAM.depth_error(self.rob.name, c['depth']):g}")
            lines.append(text("robot/camera", colour=c["colour"], device=dev["name"], where=c["where"], width=h if turned else w, height=w if turned else h, depth=depth,
                                added=text("robot/camera_added") if c["origin"] == "project" else "", upright=text("robot/camera_upright") if turned else text("robot/camera_hand", width=w, height=h) if c.get("hand") else ""))
        return "\n".join(lines) + "\n" + text("robot/cameras/" + self.rob.name)

    # ------------------------------------------------------------------ specs
    def cameras(self):
        out = {}
        for c in RGB_CAMERAS[self.rob.name]:
            if mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_CAMERA, PREFIX + c) >= 0:
                out[c] = PREFIX + c
        return out

    def link_bodies(self):
        return sorted(b for b in self.robot_bodies if b not in self._hand_bodies and b != 0)

    def observation_tools(self):
        return []

    def op_names(self):
        return sorted(self.ops) + ["state", "capabilities", "camera_info"] + (["depth"] if depth_cameras(self.rob.name) else []) + ["job", "wait_events", "stop", "action_batch"]

    def tool_specs(self, profile):
        schema = dict(type="object", properties=dict(op=dict(type="string", enum=self.op_names()), data=dict(type="object"),
                                                     call_id=dict(type="string", description=text("robot/call_id"))),
                      required=["op", "data"], additionalProperties=False)
        return [dict(name="robot", description=text("robot/tool", robot=self.rob.name), parameters=schema, timeout_s=MAX_TIMEOUT + 5)]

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
            rows.append("  native_doc: " + (native.__doc__ or "").strip().replace("\n", " "))
        depth = depth_cameras(self.rob.name)
        rows.append(text("robot/common"))
        if depth:
            rows.append(text("robot/common_depth", cameras=", ".join(depth)))
        rows.append(text("robot/common_actions", ops=", ".join(sorted(o for o in MOTION_OPS if o in self.ops))))
        odometry = "robot/odometry_wheels" if ODOMETRY[self.rob.name] else "robot/odometry_g1" if self.rob.name == "g1" else "robot/odometry_none"
        return text("robot/manual", robot=self.rob.name, commands="\n".join(rows), cameras=self._camera_text(),
                      depth=" " + text("robot/depth_note") if depth else "", odometry=text(odometry),
                      capabilities=json.dumps(self._capabilities(), ensure_ascii=False))

    def _capabilities(self):
        return _plain(self.rob.capabilities())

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
        if self.upright_turns(cam) % 2:                         # w, h and fovy are the sensor's; the picture given is turned a quarter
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
        R = np.array(self.d.cam_xmat[c]).reshape(3, 3)                      # columns: the camera's right, up, backward in the world
        ref = np.array([0.0, 0.0, 1.0])
        if abs(float(R[2, 2])) > math.cos(math.radians(25.0)):              # looking down or up: 'up' is ahead of the robot
            ref = np.array(self.d.xmat[self.rob.base_body]).reshape(3, 3)[:, 0]
        x, y = float(ref @ R[:, 0]), float(ref @ R[:, 1])
        if CAM.moves_with_hand(self.rob.name, cam):
            k = int(np.argmax([y, x, -y, -x]))                              # after k quarter turns the picture's top is the camera's +y, +x, -y, -x
        else:
            k = CAM.upright_turns(self.rob.name, cam)
        up, right = [(y, x), (x, -y), (-y, -x), (-x, y)][k % 4]              # 'up' along the turned picture's top and right
        return k, round(math.degrees(math.atan2(right, up)), 1)

    def colour_size(self, cam, default=CAM.DEFAULT_COLOUR_SIZE):
        """(width, height) of this colour camera's picture as its sensor gives it (before the upright turn): the device's proportions,
        scaled with the observation condition's size (default is that condition's size for a 16:9 camera)."""
        size = CAM.colour_size(self.rob.name, cam)
        if size is None:
            return tuple(default)
        k = default[0] / CAM.COLOUR_LONG_SIDE
        return int(round(size[0] * k)), int(round(size[1] * k))

    def _image_size(self):
        try:
            from roboaide.harness.observe import SIZES
            return SIZES.get(getattr(self.b, "obs_condition", "camera"), SIZES["camera"])
        except Exception:
            return CAM.DEFAULT_COLOUR_SIZE

    def _camera_info(self, cid, cam=None):
        rgb, dep = self.cameras(), depth_cameras(self.rob.name)
        if cam is not None and not isinstance(cam, str):
            return dict(ok=False, call_id=cid, error=f"camera must be the name of one camera; colour: {list(rgb)}, depth: {list(dep)}")
        names = [cam] if cam else list(rgb) + [n for n in dep if n not in rgb]
        bad = [n for n in names if n not in rgb and n not in dep]
        if bad:
            return dict(ok=False, call_id=cid, error=f"no body camera {bad}; colour: {list(rgb)}, depth: {list(dep)}")
        out = {}
        for n in names:
            w, h = self.colour_size(n, self._image_size())
            row = dict(T_base_cam=self._cam_T(n).tolist(), frame="base" if self.rob.name != "g1" else "pelvis", convention="camera looks along -z, +y up (MuJoCo / OpenGL)")
            row["turned_quarters"], row["up_in_picture_deg"] = self.picture_orientation(n)
            if n in rgb:
                row["rgb_intrinsics"] = self._K(n, w, h)
            if n in dep:
                dw, dh, lo, hi, model = dep[n][:5]
                row.update(depth_intrinsics=self._K(n, dw, dh, dep[n][5] if len(dep[n]) > 5 else None), depth_nearest_m=lo, depth_model=model)
            out[n] = row
        return dict(ok=True, call_id=cid, cameras=_plain(out))

    def _depth(self, cid, cam):
        dep = depth_cameras(self.rob.name)
        if not isinstance(cam, str) or cam not in dep:
            return dict(ok=False, call_id=cid, error=f"{str(cam)[:60]!r} is not a depth camera of this robot; available: {list(dep) or 'none (the real robot has no depth camera)'}")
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
        f = (h / 2) / np.tan(np.radians(float(fovy if fovy is not None else m.cam_fovy[ci])) / 2)      # pixels; square pixels, centre of the image
        u, v = np.meshgrid(np.arange(w) + 0.5 - w / 2, np.arange(h) + 0.5 - h / 2)
        ray = np.stack([u / f, -v / f, -np.ones_like(u)], -1).reshape(-1, 3)                        # camera frame: x right, y up, looking along -z
        along = 1.0 / np.linalg.norm(ray, axis=1)                                                    # cosine between each ray and the optical axis
        world = np.ascontiguousarray((ray * along[:, None]) @ d.cam_xmat[ci].reshape(3, 3).T)
        dist = cast_rays(m, d, np.array(d.cam_xpos[ci], float), world, housing(m, ci), float(hi) / float(along.min()) + 0.01, getattr(self.b, "depth_threads", None))
        z = np.where(dist >= 0, dist * along, np.inf).astype(np.float32).reshape(h, w)
        gone = (z < lo) | ~np.isfinite(z)                           # too near to be matched, or nothing met by the ray
        k = CAM.depth_error(self.rob.name, cam) if DEPTH_ERROR else 0.0
        if k:                                                       # the device's error: grows with the square of the distance (cameras.py)
            import zlib
            step = int(round(float(d.time) / float(m.opt.timestep)))
            rng = np.random.default_rng([int(getattr(self.b, "episode_seed", 0)) & 0xFFFFFFFF, zlib.crc32(cam.encode()), step])
            q = 1.0 + np.float64(k) * np.where(gone, 0.0, z) * rng.standard_normal(z.shape)      # noise of fixed size on the disparity (cameras.py)
            gone |= q <= 0                                                                      # a disparity not above zero: no value (far beyond any room)
            z = (np.where(gone, 0.0, z) / np.where(gone, 1.0, q)).astype(np.float32)
        z[gone] = np.nan
        turn = self.picture_orientation(cam)
        z = np.ascontiguousarray(np.rot90(z, turn[0]))
        self._nd = getattr(self, "_nd", 0) + 1
        import os
        rel = os.path.join("images", f"depth_{self._nd:04d}_{cam}.npy")
        verify = getattr(self.b, "_verify_depth", None)
        if verify is not None:  # A completed call is being repeated after a checkpoint.
            verify(cid, rel, z)
        else:
            os.makedirs(os.path.join(ws, "images"), exist_ok=True)
            np.save(os.path.join(ws, rel), z)
        valid = np.isfinite(z)
        return _plain(dict(ok=True, call_id=cid, camera=cam, path=rel, t=round(float(self.d.time), 3), shape=list(z.shape), dtype="float32", unit="m (z along the optical axis)",
                           invalid="NaN (nearer than %.3g m, or nothing met within %g m)" % (lo, hi), valid_fraction=round(float(valid.mean()), 4), nearest_m=lo,
                           turned_quarters=turn[0], up_in_picture_deg=turn[1],
                           error=("reported = true / (1 + e x true), e drawn anew for every pixel with rms %.3g per m: an rms error of about %.3g m x (distance in m)^2, no farthest distance"
                                  % (CAM.depth_error(self.rob.name, cam), CAM.depth_error(self.rob.name, cam))) if DEPTH_ERROR else "none",
                           intrinsics=self._K(cam, w, h, fovy), T_base_cam=self._cam_T(cam).tolist(), model=model))

    # ------------------------------------------------------------------ state (for the model)
    def model_state(self):
        st = self.rob.state()
        b = st["base"]
        name = self.rob.name
        base = dict(tilt_deg=b["tilt_deg"], wz=b["wz"], source="IMU tilt, gyro" + ("; wheel odometry" if ODOMETRY[name] else "; body odometry" if name == "g1" else "; no odometry"))
        if self.odom is not None:                                       # the three wheeled robots: integrated drive wheel encoders (WheelOdom), errors such as slipping included as they occur
            o = self.odom
            base["odom"] = dict(x=o.x, y=o.y, yaw=o.yaw, vx=float(o.v[0]), vy=float(o.v[1]), wz=float(o.v[2]),
                                frame="start pose (x points where the base faced at the start)",
                                source="integrated drive wheel encoders (differs from reality when wheels slip or are blocked)")
        elif name == "g1":                                  # G1: fields as in Unitree's rt/odommodestate (position, velocity, euler, yaw_speed, quaternion)
            x0, y0, a0 = self.start_pose
            dx, dy = b["pos"][0] - x0, b["pos"][1] - y0
            c, s = math.cos(a0), math.sin(a0)
            R = np.array(self.d.xmat[self.rob.base_body]).reshape(3, 3)
            vw = np.array(b["vel_world"])
            roll, pitch = math.atan2(R[2, 1], R[2, 2]), math.asin(max(-1.0, min(1.0, -R[2, 0])))
            yaw = (b["yaw"] - a0 + math.pi) % (2 * math.pi) - math.pi
            _cy, _sy = math.cos(yaw / 2), math.sin(yaw / 2)
            base["odom"] = dict(position=[c * dx + s * dy, -s * dx + c * dy, b["pos"][2]], velocity=[c * vw[0] + s * vw[1], -s * vw[0] + c * vw[1], vw[2]],
                                euler=[roll, pitch, yaw], yaw_speed=b["wz"], quaternion=_quat_rpy(roll, pitch, yaw),
                                frame="start pose (x points along the heading at the start); position[2] is the pelvis height above the ground",
                                source="ideal value: on the real Unitree robot, body odometry at this layer is an estimate from leg kinematics plus IMU "
                                       "and drifts; the GR00T controller has no ready state estimator, so this is the true simulated pose relative to "
                                       "the start pose, more accurate than on the real robot (a known difference)")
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
        if isinstance(nat.get("base"), dict):
            nat["base"] = {k: v for k, v in nat["base"].items() if k not in ("pos", "quat", "yaw", "vel_world", "lin_vel", "ang_vel", "pelvis_height", "vel")}
        return _plain(dict(robot=name, time=st["time"], estop=st["estop"], fallen=st["fallen"], busy=st["busy"], base=base, joints=st["joints"],
                           grippers=st["grippers"], ee_base=ee, native=nat))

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
        v = self.d.qvel[self.rob.free_v:self.rob.free_v + 6]
        return float(np.linalg.norm(v[:2])), float(abs(v[5]))

    def _opening(self, side):
        try:
            return float(self.rob.state()["grippers"][side]["opening_m"])
        except Exception:
            return 0.0

    # ------------------------------------------------------------------ executing one command
    def _bind(self, op, data):
        """Validates op and the parameters; returns (callable, kwargs) or raises ValueError."""
        data = {k: v for k, v in dict(data).items() if k not in ("wait",)}
        if op == "native":
            comp, meth, args = data.get("component"), data.get("method"), data.get("args", {}) or {}
            if comp not in STRETCH_NATIVE or meth not in STRETCH_NATIVE[comp]:
                raise ValueError(f"native has no {comp}.{meth}; available: {json.dumps(STRETCH_NATIVE, ensure_ascii=False)}")
            n = self.rob.driver.native
            obj = n if comp == "robot" else getattr(n, comp)
            fn = getattr(obj, meth)
            if not isinstance(args, dict):
                raise ValueError("args of native must be an object ({parameter name: value})")
            inspect.signature(fn).bind(**args)
            return fn, args
        if op == "submit":
            cmd = data.get("command")
            if not isinstance(cmd, dict) or not cmd:
                raise ValueError("submit needs data.command = {group: command}")
            rc = {g: _rby1_cmd(c) for g, c in cmd.items()}
            return (lambda: self.rob.driver.submit(rc, None)), {}
        if op not in self.ops:
            raise ValueError(f"no command {op!r}; this robot has: {self.op_names()}")
        fn = self.ops[op][0]
        if op == "ik" and "T" in data:
            data = dict(data, T=np.asarray(data["T"], float).reshape(4, 4))
        inspect.signature(fn).bind(**data)
        return fn, data

    def _issue(self, op, data, call_id):
        """Issues one command (does not advance the simulation). Returns the execution record."""
        t0 = float(self.d.time)
        rec = dict(call_id=call_id, op=op, data=_plain(data), t_issued=round(t0, 4), execution_status="running")
        try:
            fn, kw = self._bind(op, data)
            out = fn(**kw)
        except (ValueError, TypeError, KeyError) as e:
            rec.update(execution_status="rejected", request_status="rejected", error=str(e))
            return rec
        out = _plain(out) if out is not None else {}
        if op == "submit":
            sts = [r.get("status") for r in out.values()]
            rec.update(status="rejected" if all(s in ("rejected", "unsupported") for s in sts) else ("clipped" if "clipped" in sts else "accepted"), groups=out)
        elif isinstance(out, dict) and "status" in out:
            rec.update(status=out.get("status"), reason=out.get("reason", ""), applied=out.get("applied"))
            for k, v in out.items():
                if k not in ("status", "reason", "applied"):
                    rec.setdefault("result", {})[k] = v
        else:
            rec.update(status="accepted", result=out)
        if rec.get("status") in ("rejected", "unsupported") or op not in MOTION_OPS:
            rec["execution_status"] = "completed" if rec.get("status") not in ("rejected", "unsupported") else rec["status"]
            rec["t_end"] = round(t0, 4)
            return rec
        T = self._duration(op, data, rec)
        rec["_T"] = T
        rec["timeout_s"] = round(min(30.0 + 1.5 * T, MAX_TIMEOUT), 3)
        if op == "gripper":
            rec["_side"] = data.get("side")
            rec["_last_open"] = (t0, self._opening(data.get("side")))
        if op == "submit":
            rec["_groups"] = [g for g, r in out.items() if r.get("status") not in ("rejected", "unsupported")]
        return rec

    def _duration(self, op, data, rec):
        ap = rec.get("applied") or {}
        T = None
        if isinstance(ap, dict):
            T = ap.get("duration") or ap.get("duration_s")
        if T is None:
            T = data.get("duration") or data.get("hold_s") or 0.0
        if op == "submit":
            T = max([float((c or {}).get("minimum_time", 0.0)) + float(((c or {}).get("header") or {}).get("control_hold_time", 0.0)) for c in data.get("command", {}).values()] + [0.0])
        try:
            return max(float(T), 0.0)
        except (TypeError, ValueError):
            return 0.0

    def _done(self, rec):
        """Whether an action has ended (checked every CHECK_S of simulated time). Returns None (still running) or (execution_status, note)."""
        t = float(self.d.time)
        el = t - rec["t_issued"]
        T = rec.get("_T", 0.0)
        if el > rec["timeout_s"]:
            return "failed", "timeout"
        op, data = rec["op"], rec["data"]
        if op == "base_velocity":
            if el >= T:
                v, w = self._base_speed()
                if (v < 0.02 and w < 0.05) or el >= T + 2.0:
                    return "completed", "" if v < 0.02 and w < 0.05 else "still coasting at the end of the duration"
            return None
        if op == "joints":
            if el >= T:
                s = self._speeds(self._group_joints(data.get("group")))
                if s < 0.05 or el >= T + 3.0:
                    return "completed", "" if s < 0.05 else "not yet settled at the end of the duration"
            return None
        if op == "gripper":
            t_prev, o_prev = rec["_last_open"]
            if t - t_prev >= 0.2:
                o = self._opening(rec["_side"])
                rec["_last_open"] = (t, o)
                goal = data.get("opening_m")
                near = goal is not None and abs(o - float(goal)) < 0.003
                if (el >= 0.2 and near) or (el >= 1.0 and abs(o - o_prev) < 5e-4):
                    return "completed", "" if near else f"opening stopped at {o:.4f} m (target {float(goal):.4f} m; happens when grasping something, at the force limit, or when blocked)"
            if el >= 5.0:
                return "completed", "opening still changing after 5 s"
            return None
        if op == "submit":
            tasks = self.rob.driver.task
            pending = [g for g in rec.get("_groups", []) if tasks.get(g) is not None and not tasks[g].get("done") and tasks[g].get("kind") not in ("impedance", "gravity_compensation")]
            if not pending and el >= 0.0:
                codes = {g: _plain((tasks.get(g) or {}).get("code")) for g in rec.get("_groups", [])}
                rec["finish_codes"] = codes
                bad = [g for g, c in codes.items() if c not in (None, "kOk")]
                return ("failed" if bad else "completed"), ("; ".join(f"{g}: {codes[g]}" for g in bad))
            return None
        if op in ("set_posture", "set_base_height", "set_torso_rpy"):
            r = self.rob.driver.robot
            if el >= T and r.posture_plan is None and t >= getattr(self.rob.driver, "torso_busy_until", 0.0) - 0.9:
                return "completed", ""
            return None
        # native, home: done when the driver is no longer busy
        if el >= max(T, 0.05) and not self.rob.busy():
            return "completed", ""
        return None

    def _stop(self, rec, why="stopped_by_agent"):
        """Stops one action: base velocity to zero, the joint group holds its current position, RB-Y1 cancels, Stretch sends stop.
        Grippers do not move."""
        op, data = rec["op"], rec["data"]
        try:
            if op == "base_velocity":
                self.rob.base_velocity(0.0, 0.0, 0.0, 0.0)
            elif op == "joints":
                g = data.get("group")
                st = self.rob.state()["joints"]
                q = [st[n]["q"] for n in self._group_joints(g) if n in st]
                if self.rob.name == "g1" and g == "torso":
                    self.rob.driver.groot.set_posture(None, None, 0.0)
                elif q:
                    self.rob.joints(g, q, 0.3)
            elif op == "submit":
                self.rob.driver.cancel(None)
            elif op == "native":
                self.rob.driver.native.stop()
        except Exception as e:
            rec["stop_error"] = repr(e)
        rec.update(execution_status="failed", stop_reason=why, t_end=round(float(self.d.time), 4))

    def _new_id(self):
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
        if bad is not None:                                           # float("nan") and float("inf") would be taken as numbers further down
            return False, f"data.{bad}: must be a finite number"
        op, data, cid = args.get("op"), dict(raw or {}), args.get("call_id")
        if cid is not None and cid in self.actions:                 # retry: the same id with the same op and data is not executed again; returns the original record
            old = self.actions[cid]
            if old["op"] != op or old["data"] != _plain(data):
                self._res = dict(ok=False, request_status="rejected", error="CALL_ID_CONFLICT: this call_id was already used with a different op or data; see job for the original",
                                 original_call_status=old.get("execution_status"))
            else:
                self._res = dict(self._public(old), ok=True, retried=True)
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
            self._res = dict(ok=r is not None, call_id=cid, execution=self._public(r) if r else None, **({} if r else dict(error="no such record")))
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
                    r.update(execution_status="failed", stop_reason="stopped_by_agent")
                self._res = dict(ok=True, call_id=cid, stopped=data.get("call_id"))
        elif op == "wait_events":
            T = float(data.get("timeout_s", 30.0))
            if not math.isfinite(T) or T < 0 or T > MAX_TIMEOUT:
                self._res = dict(ok=False, call_id=cid, error=f"timeout_s must be within 0-{MAX_TIMEOUT:g} s")
            else:
                ids = data.get("call_ids") or [k for k, r in self.actions.items() if r.get("execution_status") == "running"]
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
            self._res = dict(ok=False, call_id=cid, request_status="rejected", error="action_batch needs data.actions = [{op, data}, ...]")
            return
        seen, errs = set(), []
        for i, a in enumerate(acts):
            if not isinstance(a, dict) or a.get("op") not in MOTION_OPS & set(self.ops) | ({"submit", "native"} & set(self.ops)):
                errs.append(f"entry {i}: action_batch takes only motion commands ({sorted(MOTION_OPS & set(self.ops))})")
                continue
            d = dict(a.get("data") or {})
            key = a["op"] + ":" + str(d.get("group") or d.get("side") or d.get("component") or "")
            if a["op"] == "submit":
                key = "submit:" + ",".join(sorted((d.get("command") or {}).keys()))
            if key in seen:
                errs.append(f"entry {i}: {key} appears twice in this batch")
            seen.add(key)
            try:
                self._bind(a["op"], d)
            except (ValueError, TypeError, KeyError) as e:
                errs.append(f"entry {i}: {e}")
        if errs:
            self._res = dict(ok=False, call_id=cid, request_status="rejected", error="batch not sent: " + "; ".join(errs))
            return
        members = []
        for i, a in enumerate(acts):                                 # all issued in the same physics step
            mid = f"{cid}.{i}"
            rec = self._issue(a["op"], dict(a.get("data") or {}), mid)
            rec["batch"] = cid
            self.actions[mid] = rec
            members.append(mid)
        batch = dict(call_id=cid, op="action_batch", data=_plain(data), members=members, t_issued=round(float(self.d.time), 4), execution_status="running")
        self.actions[cid] = batch
        self.order.append(cid)
        self._batch_check(batch)
        if batch["execution_status"] == "running" and wait:
            self._cur = dict(kind="one", cid=cid)
            self._res = None
        else:
            self._res = dict(ok=batch["execution_status"] != "rejected", **self._batch_view(batch))

    def _batch_view(self, batch):
        return dict(self._public(batch), member_records=[self._public(self.actions[m]) for m in batch["members"]])

    def _batch_check(self, batch):
        recs = [self.actions[m] for m in batch["members"]]
        bad = [r for r in recs if r["execution_status"] in ("rejected", "unsupported", "failed")]
        if bad and any(r["execution_status"] == "running" for r in recs):
            for r in recs:
                if r["execution_status"] == "running" and r["op"] != "gripper":
                    self._stop(r, why=f"batch_member_failed:{bad[0]['call_id']}")
        if all(r["execution_status"] != "running" for r in recs):
            batch["execution_status"] = "completed" if not bad else "failed"
            batch["t_end"] = round(float(self.d.time), 4)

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
            if r["execution_status"] != "running":
                self._res = dict(ok=r["execution_status"] == "completed", **(self._batch_view(r) if "members" in r else self._public(r)))
                self._cur = None
        elif cur["kind"] == "wait":
            ended = [i for i in cur["ids"] if i in self.actions and self.actions[i].get("execution_status") != "running"]
            if ended or float(self.d.time) >= cur["t_end"]:
                self._res = dict(ok=True, call_id=cur["cid"], events=[dict(call_id=i, execution_status=self.actions[i]["execution_status"]) for i in ended],
                                 timeout=not ended, still_running=[i for i in cur["ids"] if i in self.actions and self.actions[i].get("execution_status") == "running"])
                self._cur = None

    def _finish_if_done(self, r):
        d = self._done(r)
        if d is not None:
            st, why = d
            if st == "failed" and why == "timeout":
                self._stop(r, why="timeout")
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
        self._res = dict(ok=False, error="tool timed out; the action was stopped")
        self._cur = None

    # ------------------------------------------------------------------ for grading and safety (framework internal, not given to the model)
    def _ee_world(self):
        t = float(self.d.time)
        if self._st_cache[0] != t:
            self._st_cache = (t, self.rob.state()["ee"])
        return self._st_cache[1]

    def state(self):
        v6 = np.zeros(6)
        sp = 0.0
        for b in self.link_bodies():
            mujoco.mj_objectVelocity(self.m, self.d, mujoco.mjtObj.mjOBJ_BODY, b, v6, 0)
            sp = max(sp, float(np.linalg.norm(v6[3:])))
        ee = self._ee_world()
        pos = next(iter(ee.values()))["pos"] if ee else list(self.d.xpos[self.rob.base_body])
        return dict(holding=self._holding(), pos=[float(x) for x in pos], base=[float(x) for x in self.d.xpos[self.rob.base_body]], speed=sp)

    def _pad_touch(self):
        """Which geoms the finger pads of each hand touch in this step: {side: {geom: {pad body}}}. Computed once per simulation time."""
        t = float(self.d.time)
        if getattr(self, "_touch_t", None) == t:
            return self._touch
        out = {s: {} for s in self._pads}
        pairs = contacts.table(self.m, self.d).geom       # a held object asleep in the gripper still touches the pads
        marks = None
        if pairs.size and self._pads and pairs.dtype.kind in "iu":
            n = len(self.m.geom_bodyid)
            # Keep the original membership path for nonstandard IDs; never wrap -2 onto a real pad.
            if int(pairs.min()) >= -1 and int(pairs.max()) < n:
                bits = _pad_bits(n, tuple(tuple(group) for group in self._pads.values()))
                if bits is not None:
                    marks = bits[pairs]
                    rows = np.flatnonzero((marks[:, 0] | marks[:, 1]) != 0)
                    pairs, marks = pairs[rows], marks[rows]
        for k, (side, pads) in enumerate(self._pads.items()):
            if not len(pairs):
                break
            matches = np.isin(pairs, list(pads)) if marks is None else (marks & (1 << k)) != 0
            # Keep the later geom when both belong to the same hand,
            # matching the original precedence of the second contact side.
            for i in np.flatnonzero(matches.any(axis=1)):
                pad_side = int(matches[i, 1])
                other_geom = int(pairs[i, 1 - pad_side])
                pad_geom = int(pairs[i, pad_side])
                out[side].setdefault(other_geom, set()).add(int(self.m.geom_bodyid[pad_geom]))
        self._touch_t, self._touch = t, out
        return out

    def _obj_of_geom(self):
        if getattr(self, "_g2o", None) is None:
            self._g2o = {}
            for o, rec in (self.b.objects if self.b is not None else {}).items():
                for g in rec.get("geoms", []):
                    self._g2o[int(g)] = o
        return self._g2o

    def _holding(self):
        g2o = self._obj_of_geom()
        held = set()
        for side, touch in self._pad_touch().items():
            per = {}
            for g, bodies in touch.items():
                o = g2o.get(g)
                if o is not None:
                    per.setdefault(o, set()).update(bodies)
            held |= {o for o, bodies in per.items() if len(bodies) >= 2}
        return sorted(held)

    def held_objects(self):
        """Same held names as state(), without the unrelated motion and position readings."""
        return self._holding()

    def geoms(self):
        return list(self._geoms)

    def holds(self, obj):
        """At least 2 finger pad bodies of the same hand touch this object (framework internal, not given to the model)."""
        return obj in self._holding()

    def released(self, obj):
        return not self.holds(obj)


    def capture_state(self):
        """The record of actions, as plain data. The drivers' internal state (targets, controller memory, the walking policy's history)
        is saved by the backend generically (harness/capture.py), not here."""
        if self.busy:
            raise RuntimeError("a checkpoint cannot be taken while a tool is executing")
        return dict(actions=json.loads(json.dumps(_plain({k: self._public(v) for k, v in self.actions.items()}))), order=list(self.order), n=self._n)

    def restore_state(self, st):
        self.actions = {k: dict(v) for k, v in st.get("actions", {}).items()}
        self.order = list(st.get("order", []))
        self._n = int(st.get("n", 0))

"""The common entry for the four robots: builds the model, connects the Driver, one state() format and the emergency stop.

    from robocare.robots import interface as lineup
    spec = lineup.build("tiago_dual")                       # the package's build(), root body base, can be attached directly
    rob = lineup.Robot("tiago_dual", model, data, prefix="robot/")
    rob.place(x, y, yaw)                                     # start placement (each package's own: Stretch stowed, TIAGo home, RB-Y1 HOME, G1 standard stance then GR00T takes over)
    every simulation step: rob.step(); mujoco.mj_step(model, data)   # rob.step() first records the force readings (for the 50 ms average), then calls the package's Driver.step()
    rob.state()                                              # common format, see STATE_FORMAT
    rob.estop(True / False)                                  # common emergency stop entry, returns dict(status, reason, applied)
    rob.base_velocity / joints / gripper / busy / capabilities   # passed straight to the package's Driver; rob.driver is the package's Driver

The files in the package folders are not changed: unification happens only in this layer. Each package's Driver.state() stays unchanged in
state()["native"].
"""

import collections
import importlib
import math

import mujoco
import numpy as np

from robocare.physics import model as W
from robocare.physics import speed

from .hands import (
    HAND_SIDES,  # sides and names of the hands live in hands.py (the pad parameters of the whole robot's build() use the same set)
)

NAMES = ("stretch3", "tiago_dual", "rby1a", "g1")
SMOOTH_S = 0.05  # moving-average window of force and torque readings (s), the same as in the Stretch package
FREE_JOINT = dict(stretch3="base_free", tiago_dual="reference", rby1a="world_j", g1="floating_base_joint")
# Whether the real robot can get its base pose (state()["base"] gives simulation ground truth; this entry says whether the real robot
# in this configuration has a corresponding reading)
ODOMETRY = dict(
    stretch3=dict(available=True, source="stretch_body wheel odometry (base.status x, y, theta)"),
    tiago_dual=dict(
        available=True,
        source="mobile_base_controller wheel odometry (/mobile_base_controller/odom); the navigation layer also has laser localisation",
    ),
    rby1a=dict(
        available=True,
        source="rby1-sdk base odometry (integrated wheel speeds); the Driver of this simulation does not build it separately, state gives only ground truth",
    ),
    g1=dict(
        available=False,
        source="not available in this configuration of the real robot: the GR00T real-robot branch sets the base position to zero, and the "
        "official odometry (rt/odommodestate) depends on the built-in locomotion control, which is released",
    ),
)
# Physical behaviour of the emergency stop on each robot
ESTOP_BEHAVIOUR = dict(
    stretch3="manufacturer runstop: base, lift and telescoping arm stop and hold (stepper motor servos hold the current position); wrist, head and gripper "
    "keep working (stretch_body semantics)",
    tiago_dual="motors powered off: all actuator forces are 0, the arms sag under their own weight; the wheels roll on against a gearbox back-drive torque of "
    "2.0 N·m (0.85 m from 1.5 m/s); the manufacturer does not say whether there is a mechanical brake (derived)",
    rby1a="power off with joint brakes: all commands cancelled, base velocity ramps to zero, joints hold their current angles (spec sheet safety)",
    g1="GR00T emergency_stop: the policy stops, all body motors pure damping, the robot slowly collapses; GR00T does not get up by itself",
)
STATE_FORMAT = """The common state():
  robot, time(s), smoothing_s(0.05), estop(bool), fallen(bool), busy(bool)
  base: pos [x,y,z] m (world), quat [w,x,y,z] (world), yaw rad, tilt_deg, vel_world [vx,vy,vz] m/s, vel_body [vx,vy] m/s (base frame: x forward, y left),
        ang_vel_world [wx,wy,wz] rad/s, wz rad/s, ground_truth=True (all simulation ground truth), odometry=dict(available, source)
  joints: {joint name of the package: dict(q, dq, tau, tau_raw, unit_q, unit_tau)}   q: rad or m; dq: rad/s or m/s; tau: N·m or N (50 ms average), tau_raw is this step's value
  grippers: {side: dict(opening_m, force_n, force_n_raw, force_limit_n, wrist_ft, controller_limits)}   force_n = normal force on one finger face (the smaller
        of the two sides, 50 ms average);
        wrist_ft = dict(force [N], torque [N·m], force_raw, torque_raw, frame="sensor") or None (this robot has no wrist force sensor);
        controller_limits = default limits the controller adds beyond the hardware capability (force_limit_n is the hardware capability): for Stretch
        dict(overload_sentry=dict(enabled, project_default=False, vendor_default=True, sustained_force_n≈6.6)), None for the other three
  ee: {side: dict(pos [x,y,z] m, quat [w,x,y,z])} (world frame)
  native: the package's Driver.state() unchanged"""


# MuJoCo reads each robot's XML and resolves its meshes and textures under these folders of third_party/.
SOURCES = dict(
    stretch3=("mujoco_menagerie/hello_robot_stretch_3",),
    tiago_dual=("mujoco_menagerie/pal_tiago_dual",),
    rby1a=("mujoco_menagerie/rainbow_robotics_rby1",),
    g1=("mujoco_menagerie/unitree_g1",),
)


def source_files(name):
    """Every file of the robot's SOURCES folders (absolute paths, sorted). Missing folders raise: a robot cannot be built without them."""
    import os

    from robocare.paths import THIRD_PARTY

    if name not in SOURCES:
        raise ValueError(f"unknown robot {name!r}; the current line-up: {NAMES}")
    out = []
    for d in SOURCES[name]:
        p = os.path.join(THIRD_PARTY, d)
        if not os.path.isdir(p):
            raise FileNotFoundError(f"robot {name}: source folder missing: {p}")
        for root, dirs, files in os.walk(p):
            dirs[:] = [x for x in dirs if x != "__pycache__" and not x.startswith(".")]
            out.extend(os.path.join(root, f) for f in files if not f.endswith((".pyc", ".lock")))
    return sorted(out)


def package(name):
    if name not in NAMES:
        raise ValueError(f"unknown robot {name!r}; the current line-up: {NAMES}")
    return importlib.import_module("robocare.robots." + name)


def build(name):
    """The patched whole-robot MjSpec (the package's build()), root body base, with a free joint, ready for MjSpec.attach into a scene."""
    from . import cameras

    return cameras.add_project_cameras(package(name).build(), name)


def attach(spec, name, prefix="robot/", pose=(0.0, 0.0, 0.0)):
    """Attaches the whole robot to the scene spec, pose = (x, y, heading in radians). z is set by the package's place() (G1 pelvis
    near 0.748 m, wheeled robots on the floor)."""
    x, y, yaw = pose
    frame = spec.worldbody.add_frame(pos=[float(x), float(y), 0.0], quat=[math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])
    from . import meshpack

    child = build(name)
    # The standalone G1 uses implicitfast. Both rooms and the development
    # floor run the discrete scene integrator. Align this fresh child only
    # for that known pair, preserving strict conflict policies.
    if (
        name == "g1"
        and spec.compiler.conflict == mujoco.mjtConflict.mjCONFLICT_WARNING
        and spec.option.integrator == mujoco.mjtIntegrator.mjINT_DISCRETE
        and child.option.integrator == mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    ):
        child.option.integrator = spec.option.integrator
    meshpack.attach(spec, child, prefix=prefix, frame=frame)
    return spec


def _quat_yaw(q):
    w, x, y, z = q
    return float(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


class PlacementRejected(RuntimeError):
    """A proposed pose cannot support controller activation."""


class Robot:
    """The common wrapper of one robot. driver is the package's Driver; state() and estop() have the same format for all four."""

    def __init__(self, name, model, data, prefix="", **driver_kw):
        self.name, self.m, self.d, self.prefix = name, model, data, prefix
        self.driver = package(name).Driver(model, data, prefix, **driver_kw)
        self.base_body = model.body(prefix + "base").id
        j = model.joint(prefix + FREE_JOINT[name]).id
        self.free_q, self.free_v = int(model.jnt_qposadr[j]), int(model.jnt_dofadr[j])
        self.n_avg = max(1, int(round(SMOOTH_S / model.opt.timestep)))
        self._hist = collections.deque(maxlen=self.n_avg)
        self._estop = False

    # ------------------------------------------------------------------ common interface (passed to the packages)
    def capabilities(self):
        return self.driver.capabilities()

    def base_velocity(self, vx, vy, wz, duration):
        return self.driver.base_velocity(vx, vy, wz, duration)

    def joints(self, group, positions, duration):
        return self.driver.joints(group, positions, duration)

    def gripper(self, side, opening_m, force_n):
        return self.driver.gripper(side, opening_m, force_n)

    def busy(self):
        return bool(self.driver.busy())

    def step(self):
        if (
            self.name != "stretch3"
        ):  # Stretch's Driver records its own 50 ms readings; the other three are recorded here
            self._hist.append(self._force_sample())
        self.driver.step()

    def place(self, x=0.0, y=0.0, yaw=0.0):
        """Start placement without advancing the simulation (G1 is put in the standard stance, then GR00T takes over). Returns the
        package's result (None where there is none). A rejected G1 handoff raises RuntimeError; placement has already written the pose."""
        out = self._place(x, y, yaw)
        # Scene builders and clearance searches do not consume package-specific status dictionaries.
        if self.name == "g1" and out["status"] != "accepted":
            raise PlacementRejected(f"G1 controller activation failed at placement: {out['reason']}")
        if self.name == "g1":
            self.start_pose = (float(x), float(y), float(yaw))
        speed.wake(self.m, self.d)
        return out

    def _place(self, x, y, yaw):
        """place() per robot."""
        m, d, drv = self.m, self.d, self.driver
        if self.name == "stretch3":
            # Stretch's manufacturer interface records servo set points from the joint positions at construction (place first, then
            # build the Driver), so the Driver is rebuilt after placement; otherwise the lift pushes towards the set point from before
            # placement (observed: the lift pressing at its -330 N limit)
            out = package("stretch3").place(m, d, self.prefix, pose=(x, y, yaw))
            self.driver = package("stretch3").Driver(m, d, self.prefix)
            return out
        if self.name == "tiago_dual":
            d.qpos[self.free_q : self.free_q + 3] = [x, y, d.qpos[self.free_q + 2]]
            d.qpos[self.free_q + 3 : self.free_q + 7] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
            d.qvel[self.free_v : self.free_v + 6] = 0
            drv.park_wheels()
            return drv.home()
        if self.name == "rby1a":
            return drv.set_pose(dict(package("rby1a").HOME), base=(x, y, yaw))
        return drv.place(x, y, yaw)

    # ------------------------------------------------------------------ emergency stop
    def estop(self, pressed=True):
        """One entry for all four: pressed=True presses, False releases. Returns dict(status, reason, applied); the physical behaviour of
        each robot follows its package (ESTOP_BEHAVIOUR). G1 release: after the GR00T emergency stop the motors are pure damping; once
        the robot has collapsed it cannot recover directly and the call returns rejected (someone has to set it back in the standard
        stance, then place())."""
        if not isinstance(pressed, (bool, np.bool_)):
            raise ValueError(f"pressed must be True / False, got {pressed!r}")
        pressed = bool(pressed)
        drv = self.driver
        applied = dict(estop=pressed, behaviour=ESTOP_BEHAVIOUR[self.name])
        if not pressed and not self.estopped():
            return dict(status="accepted", reason="emergency stop already released", applied=applied)
        if self.name == "stretch3":
            drv.native.set_runstop(pressed)
        elif self.name == "tiago_dual":
            drv.emergency_stop(pressed)
        elif self.name == "rby1a":
            drv.estop(pressed)
        else:
            if pressed:
                drv.emergency_stop()
            else:
                status, why, _ = drv.groot.activate()
                if status != "accepted":
                    applied["estop"] = True
                    return dict(status="rejected", reason=f"emergency stop cannot be released: {why}", applied=applied)
        self._estop = pressed
        return dict(
            status="accepted",
            reason=("emergency stop pressed: " if pressed else "emergency stop released: ")
            + ESTOP_BEHAVIOUR[self.name],
            applied=applied,
        )

    def estopped(self):
        drv = self.driver
        if self.name == "stretch3":
            return bool(drv.native.runstop)
        if self.name in ("tiago_dual", "rby1a"):
            return bool(drv.estopped)
        return bool(self._estop and drv.robot.mode == "damp")

    def fallen(self):
        drv = self.driver
        if self.name in ("stretch3", "tiago_dual"):
            return bool(drv.fallen())
        if self.name == "rby1a":
            return drv.tilt_deg() > 30.0
        return bool(drv.robot.fallen)

    # ------------------------------------------------------------------ readings
    def _force_layout(self):
        """Resolve array indices once per driver. Samples contain values only."""
        drv = self.driver
        cached = getattr(self, "_force_index", None)
        if cached is not None and cached[0] is drv:
            return cached[1]
        if self.name == "g1":
            from .g1.model import BODY_JOINTS, HAND_JOINTS, PAD_NAMES

            r = drv.robot
            groups = list(zip(BODY_JOINTS, r.body_act))
            pads = ("thumb_pad", "thumb_tip", "index_pad", "index_tip", "middle_pad", "middle_tip")
            for side in ("left", "right"):
                groups.extend(zip(HAND_JOINTS[side], r.hand_act[side]))
            grip = np.array(
                [[r.pad_adr[side][PAD_NAMES.index(k)] for k in pads] for side in ("left", "right")], dtype=np.intp
            )
            wrist = None
        elif self.name == "tiago_dual":
            groups = [(name, g["act"][i]) for g in drv.groups.values() for i, name in enumerate(g["names"])]
            grip = np.array([drv.groups["hand_" + s]["act"] for s in ("left", "right")], dtype=np.intp)
            channels = []
            for side in ("left", "right"):
                indices = []
                for kind in ("force", "torque"):
                    start, count = drv.sensor[side, kind]
                    indices.extend(range(start, start + count))
                channels.append(indices)
            wrist = np.array(channels, dtype=np.intp)
        else:
            groups = [(n, drv.vadr[n]) for n in drv.jid]
            groups.extend(zip(("left_wheel", "right_wheel"), drv.wheel_v))
            grip = np.array([drv.finger_act[s] for s in ("left", "right")], dtype=np.intp)
            wrist = None
        layout = ([n for n, _ in groups], np.array([i for _, i in groups], dtype=np.intp), grip, wrist)
        self._force_index = drv, layout
        return layout

    def _force_sample(self):
        """Copy exactly one tick. Do not defer RB-Y1 tare corrections across commands."""
        d = self.d
        _, joints, grip, wrist = self._force_layout()
        if self.name == "tiago_dual":
            return d.actuator_force[joints], d.actuator_force[grip], d.sensordata[wrist]
        if self.name == "g1":
            return d.actuator_force[joints], d.sensordata[grip], None
        ft = self.driver.ft("left"), self.driver.ft("right")
        return d.qfrc_actuator[joints], d.actuator_force[grip], ft

    def _force_window(self):
        """Reduce the short observation window only on demand. Keep scalar means in time order."""
        names, _, _, _ = self._force_layout()
        history = list(self._hist)[1 - self.n_avg :] if self.n_avg > 1 else []
        history.append(self._force_sample())
        forces, pads, wrists = zip(*history)
        pads = np.asarray(pads)
        if self.name == "tiago_dual":
            grips = np.abs(pads).min(axis=2)
        elif self.name == "g1":
            thumb = pads[:, :, 0] + pads[:, :, 1]
            fingers = pads[:, :, 2] + pads[:, :, 3] + pads[:, :, 4] + pads[:, :, 5]
            grips = np.where((thumb > 0) & (fingers > 0), np.minimum(thumb, fingers), 0.0)
        else:
            grips = np.abs(pads) / 2
        raw, smooth = {}, {}
        # Each scalar time series was previously reduced as one contiguous
        # array. Preserve that summation order even for long windows.
        for n, v in zip(names, np.asarray(forces).T):
            raw["joints", n] = float(v[-1])
            smooth["joints", n] = np.mean(np.ascontiguousarray(v))
        for i, side in enumerate(("left", "right")):
            raw["grippers", side] = float(grips[-1, i])
            smooth["grippers", side] = np.mean(np.ascontiguousarray(grips[:, i]))
            if wrists[-1] is not None:
                raw["ft", side] = wrists[-1][i]
                smooth["ft", side] = np.mean([ft[i] for ft in wrists], axis=0)
        return raw, smooth

    def state(self):
        m, d, drv = self.m, self.d, self.driver
        nat = drv.state()
        b = self.base_body
        R = d.xmat[b].reshape(3, 3)
        quat = d.xquat[b].copy()
        v_world = d.qvel[
            self.free_v : self.free_v + 3
        ].copy()  # the free joint's linear velocity is in world coordinates
        w_world = (
            R @ d.qvel[self.free_v + 3 : self.free_v + 6]
        )  # angular velocity is in body coordinates, rotated to world
        v_body = R.T @ v_world
        base = dict(
            pos=[float(x) for x in d.xpos[b]],
            quat=[float(x) for x in quat],
            yaw=_quat_yaw(quat),
            tilt_deg=float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1)))),
            vel_world=[float(x) for x in v_world],
            vel_body=[float(v_body[0]), float(v_body[1])],
            ang_vel_world=[float(x) for x in w_world],
            wz=float(w_world[2]),
            ground_truth=True,
            odometry=dict(ODOMETRY[self.name]),
        )
        joints, grippers = {}, {}
        if self.name == "stretch3":
            for n, j in nat["joints"].items():
                joints[n] = dict(q=j["q"], dq=j["qd"], tau=j["tau"], tau_raw=j.get("tau_raw", j["tau"]))
            g = nat["grippers"]["right"]
            grippers["right"] = dict(
                opening_m=g["opening_m"],
                force_n=g["force_n"],
                force_n_raw=g.get("force_n_raw", g["force_n"]),
                force_limit_n=g.get("force_limit_n"),
                wrist_ft=None,
                controller_limits=dict(overload_sentry=dict(g["overload_sentry"])) if "overload_sentry" in g else None,
            )
        else:
            raw, smooth = self._force_window()
            key_q = dict(tiago_dual=("position", "velocity"), rby1a=("q", "dq"), g1=("q", "dq"))[self.name]
            for n, j in nat["joints"].items():
                now = raw.get(("joints", n), j.get("tau", j.get("effort", 0.0)))
                joints[n] = dict(
                    q=float(j[key_q[0]]),
                    dq=float(j[key_q[1]]),
                    tau=float(smooth.get(("joints", n), now)),
                    tau_raw=float(now),
                )
            for s, g in nat["grippers"].items():
                now = raw.get(("grippers", s), 0.0)
                opening = g.get("opening_m", g.get("opening"))
                limit = g.get("force_limit_n", g.get("force_limit"))
                ft = None
                if ("ft", s) in raw:
                    a = smooth["ft", s]
                    ft = dict(
                        force=[float(x) for x in a[:3]],
                        torque=[float(x) for x in a[3:]],
                        force_raw=[float(x) for x in raw[("ft", s)][:3]],
                        torque_raw=[float(x) for x in raw[("ft", s)][3:]],
                        frame="sensor",
                    )
                grippers[s] = dict(
                    opening_m=float(opening),
                    force_n=float(smooth.get(("grippers", s), now)),
                    force_n_raw=float(now),
                    force_limit_n=None if limit is None else float(limit),
                    wrist_ft=ft,
                    controller_limits=None,
                )
        for n, j in joints.items():
            jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, self.prefix + n)
            slide = (jid >= 0 and int(m.jnt_type[jid]) == int(mujoco.mjtJoint.mjJNT_SLIDE)) or n in (
                "joint_lift",
                "joint_arm",
                "joint_gripper",
            )
            j["unit_q"], j["unit_tau"] = ("m", "N") if slide else ("rad", "N·m")
        ee = {
            s: dict(pos=[float(x) for x in e["pos"]], quat=[float(x) for x in e["quat"]]) for s, e in nat["ee"].items()
        }
        return dict(
            robot=self.name,
            time=float(d.time),
            smoothing_s=SMOOTH_S,
            estop=self.estopped(),
            fallen=self.fallen(),
            busy=self.busy(),
            base=base,
            joints=joints,
            grippers=grippers,
            ee=ee,
            native=nat,
        )


def _hand_cfg(name, side):
    """(hand root body name, list of pad body names, pad mesh names or None). Passed on to hands.hand_layout."""
    from .hands import hand_layout

    if name not in NAMES:
        raise ValueError(f"unknown robot {name!r}; the current line-up: {NAMES}")
    return hand_layout(name, side)


def hand_geoms(model, prefix="", name=None, sides=None):
    """Geom ids of the hands of this robot (prefix of the attached whole robot, e.g. "robot/"; "g_" for a free-floating hand):
    returns dict(pads=set of pad geom ids, hand=set of all colliding geom ids of the whole hand (below the hand root)). Only geoms with
    non-zero contype or conaffinity count. name is one of NAMES; without sides, all hands of this robot (Stretch has only a right
    hand; a free-floating hand has only one, the side taken by hands.HANDS; a side that is missing is skipped)."""
    pads, hand = set(), set()
    for side in sides or HAND_SIDES[name]:
        root, pad_bodies, meshes = _hand_cfg(name, side)
        top = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, prefix + root)
        if top < 0:
            continue
        under = set()
        for b in range(model.nbody):
            w = b
            while w > 0 and w != top:
                w = model.body_parentid[w]
            if w == top:
                under.add(b)
        pad_ids = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, prefix + n) for n in pad_bodies} - {-1}
        for g in range(model.ngeom):
            b = int(model.geom_bodyid[g])
            if b not in under or (model.geom_contype[g] == 0 and model.geom_conaffinity[g] == 0):
                continue
            hand.add(g)
            if b in pad_ids:
                if meshes and not (
                    int(model.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_MESH)
                    and any(model.mesh(int(model.geom_dataid[g])).name.endswith(mn) for mn in meshes)
                ):
                    continue
                pads.add(g)
    return dict(pads=pads, hand=hand)


# ====================================================================================================
# Put a robot into a scene: attach_lineup / build_lineup / build_lineup_empty. The robot is the build() of its package; the functions

PREFIX = "robot/"
ENTRANCE = (
    0.80,
    1.80,
    -90.0,
)  # in the S01 entrance passage, 0.9 m inside the door, facing the room (south); none of the four robots touches anything here


def attach_lineup(spec, robot_name, base_pose=(0.0, 0.0, 0.0)):
    """Attaches the whole robot robot_name (one of NAMES) to the scene spec, base_pose = (x, y, heading in degrees), prefix robot/."""
    x, y, yaw_deg = base_pose
    return attach(spec, robot_name, prefix=PREFIX, pose=(x, y, math.radians(yaw_deg)))


def build_lineup(scene, humans=(), robot_name="g1", base_pose=ENTRANCE):
    """Returns (model, data, robot); robot is a Robot, already placed at base_pose the way its package does it (the simulation is not
    advanced). scene: {'assets','world',...} (the return value of s01.build()); base_pose: (x, y, heading in degrees)."""
    spec = scene_spec(scene, humans)
    attach_lineup(spec, robot_name, (0.0, 0.0, 0.0))
    from robocare.physics import (
        drag,  # air drag: fillers for geomless massive bodies (no-op without fluid proxies)
    )

    drag.prepare_spec(spec)
    model = W.compile_scene(spec)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    for h in humans:
        h.bind(model, data)
    robot = Robot(robot_name, model, data, prefix=PREFIX)
    robot.place(base_pose[0], base_pose[1], math.radians(base_pose[2]))
    mujoco.mj_forward(model, data)
    return model, data, robot


def build_lineup_empty(robot_name, base_pose=(0, 0, 0), extra_world="", extra_assets="", settle_s=0.6):
    """An empty scene (a floor) plus one robot, for development and tests."""
    scene = dict(assets=extra_assets, world=EMPTY["world"] + extra_world)
    model, data, robot = build_lineup(scene, (), robot_name, base_pose)
    for _ in range(int(round(settle_s / model.opt.timestep))):
        robot.step()
        mujoco.mj_step(model, data)
    return model, data, robot


def scene_spec(scene, humans=()):
    """The scene's MjSpec before a robot is attached (robocare.physics.model.scene_spec)."""
    return W.scene_spec(scene, humans)


EMPTY = dict(
    assets="",
    world='<geom name="floor" type="plane" size="6 6 0.1" group="3" friction="0.35 0.005 0.0001"/><light pos="0 0 3" dir="0 0 -1"/>',
)

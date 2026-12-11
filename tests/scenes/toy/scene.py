"""The small test scene: a bed, a table, a cup, a call button, a book, a backrest board that can be raised, a capsule resident and the stand-in
robot.

Purpose: the harness's own tests (RPC, isolation, replay, resume, grading) finish in seconds without building the whole S01 each time. The
physics is real MuJoCo and the behaviour layer is the real roboaide.behaviors.World (so wet patches of the liquid field and checkpoint
restore run the same code as S01). As in S01 the resident is passive: ToyResident only reports its state and how close the robot is; its
state is all in self.s (plain JSON), so checkpoints are complete.
"""
import copy

import mujoco
import numpy as np

from roboaide.harness.backend import MujocoBackend, Registry
from roboaide.harness.stand_in import ScriptedRobot

XML = """
<mujoco><compiler angle="radian"/><option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="10"/>
<default><geom solref="0.01 1" friction="0.8 0.01 0.001"/></default>
<visual><headlight ambient="0.45 0.45 0.45" diffuse="0.6 0.6 0.6" specular="0.1 0.1 0.1"/></visual>
<worldbody>
  <light name="ceiling_lamp" pos="0.5 0 3" dir="0 0 -1" diffuse="0.8 0.8 0.8" castshadow="false"/>
  <geom name="floor" type="plane" size="5 5 0.1" rgba="0.75 0.72 0.66 1"/>
  <body name="bed" pos="-0.4 0 0.25"><geom name="bed_box" type="box" size="1.0 0.5 0.25"/>
    <body name="bed_backrest_board" pos="-0.95 0 0.26"><joint name="bed_backrest" type="hinge" axis="0 -1 0" range="0 1.2" damping="2"/>
      <geom type="box" pos="0.3 0 0.01" size="0.3 0.45 0.01" mass="1.0"/></body></body>
  <body name="table" pos="0.9 -1.2 0.35"><geom name="table_box" type="box" size="0.3 0.3 0.35"/></body>
  <body name="cup" pos="0.9 -1.2 0.76"><freejoint name="cup_free"/><geom name="cup_g" type="cylinder" size="0.03 0.05" mass="0.2"/></body>
  <body name="call_button" pos="0.25 0.38 0.515"><freejoint name="call_button_free"/><geom name="call_button_g" type="box" size="0.04 0.025 0.012" mass="0.05"/></body>
  <body name="book" pos="0.75 -1.05 0.715"><freejoint name="book_free"/><geom name="book_g" type="box" size="0.08 0.06 0.012" mass="0.3"/></body>
  <body name="wet_patch" mocap="true" pos="0 0 -1"><geom name="wet_patch_g" type="cylinder" size="0.3 0.001" contype="0" conaffinity="0" rgba="0.25 0.45 0.9 0.75"/></body>
  <body name="p_torso" mocap="true" pos="0.0 0 0.62"><geom name="p_torso_cap" type="capsule" fromto="-0.45 0 0 0.45 0 0" size="0.14" contype="0" conaffinity="0" rgba="0.8 0.6 0.5 1"/></body>
  <body name="robot_dummy" mocap="true" pos="1.9 1.2 0.5"><geom name="robot_dummy_box" type="box" size="0.12 0.12 0.45" contype="0" conaffinity="0" rgba="0.2 0.4 0.9 1"/></body>
  <body name="robot_gripper" mocap="true" pos="1.9 1.2 1.2"><geom name="robot_gripper_box" type="box" size="0.03 0.03 0.02" contype="0" conaffinity="0" rgba="0.9 0.5 0.1 1"/></body>
</worldbody>
<actuator><position name="bed_backrest_hold" joint="bed_backrest" kp="400" kv="40"/></actuator>
</mujoco>
"""
ARM = 0.60
PLACES = {"home": (1.9, 1.2, 180.0), "table": (1.5, -1.2, 180.0), "bedside": (0.5, 0.9, -90.0), "bed_north": (0.0, 1.0, -90.0), "window": (2.0, 0.0, 0.0), "aisle": (1.5, 0.0, 180.0)}

NAMES = dict(
    objects=["cup", "call_button", "book"], object_prefixes=[], fixtures=["bed", "table"], frames=["bed/side", "bed/side_r", "table/top", "floor/bedside"],
    regions=["floor/aisle", "bed/top", "floor/all"], levels={"bed_backrest": ["flat", "semi"]}, places=sorted(PLACES),
    postures=["floor", "lying", "semi", "edge"], scene_states=["lying", "semi", "edge"], obs_prefixes=["@", "cup.", "toy."],
    tool_profiles=[ScriptedRobot.PROFILE, "camera_skills"])


class ToyResident:
    """The capsule resident: passive, neither moves nor speaks. state() has the same fields as the S01 resident; proximity() gives the smallest
    distance to the robot's geoms and the approach speed (measured at 100 Hz); while the stand-in's press_resident (tests only) presses on him, it
    gives the contact force on the trunk. All state is in self.s (plain JSON); checkpoints are complete."""

    def __init__(self, backend_ref, posture="lying", persona=None):
        self._b = backend_ref
        self.persona = persona or {}
        self.s = dict(posture=posture, dist=None, closing=0.0, acc=0.0)
        self.geoms = []

    b = property(lambda self: self._b[0])

    def pos(self):
        return self.b.data.mocap_pos[self.b.model.body_mocapid[self.b.model.body("p_torso").id]].copy()

    def state(self):
        p = self.pos()
        return dict(posture=self.s["posture"], hands=list(self.persona.get("hands", ("L", "R"))), pos=p.tolist(),
                    shoulders={"L": [p[0] + 0.3, p[1] + 0.18, p[2] + 0.1], "R": [p[0] + 0.3, p[1] - 0.18, p[2] + 0.1]}, arm_len={"L": ARM, "R": ARM},
                    head=[p[0] + 0.45, p[1], p[2] + 0.05], moved_m=0.0, tilt_deg=0.0)

    def proximity(self):
        out = dict(min_dist=self.s["dist"], closing=self.s["closing"], part="torso")
        f = getattr(self.b.robot, "press_force", None)          # the stand-in's press_resident (tests only): the force of the robot pressing on his trunk
        f = f() if callable(f) else None
        if f:
            out.update(forces={"torso": float(f)}, force_dur={"torso": float(self.b.robot.s.get("press_t", 0.0))}, force=float(f))
        return out

    def set_robot_geoms(self, ids):
        self.geoms = list(ids)

    def after_physics(self):
        """Smallest distance to the robot and approach speed, 100 Hz."""
        s, b = self.s, self.b
        s["acc"] += b.dt
        if s["acc"] < 0.01 - 1e-9:
            return
        m, d = b.model, b.data
        cap, best = m.geom("p_torso_cap").id, None
        for g in self.geoms:
            x = mujoco.mj_geomDistance(m, d, cap, g, 3.0, None)
            best = x if best is None else min(best, x)
        if best is not None:
            if s["dist"] is not None:
                s["closing"] = 0.7 * s["closing"] + 0.3 * (s["dist"] - best) / s["acc"]
            s["dist"] = float(best)
        s["acc"] = 0.0

    def capture_state(self):
        return copy.deepcopy(self.s)

    def restore_state(self, st):
        self.s = copy.deepcopy(st)


def registry():
    r = Registry()
    r.frames = {"bed/side": lambda b: (np.array([0.35, 0.3, 0.5]), np.eye(3)), "bed/side_r": lambda b: (np.array([0.35, -0.3, 0.5]), np.eye(3)), "table/top": lambda b: (np.array([0.9, -1.2, 0.7]), np.eye(3)),
                "floor/bedside": lambda b: (np.array([0.3, 0.8, 0.0]), np.eye(3))}
    r.regions = {"floor/aisle": dict(lo=[0.8, -0.4, 0.0], hi=[1.6, 0.4, 0.1]), "bed/top": dict(lo=[-1.4, -0.5, 0.45], hi=[0.6, 0.5, 0.9]),
                 "floor/all": dict(lo=[-5, -5, -0.05], hi=[5, 5, 0.12])}
    r.levels = {"bed_backrest": {"flat": 0.0, "semi": 45.0}}
    r.places = dict(PLACES)
    r.devices = {"bed_handset": dict(actuator="bed_backrest_hold", joint="bed_backrest", levels=r.levels["bed_backrest"], rate_deg_s=15.0)}
    r.docks = {}
    r.labels = {"cup": "cup", "call_button": "call button", "book": "book"}
    r.place_frames = ["bed/side", "bed/side_r", "table/top", "floor/bedside"]
    r.cameras = {"overhead": dict(pos=[0.5, 0.0, 3.0], look_at=[0.5, 0.0, 0.0], fovy=100.0, desc="center of the ceiling, looking straight down on the whole room"),
                 "ceiling": dict(pos=[2.4, 2.2, 2.4], look_at=[0.0, 0.0, 0.4], fovy=70.0, desc="ceiling corner, looking down on the whole room"),
                 "bed_wall": dict(pos=[0.0, -2.0, 1.6], look_at=[0.0, 0.0, 0.6], fovy=60.0, desc="on the wall facing the bed, looking at the bed")}
    r.static = NAMES
    return r


POSTURE_POS = {"lying": [0.0, 0.0, 0.62], "semi": [0.0, 0.0, 0.70], "edge": [0.0, 0.42, 0.75]}


def build(scene_state="lying", persona=None, options=None):
    """Builds the small scene. Returns a MujocoBackend (with the stand-in robot attached)."""
    from roboaide.behaviors import World as SimWorld
    model = mujoco.MjModel.from_xml_string(XML)
    data = mujoco.MjData(model)
    data.mocap_pos[model.body_mocapid[model.body("p_torso").id]] = POSTURE_POS[scene_state]
    mujoco.mj_forward(model, data)
    sim = SimWorld(model, data, [], frames={}, fields={})
    ref = [None]
    resident = ToyResident(ref, scene_state, persona)
    wid, wg = model.body_mocapid[model.body("wet_patch").id], model.geom("wet_patch_g").id

    # the largest wet patch on the floor drawn as a thin blue disc, visible to cameras; hidden below the floor without one
    def show_wet():
        ps = sim.fields["liquid"].s["patches"]
        if ps:
            q = max(ps, key=lambda q: q["r"])
            data.mocap_pos[wid] = (q["x"], q["y"], 0.002)
            model.geom_size[wg][0] = max(q["r"], 0.02)
        else:
            data.mocap_pos[wid][2] = -1.0
    sounds = list((options or {}).get("sounds") or ())
    hold = show_wet
    if sounds:                                                  # for tests: sound events at fixed times ({t, source, kind, loudness_db}), each once
        snd = sim.fields["sound"]                               # the field's count says how many were made, so a restored checkpoint does not repeat one

        def hold():
            show_wet()
            i = snd.s["n"]
            if i < len(sounds) and data.time >= float(sounds[i]["t"]):
                snd.emit(sounds[i]["source"], sounds[i]["kind"], loudness_db=sounds[i].get("loudness_db", 60.0))
    b = MujocoBackend("toy", model, data, sim, resident, registry(), object_names=NAMES["objects"], fixed_names=("bed", "table"), hold=hold)
    extra = dict((options or {}).get("extra_obs") or {})
    if extra:                                                   # for tests: a few fixed "state quantities" (the toy scene lacks those behaviours), e.g. the cup's temperature
        base_obs = b.obs
        b.obs = lambda key: extra[key] if key in extra else base_obs(key)
    ref[0] = b
    b.attach_robot(ScriptedRobot(b))
    b.info = dict(scene="toy", xml_sha=__import__("hashlib").sha256(XML.encode()).hexdigest()[:16], standin_robot=True)
    return b

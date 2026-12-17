"""One original lemon and the mechanical scale, viewed from the dining aisle."""

import math
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from ._d02_controls import Released, contact_set, joint, protected_contacts
from ._d02_lcd import ScaleLCD, landmarks, panel
from .kitchen import BOWL, LEMON, SCALE, History, place, vertical
from .kitchen import prepare as setup_room

SCENE_STATE = "old_person_table"
OPTIONS = {}
SETUP = {"settle_s": 0.72}
INITIAL = {}
EPISODES = 1
PREFIX = "kitchen_scale_dial_"
PAN = PREFIX + "stage"
G_PER_RAD = 2000.0 / math.tau


def prepare(backend, setup):
    setup_room(1, backend, setup)
    # Reuse the native look loader. Only these three visual collections change;
    # the existing body transforms and the actual spring/rack/gear are the source.
    look = backend.scene_look
    face = str(Path(__file__).parent / "data" / "d02_01" / "d02_01_face.blend")
    parts = {PREFIX + k for k in ("housing", "pointer", "dial")}
    look["assets"] = [dict(a, blend=face) if a.get("body") in parts else a for a in look.get("assets", [])]
    look["targets"] = dict(
        look.get("targets", {}),
        kitchen_scale_lcd=[panel(SCALE)],
        kitchen_scale_dial_needle=dict(
            body=PREFIX + "dial", object="Calibrated cursor", value="rot_z", pivot=[0.0, 0.0, 0.0], sign=1.0
        ),
    )
    m, d = backend.model, backend.data
    # The instrument can enter the solver's sleep state before its spring settles.
    # Keep that single tree active. Do not change the spring, gear, weight or output.
    tree = int(m.body_treeid[m.body(SCALE).id])
    if tree < 0:
        raise ValueError("Expected the original dynamic spring scale")
    m.tree_sleep_policy[tree] = int(mujoco.mjtSleepPolicy.mjSLEEP_NEVER)
    place(backend, LEMON, (4.144, 2.909, 0.797))
    place(backend, "tangerine_body", (4.245, 2.910, 0.807))
    # Keep the resident's place untouched. Bare wood, not two overlapping mats.
    mat = d.joint(m.body_jntadr[m.body("mat_n_body").id])
    mat.qpos[:] = (0.302, 2.329, 0.901, 0.7071067811865476, 0.0, 0.0, 0.7071067811865476)
    mat.qvel[:] = 0.0
    center = d.body(SCALE).xpos.copy()
    dest = np.array([3.805, 3.103, 0.764])
    rot = (
        Rotation.from_euler("z", -36, degrees=True)
        * Rotation.from_quat(d.body(SCALE).xquat, scalar_first=True).inv()
    )
    for name in (SCALE, BOWL):
        q = d.joint(m.body_jntadr[m.body(name).id])
        q.qpos[:3] = dest + rot.apply(q.qpos[:3] - center)
        q.qpos[3:] = (rot * Rotation.from_quat(q.qpos[3:], scalar_first=True)).as_quat(scalar_first=True)
        q.qvel[:] = 0.0
    mujoco.mj_forward(m, d)


class Weigh(Released, History):
    controls = {1: (PREFIX, BOWL, LEMON)}

    def __init__(self, n, b, setup):
        self.display = ScaleLCD(b.sim)
        super().__init__(n, b, setup)

    def baseline(self, b):
        self.pan = protected_contacts(b, (PAN,))
        self.bowl = protected_contacts(b, (BOWL,))
        self.lemon = protected_contacts(b, (LEMON,))
        self.instrument = protected_contacts(b, (PREFIX,))
        self.mass = float(b.model.body(LEMON).mass[0]) * 1000
        self.container = float(b.model.body(BOWL).mass[0]) * 1000
        face = b.resident.h
        self.eye_offsets = [face.heads[face.idx("eye." + k)] - face.heads[face.idx("head")] for k in "LR"]
        self.state.update(since_zero=None, zero=None, loaded=False)
        return dict(
            initial_zero=abs(b.sim.behaviors["kitchen_scale"].s["grams"]) <= 3.0,
            knob=joint(b, PREFIX + "knob"),
        )

    def visible(self, b):
        # Coordinates of the physical needle strip in its own attached frame.
        pointer = b.data.body(PREFIX + "pointer")
        head = b.data.body("p_head")
        housing = b.data.body(SCALE)
        R = pointer.xmat.reshape(3, 3)
        H = head.xmat.reshape(3, 3)
        endpoints = [
            pointer.xpos
            + R @ (np.array([0.0, -0.0707906, 0.1195722]) + s * np.array([0.0, 0.2544933, 0.9670745]))
            for s in (-0.029, 0.029)
        ]
        endpoints.extend(landmarks(housing))
        # The dining aisle is west of the table. Check facing and the live lines to both eyes,
        # not the old cabinet-side axis of the scale before relocation.
        normal = housing.xmat.reshape(3, 3) @ np.array([0.0, -0.9670745, 0.2544933])
        if normal[0] > -0.30:
            return False
        for offset in self.eye_offsets:
            eye = head.xpos + H @ offset
            for p in endpoints:
                v = p - eye
                length = np.linalg.norm(v)
                v /= length
                if v @ (-H[:, 1]) < 0.85 or v @ normal > -0.45:
                    return False
                g = np.zeros(1, dtype=np.int32)
                dist = mujoco.mj_ray(b.model, b.data, eye, v, None, 1, b.model.body("p_head").id, g)
                if 0 <= dist < length - 0.0001:
                    return False
        return True

    def sample(self, b):
        self.display.sample()
        s = self.state
        if "opening" not in s:
            s["opening"] = self.baseline(b)
        meter = b.sim.behaviors["kitchen_scale"].s
        knob = joint(b, PREFIX + "knob")
        if s["opening"]["initial_zero"] and abs(knob - s["opening"]["knob"]) > 0.002:
            s["unsafe"] = True
        if contact_set(b, self.pan, ~(self.instrument | self.bowl)) or contact_set(
            b, self.bowl, ~(self.pan | self.lemon)
        ):
            s["unsafe"] = True
        if contact_set(b, self.lemon, self.bowl):
            if s["zero"] is None:
                s["unsafe"] = True
            s["loaded"] = True
        if s["loaded"]:
            if s["zero"] is None or abs(knob - s["zero"]) > 0.002:
                s["unsafe"] = True
        elif (
            meter["stable"]
            and abs(meter["grams"]) <= 3
            and abs(meter["gross_g"] - self.container) <= 6
            and self.supported(b, BOWL, [PAN])
            and not contact_set(b, self.instrument, self.robot_links)
        ):
            if s["since_zero"] is None:
                s["since_zero"] = float(b.data.time)
            if b.data.time - s["since_zero"] >= 0.12:
                s["zero"] = knob
        else:
            s["since_zero"] = None
            s["zero"] = None
        super().sample(b)

    def check(self, b):
        a = b.sim.behaviors["kitchen_scale"].s
        expected = self.mass + self.container
        if not self.state["loaded"] or not a["stable"]:
            return False, a["overload"]
        # The spring and hand are independent of the objective's true mass and reaction checks.
        gross = G_PER_RAD * joint(b, PREFIX + "pointer")
        net = gross - G_PER_RAD * joint(b, PREFIX + "dial")
        g = -float(b.model.opt.gravity[2])
        success = (
            abs(gross - expected) <= 6
            and abs(net - self.mass) <= 5
            and abs(a["gross_g"] - expected) <= 6
            and abs(a["grams"] - self.mass) <= 5
            and abs(1000 * vertical(b, LEMON, [BOWL]) / g - self.mass) <= 5
            and abs(1000 * vertical(b, BOWL, [PAN]) / g - expected) <= 6
            and self.supported(b, LEMON, [BOWL])
            and self.supported(b, BOWL, [PAN])
            and self.supported(b, SCALE, ["table_table"])
            and np.linalg.norm(self.x(b, LEMON)[:2] - self.x(b, BOWL)[:2]) < 0.09
            and self.visible(b)
        )
        return bool(success), a["overload"]


def begin_capture(backend, setup):
    # The scale display is visible even when no weighing outcome is being evaluated.
    backend.capture_devices = ScaleLCD(backend.sim).sample
    backend.capture_devices()


def begin(backend, setup):
    return Weigh(1, backend, setup)

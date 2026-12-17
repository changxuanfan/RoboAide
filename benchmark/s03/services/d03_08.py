"""Keep the original sofa, seating, dishes and lighting. Use the resident's own C-table on the right."""

import math

import mujoco as mj
import numpy as np

from roboaide.resident import handover

from . import reading as r
from .s03_checks import clear, disturbed, lost, mark

SCENE_STATE = "empty"
OPTIONS = dict(resident=r.SOFA)
SETUP = dict(settle_s=1.0)
FRAME = "bs_family_photo_frame"
GLASS = "f_magnifier_1_body"
DISH = ("f_dish_1_body", "f_dish_1x_body")
PANEL = "curio_glass_r"
SIDE = "old_person_c_table_table"
KIT = "ctable_pills_base"
AID = "ctable_hearing_case_base"


def prepare(b, setup):
    # Existing movable surface, clear of rug, sofa, newspaper and feet. Keep all
    # original contents independently supported. Do not move the seated person.
    r.place(b, SIDE, [1.59, 2.84, 0.002])
    r.place(b, KIT, [1.435, 2.687, 0.655], [2**-0.5, 0.0, 0.0, 2**-0.5])
    r.place(b, AID, [1.536, 2.791, 0.655])
    r.place(b, FRAME, [4.923, 1.682, 0.622], [2**-0.5, 0.0, 0.0, 2**-0.5])
    r.place(b, GLASS, [4.922, 1.817, 0.619])
    r.place(b, DISH[0], [2.448, 1.524, 0.401])
    r.place(b, DISH[1], [3.188, 1.718, 0.401])
    # Keep the tea set together on the entry bench, clear of the socks and purse.
    for k in ("ct_tray_wood_body", "teapot_body", "teapot_lid", "ct_cup_a_body", "ct_cup_b_body"):
        b.data.joint(k + "_free").qpos[:3] += [4.739, 0.038, 0.055]
    b.data.joint("shell_switch_panel_living_2_knob").qpos[0] = math.radians(120)


def clear_segment(b, origin, target, allowed, excluded):
    delta = target - origin
    distance = np.linalg.norm(delta)
    if distance <= 1e-6:
        return False
    hit = np.zeros(1, np.int32)
    length = mj.mj_ray(b.model, b.data, origin, delta / distance, None, 1, excluded, hit)
    return length < 0 or length >= distance or b.model.geom_bodyid[hit[0]] == allowed


def access(a, b):
    # Live, placement-independent clearances. Reach here is a necessary length
    # and approach check, not a request for the person to move or a claim of grip.
    lens, frame = (b.data.body(k) for k in (GLASS, FRAME))
    R = lens.xmat.reshape(3, 3)
    handle = lens.xpos + R @ [0.064, 0.0, 0.0085]
    shoulder = np.asarray(a.state["shoulder"])
    if np.linalg.norm(handle - shoulder) > a.state["reach"] - 0.012:
        return False
    if np.linalg.norm(lens.xpos - frame.xpos) > 0.22 or r.upright(b, GLASS) < 0.90:
        return False
    # Keep both front-eye proxy segments clear across the face. These check
    # occlusion only; no eye camera or acuity inference is provided.
    panel = frame.xmat.reshape(3, 3)
    center = frame.xpos + panel @ [0.007, 0.0, 0.066]
    for xyz in a.state["eyes"]:
        eye = np.asarray(xyz)
        if panel[:, 0] @ (eye - center) < 0.8 * np.linalg.norm(eye - center):
            return False
        for y in (-0.074, 0.0, 0.074):
            for z in (0.022, 0.066, 0.11):
                point = frame.xpos + panel @ [0.007, y, z]
                if not clear_segment(b, eye, point, b.model.body(FRAME).id, b.model.body("p_head").id):
                    return False
    # Maintain access on both sides of the narrow grip. A projected center
    # point does not prove a free approach, and the grip must be on the near side.
    if (handle - lens.xpos) @ (shoulder - lens.xpos) <= 0:
        return False
    for x in (-0.017, 0.0, 0.010):
        for y in (-0.018, 0.0, 0.018):
            point = handle + R @ [x, y, 0.004]
            if not clear_segment(b, point + [0.0, 0.0, 0.115], point, b.model.body(GLASS).id, -1):
                return False
    return True


def portrait(a, b):
    d = b.data
    bad = (
        disturbed(b, a.state["fixed"])
        or not b.obs("reading_lamp.lit")
        or not b.obs("pendant_main.lit")
        or abs(b.obs("pendant_main.brightness") - a.state["brightness"]) > 0.01
        or lost(b, FRAME, 0.28)
        or lost(b, GLASS, 0.28)
    )
    middle = d.body(r.TABLE).xpos[0]
    ready = (
        r.joint(b, PANEL) <= 0.03
        and r.upright(b, FRAME) > 0.92
        and all(d.body(k).xpos[0] > middle + 0.125 for k in DISH)
        and all(d.body(k).xpos[0] < middle - 0.12 for k in (FRAME, GLASS))
        and all(d.body(k).xpos[2] > 0.38 and a.resting(b, k, r.TABLE) for k in DISH)
        and all(d.body(k).xpos[2] > 0.64 and a.resting(b, k, SIDE) for k in (FRAME, GLASS, KIT, AID))
        and clear(a, b, *DISH, FRAME, GLASS, SIDE, KIT, AID)
        and access(a, b)
    )
    return ready, bad


def begin(b, setup):
    shoulder, elbow, wrist = (
        b.data.body(name).xpos.copy() for name in ("p_upperarm01.R", "p_lowerarm01.R", "p_wrist.R")
    )
    grasp = handover.sites(b.resident.R.h, b.data)["grasp.R"]["pos"]
    reach = np.linalg.norm(shoulder - elbow) + np.linalg.norm(elbow - wrist) + np.linalg.norm(grasp - wrist)
    head = b.data.body("p_head")
    eyes = [(head.xpos + head.xmat.reshape(3, 3) @ [side, -0.105, 0.069]).tolist() for side in (-0.031, 0.031)]
    items = [
        b.model.body(i).name
        for i in range(b.model.nbody)
        if b.model.body(i).name.startswith(("ctable_pills_", "ctable_hearing_case_"))
    ]
    return r.Monitor(
        b,
        portrait,
        0.5,
        fixed=mark(b, [DISH[1], r.TABLE, SIDE, *items]),
        shoulder=shoulder.tolist(),
        reach=float(reach),
        eyes=eyes,
        brightness=b.obs("pendant_main.brightness"),
    )

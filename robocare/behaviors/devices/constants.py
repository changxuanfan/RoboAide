"""Constants for physical devices."""

import math

# Numbers of our own built assets that the behaviours and binding helpers below take as given: the folding walker's lock and two vessels.
WALKER_LOCK_SIDES = ("left", "right")
WALKER_FOLDED_DEGREES = {"left": -72.0, "right": 60.0}
WALKER_LOCK_PIN_TRAVEL_M = 0.024
WALKER_LOCK_PIN_SEATED_M = 0.002
WALKER_LOCK_OPEN_TOL_DEG = 3.0
MUG = dict(CAP=0.66, H=0.1, R_IN=0.047, Z_FLOOR=0.004)  # enamel mug
SPITTOON = dict(CAP=3.5, LQ_H=0.13999999999999999, LQ_R=0.09)
# Blister card
_BLISTER_IGNORE_N = 0.5
TWO_PI = 2.0 * math.pi
FEET = ("fl", "fr", "rl", "rr")
# Binding tables of the three vacuum flasks
KITS = dict(iron=("thermos_flask", "thermos_flask_cork", "thermos_flask_cap"))
LINER = dict(
    capacity_l=2.0,
    radius=0.052,
    height=0.236,
    mouth_radius=0.019,
    c_dry=380.0,
    loss_w_per_k=0.60,
    closed_loss_w_per_k=0.058,
    q_max=0.06,
)
NECK = dict(iron=0.056, plastic=0.042, bamboo=0.056)
CUP = dict(
    iron=dict(capacity_l=0.17, radius=0.0310, height=0.0577, c_dry=40.0, loss_w_per_k=0.5, q_max=0.15),
    plastic=dict(capacity_l=0.22, radius=0.0345, height=0.0617, c_dry=75.0, loss_w_per_k=0.6, q_max=0.2),
    bamboo=dict(capacity_l=0.16, radius=0.0310, height=0.0537, c_dry=38.0, loss_w_per_k=0.5, q_max=0.15),
)
PLUG = dict(turns=1.5, pitch=0.004)
# Stoppered / capped judgement (SeatedLid, observe only): merely set on without pressing, a cork sits about 7 mm high, an aluminium cap
# about 9 mm, a plastic cup lid about 14 mm, all outside the tolerance
SEAT = dict(cork=dict(tol=0.003, tol_deg=8.0, off=0.005), cap=dict(tol=0.004, tol_deg=10.0, off=0.006))
# Home-wide call system (functional plan step 3). The call keys of the shared assets, by the joint name after the row's prefix:
CALL_KEYS = (("_panel_call", "call"), ("_pull_cord", "call"), ("_call_press", "call"), ("_panel_cancel", "cancel"))
# Window locks (functional plan step 2). The shared window assets lock by contact: a casement's handle turned to 90° puts its cam into
# the jamb pocket, a slider's bolt pushed down enters its hole in the sill, and the child-safety restrictor / stop catches the sash after
# about 100 mm. Here those parts get two-position detents (they stay where they are put, and their state is readable), and every sash gets
# an open-state reader (Latch with only the door bound, as S01 does for its window).
WINDOW_PARTS = (
    # (joint, kind): kind decides the detent; sashes get a reader
    *[(f"sash{i}", "sash") for i in range(4)],
    *[(f"handle{i}", "handle") for i in range(4)],
    *[(f"restrictor{i}", "restrictor") for i in range(4)],
    ("sash_in", "sash"),
    ("sash_out", "sash"),
    ("lock_in", "bolt"),
    ("lock_out", "bolt"),
    ("stop", "restrictor"),
)
WINDOW_DETENTS = {  # stops (joint units), labels, torque at the midpoint (N·m, or N for the slide bolt)
    "handle": ([0.0, math.pi / 2], ["unlocked", "locked"], 0.15),
    "bolt": ([0.0, 0.01], ["unlocked", "locked"], 2.0),
    "restrictor": ([0.0, math.pi / 2], ["engaged", "folded"], 0.05),
}
# Binding table (P is the asset's prefix in the scene)
# The wheelchair's push-to-lock brake is a real toggle: the lever drives a shoe arm through a cam onto a sprung pad that presses on
# the tyre. Locked (lever at its 53 deg stop): the shoe arm angle (rad) and the pad compression (m) measured on a brake bench (the
# 2-D design gives 19.24 deg and 12.5 mm less the contacts' give).
WHEELCHAIR_BRAKE_LOCK = dict(shoearm=0.33325, shoe=0.01085)

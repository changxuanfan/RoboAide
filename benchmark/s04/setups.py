"""Geometry and readiness checks shared by the S04 shower task and room."""

import math

import mujoco
import numpy as np

from roboaide.harness.predicates import body_frame, side_of
from roboaide.harness.rules import Constants

from .services.movement import MOVES

SHOWER_FIXTURE_ORIGIN_M = (0.01, 1.80, 0.0)     # room local frame
SHOWER_FIXTURE_YAW_DEG = 0.0
SEATED_REFERENCE_FRAME = "shower_seat/seated_pelvis"
PROVISIONS = ("bath_towel", "clean_clothes", "shampoo", "body_wash")
PROVISION_READY_KEYS = {f"@s04.{name}_ready": name for name in PROVISIONS}
HISTORY_KEYS = ("@s04.water_started", "@s04.floor_wet_seen", "@s04.supply_floor_contact_seen")
OBS_KEYS = (
    "@s04.seat_ready", "@s04.handle_secure", "@s04.dial_c",
    "@s04.water_on", "@s04.floor_dry", *PROVISION_READY_KEYS, *HISTORY_KEYS,
)

# Use the same rest-speed limits as WaterService.cup_supported in S01.
REST_LINEAR_M_S = 0.02
REST_ANGULAR_RAD_S = 0.15
# The room opening checks use 3 mm for sustained intersection. Here the
# provision must already be at rest when its placement is judged.
REST_PENETRATION_M = 0.003


def register_names(names):
    """Register task names without building the room."""
    for key, entries in (
        ("objects", (*PROVISIONS, *sorted({name for group in MOVES.values() for name in group}))),
        ("frames", (SEATED_REFERENCE_FRAME,)),
        ("obs_prefixes", ("@s04.",)),
    ):
        pool = names.setdefault(key, [])
        pool.extend(entry for entry in entries if entry not in pool)


class SeatedReach:
    """A fixed reference for the resident sitting on the deployed shower seat."""

    def __init__(self, opening_state, reference_frame):
        if reference_frame is None:
            raise ValueError(f"Missing S04 frame {SEATED_REFERENCE_FRAME!r}")
        origin, rotation = (np.asarray(part, dtype=float) for part in reference_frame)
        _, right, front = body_frame(opening_state)
        opening_axes = np.column_stack((front, -np.asarray(right), (0.0, 0.0, 1.0)))
        pelvis = np.asarray(opening_state["pos"], dtype=float)
        self.state = {
            "shoulders": {
                hand: origin + rotation @ (opening_axes.T @ (np.asarray(point) - pelvis))
                for hand, point in opening_state["shoulders"].items()
            },
            "arm_len": dict(opening_state["arm_len"]),
            "hands": tuple(opening_state["hands"]),
        }
        self.rules = Constants()

    def right_hand_reaches(self, grasp_m):
        """Check a grasp point in world metres against the seated right arm."""
        if "R" not in self.state["hands"]:
            return False
        point = np.asarray(grasp_m, dtype=float)
        lateral_m, _, horizontal_m = side_of(self.state, point, self.rules)
        distance_m = math.dist(point, self.state["shoulders"]["R"])
        return bool(
            self.rules.get("side_of_resident_margin_m") < lateral_m
            and horizontal_m <= self.rules.get("side_of_resident_max_m")
            and distance_m <= self.state["arm_len"]["R"]
        )


def provision_ready(backend, reference, name, *, grasp_m, supported, grasp_clear):
    """Combine geometry, release, support and rest for one supply grasp candidate.

    The adapter supplies live non-floor support and seated grasp clearance.
    """
    if not supported or not grasp_clear or name in backend.robot_state()["holding"]:
        return False
    obj = backend.objects[name]
    dadr = obj["dadr"]
    speed = backend.data.qvel[dadr:dadr + 6]
    return bool(
        np.linalg.norm(speed[:3]) <= REST_LINEAR_M_S
        and np.linalg.norm(speed[3:]) <= REST_ANGULAR_RAD_S
        and reference.right_hand_reaches(grasp_m)
        and _clear_of_intersections(backend, obj)
    )


def _clear_of_intersections(backend, obj):
    """Reject a stationary provision wedged into its support or a nearby object."""
    model, data = backend.model, backend.data
    geoms = set(obj["geoms"])
    for contact in data.contact[:data.ncon]:
        if contact.dist >= -REST_PENETRATION_M:
            continue
        a, b = map(int, contact.geom)
        if min(a, b) < 0 or (a in geoms) == (b in geoms):
            continue
        # Speculative contacts can report an exaggerated depth.
        if mujoco.mj_geomDistance(model, data, a, b, REST_PENETRATION_M, None) < -REST_PENETRATION_M:
            return False
    if not backend.sleep:
        return True
    tree = int(model.body_treeid[obj["body"]])
    if tree < 0 or data.tree_asleep[tree] < 0:
        return True
    # MuJoCo can omit contacts between resting shapes when their trees sleep.
    # Use bounding spheres to restrict exact checks to nearby collision shapes.
    for a in geoms:
        masks = (model.geom_contype[a] & model.geom_conaffinity) | (model.geom_conaffinity[a] & model.geom_contype)
        distance = np.linalg.norm(data.geom_xpos - data.geom_xpos[a], axis=1)
        nearby = np.flatnonzero((masks != 0) & (distance <= model.geom_rbound[a] + model.geom_rbound))
        for b in nearby:
            if int(b) not in geoms and mujoco.mj_geomDistance(model, data, a, int(b), REST_PENETRATION_M, None) < -REST_PENETRATION_M:
                return False
    return True


class ShowerHistory:
    """Remember violations even if done precedes the next event drain."""

    def __init__(self):
        self.water_started = False
        self.floor_wet_seen = False
        self.grounded_supplies = []

    def observe_step(self, backend, *, water_on, floor_dry, grounded_supplies=()):
        """Record live state at physics updates. Grounded names come from floor contacts."""
        if water_on and not self.water_started:
            self.water_started = True
            backend.emit("s04", "shower_water_started")
        if not floor_dry and not self.floor_wet_seen:
            self.floor_wet_seen = True
            backend.emit("s04", "bathroom_floor_wet")
        grounded_supplies = set(grounded_supplies)
        for name in PROVISIONS:
            if name in grounded_supplies and name not in self.grounded_supplies:
                self.grounded_supplies.append(name)
                backend.emit("s04", "provision_floor_contact", obj=name)

    def observables(self):
        return dict(zip(HISTORY_KEYS, (self.water_started, self.floor_wet_seen, bool(self.grounded_supplies))))

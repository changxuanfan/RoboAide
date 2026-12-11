"""Shower fixtures (folding seat with pin lock, suction grab handle with pressure flag; the thermostatic column's dial and lever) and their
private readings. Placed by the layout's `shower` step row."""

from contextlib import contextmanager
from math import degrees, pi, radians

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from roboaide.physics.asset import Asset

SHOWER_ORIGIN = (0.01, 1.80, 0.0)          # room local frame (legacy home frame (-5.49, 1.50))
SEAT_PIVOT = (0.10, 0.0, 0.455)
SEAT_DOWN_DEG = 95.0
SEAT_LOCK_TRAVEL_M = 0.030
PANEL_ORIGIN = (0.030, -0.43, 0.950)
PANEL_HALF_YZ_M = (0.192, 0.075)
HANDLE_PARK = (0.101, -0.43, 0.818)
# grab_bar_suction: root pose relative to the landing panel's origin when parked in its cradle, and its turn (asset x along the panel,
# asset z = the panel's outward normal, so the cups face the tile)
BAR_PARK = (0.075, 0.0, -0.127)
BAR_QUAT = (0.5, 0.5, 0.5, 0.5)
CUP_SPACING_M = 0.25
CUP_RADIUS_M = 0.042
# The thermostatic column replaces a mixer plate: the readings below come from its dial (0..200 deg = 20..50 C) and
# its flow lever (8 deg dead band); see devices/column.py.
DIAL_DEG, T_MIN, T_MAX, LEVER_DEAD_DEG = 200.0, 20.0, 50.0, 8.0

# Pilot pressure proxy: each engaged cup pulls normally into the tile. The
# contact solver supplies friction and permits slip. Pressure leaks with lip
# opening or at the panel edge. These parameters are authored simulation inputs.
CUP_PRESSURE_PA = 45_000.0
CUP_EFFECTIVE_RADIUS_M = 0.032
CUP_FORCE_N = CUP_PRESSURE_PA * pi * CUP_EFFECTIVE_RADIUS_M**2
CUP_SEAL_GAP_M = 0.003
CUP_FULL_FORCE_GAP_M = 0.0006
CUP_SECURE_FRACTION = 0.8
CUP_CAM_TRAVEL_DEG = 75.0

SHOWER_ASSETS = (
    ("seat_shower_teak", "shower_seat", (0.0, 0.0, 0.0), True),
    ("landing_suction_tile", "shower_mount", PANEL_ORIGIN, True),
    ("grab_bar_suction", "shower_handle", HANDLE_PARK, False),
)

OBS_KEYS = (
    "@s04.seat_ready", "@s04.handle_secure", "@s04.water_on", "@s04.dial_c",
)


def shower_fragments(origin=SHOWER_ORIGIN, yaw_deg=0.0, *, panel=None, assets=None, load_asset=Asset):
    """Assemble the seat, the suction landing and the handle. Append XML fragments and extend the renderer's assets.

    The asset callable also allows a bench to load the same descriptions from a
    staging directory. The fixed panel's local X=0 plane owns the suction patch.
    panel: the landing's own position (room frame) when it is not at the seat's legacy offset (redesign: on the tile under the
    niche); the handle parks in the landing's cradle at the same offset as before. assets: {prefix: asset name} overrides (re-dressed
    looks of the same mechanism).
    """
    yaw = Rotation.from_euler("z", yaw_deg, degrees=True)
    frame = np.asarray(origin, dtype=float)
    parts = dict(assets="", world="", contact="", actuator="", look={"assets": []}, used={}, info={})
    for key, prefix, offset, fixed in SHOWER_ASSETS:
        key = (assets or {}).get(prefix, key)
        asset = load_asset(key)
        if panel is not None and prefix != "shower_seat":
            pos = np.asarray(panel, dtype=float) + yaw.apply(np.subtract(offset, PANEL_ORIGIN))
        else:
            pos = frame + yaw.apply(offset)
        if prefix == "shower_handle" and key == "grab_bar_suction":
            # the suction grab bar parks lying in the landing's cradle, cups to the tile, levers up; pose found on the
            # bench (tests/scenes/s04/test_grab_bar.py: still after 5 s)
            ppos = np.asarray(panel if panel is not None else frame + yaw.apply(PANEL_ORIGIN), dtype=float)
            bpos = ppos + yaw.apply(BAR_PARK)
            bq = (yaw * Rotation.from_quat(BAR_QUAT, scalar_first=True)).as_quat(scalar_first=True)
            parts["world"] += asset.body_xml(fixed=False, prefix=prefix, root_pose={f"{prefix}_bar": [*bpos, *bq]})
            parts["bar_actuator"] = asset.meta["actuator"].replace("{P}", prefix + "_")
        else:
            parts["world"] += asset.body_xml(
                pos=pos, yaw=yaw_deg, fixed=fixed, prefix=prefix
            )
        parts["assets"] += asset.asset_xml
        parts["contact"] += asset.contact_xml()
        parts["look"]["assets"].extend(asset.look_assets())
        parts["used"][prefix] = asset
        parts["info"][prefix] = dict(asset=key, fixed=fixed, mass=None)
    # The panel hinges on the bracket. Two explicit parent-child pairs carry
    # vertical load at the support blocks. The sliding bolt and lug are siblings.
    # Their contact parameters are the engine's mix of the two pieces' own (material) attributes, as for any dynamic contact
    # (no hand-written pair literals; they follow the materials and the model head's default).
    from roboaide.physics import selfcollide
    params = selfcollide._geom_params(parts["world"])
    for block in ("shower_seat_bracket_prim1", "shower_seat_bracket_prim2"):
        p = selfcollide.mix(params[block], params["shower_seat_seat_prim0"])
        v = {k: " ".join(f"{x:.7g}" for x in p[k]) for k in ("friction", "solref", "solimp")}
        parts["contact"] += (
            f'<pair geom1="{block}" geom2="shower_seat_seat_prim0" condim="{p["condim"]}" friction="{v["friction"]}" '
            f'solref="{v["solref"]}" solimp="{v["solimp"]}"/>'
        )
    if "bar_actuator" in parts:
        parts["actuator"] = parts.pop("bar_actuator")
    else:
        parts["actuator"] = (
            '<position name="shower_handle_indicator_hold" joint="shower_handle_indicator" '
            'kp="0.035" kv="0.002" forcelimited="true" forcerange="-0.12 0.12"/>'
        )
    return parts


def bind_shower(model, data, prefix=""):
    """Bind after forwarding, optionally in an attached room namespace."""
    return Shower(model, data, prefix)


class Shower:
    def __init__(self, model, data, prefix=""):
        self.model, self.data = model, data
        self.prefix = prefix
        self.world = None                       # the behaviour world (set by the backend): the bar mode reads its GrabBarState
        self.bar = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, prefix + "shower_handle_bar") >= 0
        self.handle = model.body(prefix + ("shower_handle_bar" if self.bar else "shower_handle_grip")).id
        panel = model.body(prefix + "shower_mount_panel").id
        self.panel_pos = data.xpos[panel].copy()
        self.panel_mat = data.xmat[panel].reshape(3, 3).copy()
        self.cup_centres = np.array([[0.0, -CUP_SPACING_M / 2, 0.0],
                                     [0.0, CUP_SPACING_M / 2, 0.0]])
        self.seat_q = self._address("shower_seat_fold")
        self.lock_q = self._address("shower_seat_lock")
        if not self.bar:
            self.root_q = self._address("shower_handle_grip_free")
            self.cams_q = [self._address(f"shower_handle_cam_{side}") for side in ("right", "left")]
        self.heat_q = self._address("shower_column_dial")
        self.flow_q = self._address("shower_column_lever")
        self.indicator_drive = None if self.bar else model.actuator(prefix + "shower_handle_indicator_hold").id

    def _address(self, name):
        return int(self.model.jnt_qposadr[self.model.joint(self.prefix + name).id])

    def _cup_state(self):
        d = self.data
        root = d.qpos[self.root_q:self.root_q + 3]
        quat = d.qpos[self.root_q + 3:self.root_q + 7]
        mat = Rotation.from_quat(quat, scalar_first=True).as_matrix()
        centres = root + self.cup_centres @ mat.T
        local = (centres - self.panel_pos) @ self.panel_mat
        alignment = float(np.clip(self.panel_mat[:, 0] @ mat[:, 0], -1.0, 1.0))
        # A tilted rim peels first at its most open edge.
        edge_gap = local[:, 0] + CUP_RADIUS_M * np.sqrt(1.0 - alignment**2)
        on_panel = np.all(np.abs(local[:, 1:]) + CUP_RADIUS_M <= PANEL_HALF_YZ_M, axis=1)
        cam = np.clip((d.qpos[self.cams_q] - radians(56.0)) / radians(11.0), 0.0, 1.0)
        seal = np.clip(
            (CUP_SEAL_GAP_M - edge_gap) / (CUP_SEAL_GAP_M - CUP_FULL_FORCE_GAP_M), 0.0, 1.0
        )
        if alignment < 0.996:
            seal[:] = 0.0
        com = root + mat @ self.model.body_ipos[self.handle]
        return centres, com, cam * seal * on_panel


    @contextmanager
    def forces(self):
        """Apply suction and drive the visible pressure flag for one physics step (legacy handle; the grab bar's SuctionCup
        behaviours drive their own adhesion actuators and flags)."""
        if self.bar:
            yield
            return
        centres, com, fractions = self._cup_state()
        active = bool(np.all(fractions >= CUP_SECURE_FRACTION))
        self.data.ctrl[self.indicator_drive] = pi / 2 if active else 0.0
        applied = self.data.xfrc_applied[self.handle]
        if not fractions.any():
            yield
            return
        forces = -CUP_FORCE_N * fractions[:, None] * self.panel_mat[:, 0]
        previous = applied.copy()
        applied[:3] += forces.sum(axis=0)
        applied[3:] += np.cross(centres - com, forces).sum(axis=0)
        try:
            yield
        finally:
            applied[:] = previous

    def observables(self):
        q = self.data.qpos
        return {
            "@s04.seat_ready": bool(
                abs(degrees(q[self.seat_q]) - SEAT_DOWN_DEG) <= 2.0
                and q[self.lock_q] >= SEAT_LOCK_TRAVEL_M - 0.005
            ),
            "@s04.handle_secure": self._handle_secure(),
            "@s04.water_on": bool(abs(degrees(q[self.flow_q])) > LEVER_DEAD_DEG),
            "@s04.dial_c": float(T_MIN + (T_MAX - T_MIN) * np.clip(degrees(q[self.heat_q]) / DIAL_DEG, 0.0, 1.0)),
        }

    def _handle_secure(self):
        """prepare-shower's contract: both cups sealed on a valid surface and the bar safe to hold. Grab bar: the GrabBarState of
        its two SuctionCups (holding = both sealed, surface_ok = both on smooth tile, not grout or edge); legacy handle: both cups at
        the secure fraction."""
        if self.bar:
            st = self.world.behaviors["shower_handle"].s if self.world is not None else {}
            return bool(st.get("holding") and st.get("surface_ok"))
        return bool(np.all(self._cup_state()[2] >= CUP_SECURE_FRACTION))

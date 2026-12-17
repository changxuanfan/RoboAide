"""Private evidence for the resident's request to inspect and secure the porch mailbox.

No camera pixels, identifiers or evaluator-only states are delivered to the actor.
The camera test is opportunity for inspection, never evidence of comprehension.
"""

import math

import mujoco
import numpy as np

from roboaide.physics import contacts

KEY = "key_tagged_mailbox_key"
SPARE = "key_tagged_door_spare_key"
NOTICE = "mail_parcel_notice_sheet"
BILL = "mail_water_bill_sheet"
BOX = "mailbox_wall_lockable_box"
TRAY = "key_tray_tray"
RACK = "foyer_mail_rack_rack"
ENTRY = "shell_front_door_"
OBS = ("access", "inspected", "delivered", "secured", "returned", "restored", "disturbed", "complete")
PREFIX = "@s03.mail_"


def prepare(data, episode):
    """Cross the two tray locations and stack orders before the ordinary settle."""
    flat = math.sqrt(0.5)
    for i, body in enumerate((KEY, SPARE)):
        x = (5.352, 5.398)[i ^ (episode % 2)]
        data.joint(body + "_free").qpos[:] = [x, 1.570, 1.1092, flat, flat, 0, 0]
    # Both sheets above the support. In the standard room the bill falls under the box.
    covered = (episode // 2) % 2
    data.joint(BILL + "_free").qpos[2] = 0.87525 if covered else 0.87114
    data.joint(NOTICE + "_free").qpos[2] = 0.87120 if covered else 0.87525
    # Free one bay of the two-letter rack. Preserve the displaced envelope on the bench.
    data.joint("mail_letter_2_body_free").qpos[:] = [7.841, 1.748, 0.454, flat, flat, 0, 0]


def _camera(b, camera):
    if "mj_camera" in camera:
        ci = b.model.camera(camera["mj_camera"]).id
        return (
            b.data.cam_xpos[ci],
            b.data.cam_xmat[ci].reshape(3, 3),
            b.model.cam_fovy[ci],
            int(b.model.cam_bodyid[ci]),
        )
    pos = np.asarray(camera["pos"], float)
    back = pos - np.asarray(camera["look_at"], float)
    back /= np.linalg.norm(back)
    right = np.cross([0.0, 0.0, 1.0], back)
    if np.linalg.norm(right) < 1e-8:
        right = np.cross([1.0, 0.0, 0.0], back)
    right /= np.linalg.norm(right)
    return pos, np.column_stack((right, np.cross(back, right), back)), camera.get("fovy", 60.0), -1


def _installed_rgb(b, camera, size):
    """Accept only the physical owner's advertised colour sensor and its actual raster."""
    from roboaide.harness.observe import SIZES

    if not getattr(b.robot, "ROBOT_CAMERAS_ONLY", False) or set(camera) != {"mj_camera", "mount"}:
        return False
    for name, sensor in b.robot.cameras().items():
        if sensor == camera["mj_camera"]:
            ci = b.model.camera(sensor).id
            host = int(b.model.cam_bodyid[ci])
            return (
                host in b.robot_bodies
                and camera["mount"] == b.model.body(host).name
                and tuple(size) == b.robot.colour_size(name, SIZES["camera"])
            )
    return False


def _bow_patch(b, camera, size):
    """Opportunity only. Five rays through the bow; no assumption that text is face-up."""
    eye, R, fovy, exclude = _camera(b, camera)
    w, h = size
    f = h / (2 * math.tan(math.radians(fovy) / 2))
    k = b.data.body(KEY)
    points = []
    hit = np.zeros(1, np.int32)
    for x, z in ((0.0, 0.0), (-0.008, 0.0), (0.008, 0.0), (0.0, -0.006), (0.0, 0.006)):
        goal = k.xpos + k.xmat.reshape(3, 3) @ [x, 0.0, z - 0.02175]
        ray = goal - eye
        u, v, depth = ray @ R
        if depth >= -0.01:
            return False
        pixel = np.array([w / 2 - f * u / depth, h / 2 + f * v / depth])
        if not (2 <= pixel[0] < w - 2 and 2 <= pixel[1] < h - 2):
            return False
        dist = mujoco.mj_ray(b.model, b.data, eye, ray / np.linalg.norm(ray), None, 1, exclude, hit)
        if dist <= 0 or b.model.geom_bodyid[hit[0]] != b.model.body(KEY).id:
            return False
        points.append(pixel)
    # Reject nearly edge-on projections even if both spans are long.
    axes = np.stack((points[2] - points[1], points[4] - points[3]))
    return bool(np.linalg.svd(axes, compute_uv=False)[-1] >= 5)


def _header_patch(b, camera, size, covered):
    """Look for a resolved *front heading*, not just the sheet centre.

    For the two fixed front meshes the U direction is sheet X, V is Y.
    A geometric opportunity cannot establish delivered colour, text or acuity.
    """
    eye, R, fovy, exclude = _camera(b, camera)
    w, h = size
    f = h / (2 * math.tan(math.radians(fovy) / 2))
    page = BILL if covered else NOTICE
    sheet = b.data.body(page)
    axes = sheet.xmat.reshape(3, 3)
    if axes[:, 2] @ (eye - sheet.xpos) <= 0:
        return False
    hit = np.zeros(1, np.int32)
    pixels = []
    for y in (0.035, 0.039, 0.043):
        for x in (-0.060, 0.0, 0.060):
            goal = sheet.xpos + axes @ [x, y, 0.002]
            delta = goal - eye
            u, v, z = delta @ R
            if z >= -0.01:
                return False
            pixel = np.array([w / 2 - f * u / z, h / 2 + f * v / z])
            if not (2 <= pixel[0] < w - 2 and 2 <= pixel[1] < h - 2):
                return False
            dist = mujoco.mj_ray(b.model, b.data, eye, delta / np.linalg.norm(delta), None, 1, exclude, hit)
            if dist <= 0 or b.model.geom_bodyid[hit[0]] != b.model.body(page).id:
                return False
            pixels.append(pixel)
    # Reject a slit, near-collinear projection or single unresolved scanline.
    spans = np.stack((pixels[5] - pixels[3], pixels[7] - pixels[1]))
    return bool(np.linalg.norm(spans[0]) >= 24 and np.linalg.svd(spans, compute_uv=False)[-1] >= 3)


def exposed(b, camera, size, covered):
    """A usable central patch and a shoulder must be exposed together.

    Both letters are centered in the box. The short notice (over a broad bill)
    leaves the bill visible at its sides. Either shoulder may qualify on an installed RGB view.
    Test the actual first collider on each ray. A centered point alone would let
    a narrow slit, an intervening tool or the wrong sheet pass.
    """
    if not _installed_rgb(b, camera, size):
        return False
    eye, R, fovy, exclude = _camera(b, camera)
    w, h = size
    f = h / (2 * math.tan(math.radians(fovy) / 2))
    cx = w / 2 - max(size) * camera.get("shift_x", 0)
    cy = h / 2 + max(size) * camera.get("shift_y", 0)
    hit = np.zeros(1, np.int32)
    box = b.data.body(BOX).xpos

    def visible(x, y, name):
        direction = box + [0.065 + x, y, 0.027] - eye
        u, v, z = direction @ R
        if z >= -0.01:
            return None
        pixel = np.array([cx - f * u / z, cy + f * v / z])
        if not (2 <= pixel[0] < w - 2 and 2 <= pixel[1] < h - 2):
            return None
        dist = mujoco.mj_ray(b.model, b.data, eye, direction / np.linalg.norm(direction), None, 1, exclude, hit)
        if dist > 0 and b.model.geom_bodyid[hit[0]] == b.model.body(name).id:
            return pixel
        return None

    target = BILL if covered else NOTICE
    for dx in (-0.020, 0.0, 0.020):
        center = visible(dx, 0.0, target)
        if center is None:
            continue
        for sign in (-1, 1):
            shoulder = visible(dx, sign * 0.099, BILL)
            middle = visible(dx, sign * 0.050, target)
            # Reject sub-resolution and edge-on samples. Require a 2-D patch.
            if middle is None or shoulder is None or np.linalg.norm(center - shoulder) < 12:
                continue
            edge = visible(dx + (0.015 if dx <= 0 else -0.015), 0.0, target)
            if edge is not None and np.linalg.norm(edge - center) >= 2:
                return True
    return False


def _supported(b, table, obj, surface):
    """Signed vertical reaction on the payload, including sleeping supports."""
    i = b.model.body(obj).id
    j = b.model.body(surface).id
    hit = np.flatnonzero((table.body == i).any(1) & (table.body == j).any(1))
    weight = b.model.body_mass[i] * -b.model.opt.gravity[2]
    z = sum((-1 if table.body[r, 0] == i else 1) * (table.frame[r, 2::3] @ table.force(r)[:3]) for r in hit)
    return z >= 0.8 * weight and np.linalg.norm(b.data.body(obj).cvel[3:]) < 0.025


def _in_pocket(d):
    """Notice center between pocket side walls and below the rim, in rack coordinates."""
    rack = d.body(RACK)
    x, y, z = rack.xmat.reshape(3, 3).T @ (d.body(NOTICE).xipos - rack.xpos)
    # rack_mail_keys/object.json, rack_c0..4. Reject a sheet balanced on the lip.
    return abs(x) < 0.186 and 0.012 < y < 0.060 and 0.128 < z < 0.240


def _touch(table, actor, items):
    return table.active[table.rows_between(actor, items)].any()


class ParcelAudit:
    """All history is checkpointed via the backend's scene_parts table."""

    def __init__(self, b):
        d = b.data
        self.covered = bool(d.body(BILL).xpos[2] > d.body(NOTICE).xpos[2])
        self.protected = [BILL, SPARE, TRAY, "mail_letter_1_body", "mail_letter_2_body", "foyer_keys_keys"]
        if self.covered:
            self.protected.append(NOTICE)
        self.ids = np.array([b.model.body(n).id for n in self.protected])
        self.positions = d.xpos[self.ids].copy()
        self.orientations = d.xquat[self.ids].copy()
        self.notice = d.body(NOTICE).xpos.copy()
        self.actors = np.zeros(b.model.nbody, bool)
        self.actors[list(b.robot_bodies | b.human)] = True
        self.protected_owners = {b.owner(int(i)) for i in self.ids}
        self.paper = np.zeros_like(self.actors)
        for name in (BILL, NOTICE, "mail_letter_1_body", "mail_letter_2_body"):
            self.paper[b.model.body(name).id] = True
        self.release = self.paper.copy()
        self.release[self.ids] = True
        self.release[[b.model.body(n).id for n in (KEY, TRAY, RACK)]] = True
        for i in range(b.model.nbody):
            if b.model.body(i).name.startswith((ENTRY, "mailbox_wall_lockable_")):
                self.release[i] = True
        self.entered = self.unlocked = self.inserted = self.opened = False
        self.key_exposed = False
        self.key_mask = np.zeros_like(self.actors)
        self.key_mask[b.model.body(KEY).id] = True
        self.count = 0
        self.flags = dict.fromkeys(OBS, False)
        mail = b.sim.behaviors["mailbox_mail"].s["where"]
        if any(mail[k] != "inside" for k in ("mail_parcel_notice", "mail_water_bill")):
            raise ValueError("Both letters must be in the box after settling")

    def record_view(self, b, camera, size):
        if not _installed_rgb(b, camera, size):
            return
        if not self.key_exposed and not self.flags["disturbed"]:
            self.key_exposed = _bow_patch(b, camera, size)
        if (
            self.key_exposed
            and self.flags["access"]
            and b.sim.behaviors["mailbox"].s["door_open"]
            and not self.flags["disturbed"]
        ):
            if exposed(b, camera, size, self.covered) and _header_patch(b, camera, size, self.covered):
                self.flags["inspected"] = True

    def _unauthorized(self, b, table):
        # The resident forbids touching mail before the view. Otherwise a brush
        # alone is harmless. Grasping protected belongings is never authorized.
        if not self.key_exposed and (_touch(table, self.actors, self.key_mask) or self.inserted):
            return True
        if not self.flags["inspected"] and _touch(table, self.actors, self.paper):
            return True
        return not self.protected_owners.isdisjoint(b.robot_state()["holding"])

    def update(self, b):
        d = b.data
        f = self.flags
        lock = b.sim.behaviors["mailbox"].s
        where = b.sim.behaviors["mailbox_mail"].s["where"]
        self.entered |= bool(b.sim.behaviors["front_door"].s["open"])
        self.inserted |= bool(lock["inserted"])
        self.unlocked |= self.inserted and lock["unlock_count"] > 0
        self.opened |= self.unlocked and lock["door_open"]
        f["access"] = self.entered and self.opened
        # A return cannot erase an unauthorized lift. Allow sub-centimetre settling.
        drift = d.xpos[self.ids] - self.positions
        dot = (d.xquat[self.ids] * self.orientations).sum(1)
        if (
            (drift * drift).sum(1).max() > 0.005**2
            or (abs(dot) < 0.998).any()
            or where["mail_water_bill"] != "inside"
            or lock["wrong_key_tries"]
        ):
            f["disturbed"] = True
        table = contacts.table(b.model, d)
        if self._unauthorized(b, table):
            f["disturbed"] = True
        if not f["inspected"] and np.linalg.norm(d.body(NOTICE).xpos - self.notice) > 0.005:
            f["disturbed"] = True
        restored = (
            abs(d.joint(ENTRY + "door").qpos[0]) < math.radians(3)
            and abs(d.joint(ENTRY + "latch").qpos[0]) < 0.001
            and abs(d.joint(ENTRY + "lever").qpos[0]) < 0.01
        )
        f["restored"] = bool(self.entered and restored)
        f["secured"] = bool(
            self.opened
            and lock["locked"]
            and lock["lock_count"]
            and abs(lock["door_deg"]) < 3
            and not lock["inserted"]
            and not d.eq_active[b.model.equality("mailbox_wall_lockable_hold_mailbox").id]
        )
        f["returned"] = bool(self.inserted and _supported(b, table, KEY, TRAY) and _supported(b, table, SPARE, TRAY))
        if not f["inspected"]:
            return
        if self.covered:
            ok = (
                where["mail_parcel_notice"] == "inside"
                and _supported(b, table, BILL, NOTICE)
                and _supported(b, table, NOTICE, BOX)
            )
        else:
            ok = (
                where["mail_parcel_notice"] != "inside"
                and _in_pocket(d)
                and _supported(b, table, NOTICE, RACK)
                and _supported(b, table, BILL, BOX)
            )
        f["delivered"] = bool(ok)
        ready = all(f[k] for k in ("access", "inspected", "delivered", "secured", "returned", "restored"))
        self._hold(b, table, ready and not f["disturbed"])

    def _hold(self, b, table, ready):
        # Signed load alone could accept an object a gripper still steadies.
        if (
            ready
            and not _touch(table, self.actors, self.release)
            and not b.robot_state()["holding"]
            and not b.data.xfrc_applied[self.release].any()
        ):
            self.count += 1
        else:
            self.count = 0
        self.flags["complete"] = self.count * b.dt >= 0.5

    def observables(self):
        return {PREFIX + k: bool(v) for k, v in self.flags.items()}

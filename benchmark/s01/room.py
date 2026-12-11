"""The S01 care-home single room: 3.8 x 5.4 m, window in the south wall, entry door in the north wall, an entrance hall at the
north end, and the bathroom outside the west wall behind a 1.2 m opening (y 1.40 ... 2.60).

What is in the room is the table benchmark/s01/data/layout.json: every object with its pose, its mass and whether it is fixed, the
cameras, and the pieces of model text that tie things together (the welds of hanging things, contact exclusions, the couplings of
the devices), in the order they enter the model. build() adds the rows one by one. A row with "when" belongs only to the openings
it names: the resident's state, the folded walker, the worn cannula, the television on, the lite room. A few rows are steps done by
code (STEPS): the bed with mattress and pillow, the quilts, the armchair cushions, the stains, the folding walker's lock pairs.

Also here: the resident's opening postures with the bed and the wheelchair that go with them, the opening values of the devices'
joints, and the worn nasal cannula of the semi-reclined opening.

Data read at run time, in benchmark/s01/data/:
    layout.json        the contents of the room (above)
    room_state.json    one key per posture (lying, semi, edge, armchair, wheelchair): {joint: [qpos0 at settling time, settled qpos]}
    selfcollide.json   which parts of one object do not collide with each other (roboaide/physics/selfcollide.py)"""
import json
import os
import re
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation
from scipy.spatial.transform import Rotation as R

from benchmark.s01.devices import specs
from roboaide import paths
from roboaide.physics import selfcollide as SC
from roboaide.physics.asset import Asset

# Room dimensions of S01 (metres).
# x east-west, y north-south (5.4 long), window in the south wall, entry door in the north wall. The bedroom is 3.8 m wide
# (x -1.8 ... 2.0); the northern 1.4 m is the entrance hall; the bathroom lies outside the west wall.

X = (-1.8, 2.0)
Y = (-2.7, 2.7)
H = 2.6
TW = 0.2                      # outer wall thickness
WIN = dict(x=(-0.9, 0.9), z=(0.9, 2.2))                 # window in the south wall
DOOR = dict(x=(0.6, 1.6), h=2.1)                        # entry door in the north wall, hinge on the east side (x=1.6), opens inward
BATH2 = dict(x=(-5.5, -2.0), y=(-0.3, 2.7), h=2.40)   # clear space of the bathroom, outside the west wall; ceiling 2.40 m
BATH2_DOOR = dict(y=(1.40, 2.60), h=2.1)            # bathroom door in the west wall, 1.2 m sliding door, the leaf slides south inside the bathroom


HDRI_DIR = os.path.join(paths.LIBRARY, "polyhaven", "hdris")


class Scene:
    """What MuJoCo and Blender each need of a room, collected row by row."""

    def __init__(self, meta_equality=False):
        self.meta_equality = meta_equality
        self.task_objects = TASK_OBJECTS + FX_TASK_OBJECTS
        self.world, self.mesh, self.contact, self.looks, self.used = "", "", "", [], {}
        self._seen = set()
        self.equality = ""
        self.actuator = ""
        self.info = {}

    @property
    def equality(self):
        return self._equality

    @equality.setter
    def equality(self, value):
        """Scene.put already adds an object's own equalities from its meta; when other code (the resident library, test benches) appends
        the same text again with +=, the elements already present are dropped one by one so that duplicate names do not break
        compilation."""
        old = getattr(self, "_equality", "")
        if old and value.startswith(old):
            add = value[len(old):]
            parts = re.findall(r"<[a-z]+\b[^<>]*/>", add)
            if parts and "".join(parts) == re.sub(r">\s+<", "><", add.strip()):
                value = old + "".join(p for p in parts if p not in old)
        self._equality = value

    def settled_poses(self):
        """The settled poses of this state's free bodies, {root body name: pose}; empty when room_state.json has none for it."""
        if not hasattr(self, "_settled"):
            d = settled(getattr(self, "state", "lying"))
            self._settled = {k[:-5]: q for k, (init, q) in d.items() if k.endswith("_free") and len(q) == 7}
        return self._settled

    def put(self, a, xy=(0, 0), yaw=0.0, z=0.0, fixed=True, mass=None, prefix=None, raw=False, pose=None, collide=True):
        """Place an object: a is its name or an Asset, prefix the name of this instance (the object's name when left out).
        raw=True places by the asset's own origin, otherwise its bounding box rests on z. pose=[x, y, z, qw, qx, qy, qz] gives the
        root body's pose directly (things laid down, e.g. scissors lying flat). collide=False: its collision shapes touch nothing.
        Returns the top height."""
        rp = None
        n0 = len(self.world)
        if isinstance(a, str):
            a = Asset(a)
        roots = [k for k, b in a.meta["bodies"].items() if not b["parent"]]
        if mass is not None and len(roots) > 1 and self.meta_equality:      # only in the whole room (s01.build); test benches unchanged
            # Objects with several root bodies (loose lids, stand-ins of screw caps): the body masses in the description are checked against
            # the real objects and include the stand-in cap; scaling to the scene's total mass would scale lid, stand-in and bottle
            # together, so these objects always use the meta masses
            mass = None
        if pose is not None:
            rp = {(prefix or a.name) + "_" + roots[0]: list(pose)}
            if len(roots) > 1:                                 # loose lids (several root bodies): the other roots follow with their pose relative to the first root in the asset
                T0 = np.eye(4)
                T0[:3, :3] = R.from_quat(pose[3:7], scalar_first=True).as_matrix()
                T0[:3, 3] = pose[:3]
                Tr = T0 @ np.linalg.inv(np.array(a.meta["bodies"][roots[0]]["T_world"]))
                for k in roots[1:]:
                    Tk = Tr @ np.array(a.meta["bodies"][k]["T_world"])
                    rp[(prefix or a.name) + "_" + k] = [*Tk[:3, 3], *R.from_matrix(Tk[:3, :3]).as_quat(scalar_first=True)]
        if getattr(self, "lite", False) and not fixed:
            nm = prefix or (a if isinstance(a, str) else a.name)
            if not nm.startswith(self.task_objects):
                fixed = True                                   # lite mode: only things the tasks use stay movable
                rp = self.settled_poses() or rp                # fixed at the settled pose of the full mode, so it matches the things that still move
        if raw:
            frag = a.body_xml(pos=(xy[0], xy[1], z), yaw=yaw, fixed=fixed, prefix=prefix, mass=mass, root_pose=rp)
        else:
            frag = a.placed(xy, yaw=yaw, z=z, fixed=fixed, mass=mass, prefix=prefix, root_pose=rp)
        self.world += frag
        if a.name not in self._seen:
            self.mesh += a.asset_xml
            self._seen.add(a.name)
        self.used[prefix or a.name] = a
        self.info[prefix or a.name] = dict(asset=a.name, mass=mass, fixed=fixed, z=float(z), xy=[float(xy[0]), float(xy[1])])
        self.contact += a.contact_xml()
        eq = a.meta.get("equality")
        if eq and self.meta_equality and not re.search(r"\{(?!P\})[A-Z]+\}", eq):
            # An object's own equalities (bed rail parallelogram, welds of slip-on and snap lids, the pedal bin and nail clipper
            # linkages, wheelchair folding, ...) enter the scene with it. Those with placeholders other than {P} (the cannula's {M},
            # {A}) need scene-specific substitution and are still added by the code that places them. Added only when meta_equality
            # is true (s01.build sets it); test benches build their own Scene() and add meta equalities by hand, so it is off by
            # default to avoid duplicate names
            self.equality += eq.replace("{P}", (prefix or a.name) + "_")
        # Parts of the same object collide by default, except the pairs computed per object in benchmark/s01/data/selfcollide.json;
        # parent-child parts that must block each other (lid on box, battery door on base) get explicit pairs. The rules and the
        # generation are in roboaide/physics/selfcollide.py
        self.contact += SC.contact_xml(a, prefix or a.name, fixed=fixed, body_xml=frag)
        self.looks.extend(a.look_assets())
        from .devices import soft as s01_soft
        s01_soft.after_put(self, a, prefix)              # wheelchair cushion / pillow -> spring columns
        if not collide:                                  # a look only: its collision shapes touch nothing
            self.world = self.world[:n0] + self.world[n0:].replace('group="3"', 'group="3" contype="0" conaffinity="0"')
        return z + float(a.bounds[1][2] - a.bounds[0][2])

    def camera(self, name, pos, target, fovy=60):
        """A named camera at pos that looks at target."""
        self.world += (f'<body name="camera_target_{name}" pos="{target[0]} {target[1]} {target[2]}"/>'
                       f'<camera name="{name}" pos="{pos[0]} {pos[1]} {pos[2]}" mode="targetbody" target="camera_target_{name}" fovy="{fovy}"/>')

    def add(self, row):
        """Add one row of the layout table: an object, a camera, a piece of model text, or a step done by code (STEPS)."""
        if "object" in row:
            self.put(row["object"], tuple(row.get("xy", (0.0, 0.0))), row.get("yaw", 0.0), row.get("z", 0.0), row.get("fixed", True), row.get("mass"),
                     row.get("name"), row.get("raw", False), row.get("pose"), row.get("collide", True))
        elif "camera" in row:
            self.camera(row["camera"], row["pos"], row["target"], row["fovy"])
        elif "xml" in row:
            setattr(self, row["into"], getattr(self, row["into"]) + row["xml"])
        else:
            STEPS[row["step"]](self)


# Nursing bed (a low-entry bed modelled on the Burmeier Dali low entry): the lift joint bed_height has range [-0.15, 0.25], deck
# height = BED_DECK0 + height. The whole room uses the low position, and every state (lying, semi-reclined, bed edge, armchair,
# wheelchair) uses the same bed height. The height is chosen so that the seat on the bed edge (the compressed mattress top under the
# pelvis) is 0.436 m, the resident's lower-leg length, with both feet flat on the floor (walk-to-window needs this height).
# Seat height = deck + mattress thickness. The mattress is the plain tier (spring columns on the bed sections, s01_soft.add_mount_proxies).
# Everything on the bed (mattress, quilt, pillow, handset, the resident in bed) is placed from this height; the constants below are
# the only source, everything else is computed from them, never hard-coded.
# Opening bed height (lift joint value). Measured sitting on the bed edge in a small scene (dynamic resident released for 3 s,
# mattress top under the pelvis minus the penetration, weighted by support force): height -0.1006 gives a seat of 0.4361 m
# (penetration 0.1-0.3 mm); -0.100 -> deck 0.280 m, seat about 0.437 m. Above the tilt interlock -0.125.
BED_HEIGHT = -0.100
BED_DECK0 = 0.38        # deck height at height = 0 (measured)
BED_TOP_ABOVE_DECK = 0.157      # empty bed, sections flat: mattress top above the deck (measured 0.1569 mid-bed, 0.1565 at the edge)
BED_TOP = BED_DECK0 + BED_TOP_ABOVE_DECK + BED_HEIGHT     # height of the mattress surface (empty bed, sections flat)
BED_TILT_MIN_HEIGHT = -0.125     # tilt interlock: below this height a ±12° tilt of the four deck sections hits the floor; tilting only at height >= this
BED_X_SHIFT = -0.0315            # the low bed's smaller casters move the bbox x upper bound to 1.168 (from 1.231); Scene.put places by bbox centre, so this keeps
BED_Y = -0.5           # the bed's centre line; the head end is against the west wall
# The ceiling lamps: the main lamp on the bedroom's centre line, two identical 12 W lamps over the 3.8 m entry (one alone would leave
# its west end at about 25 lx).
LAMPS = [(0.1, -0.9), (0.6, 2.0), (-1.0, 2.0)]


QUILT_CONTYPE_RIGID = 4      # the shaped quilt of the plain tier: does not collide with the resident (see where the quilt is placed)
# Collision depth of the shell (soft-contact audit): Asset makes each shell triangle a 4 mm prism, and with the shell's soft contact
# (solref 0.01) a 0.5 kg book dropped from 0.3 m (2.4 m/s) sinks 5-10 mm on impact: 18/20 such drops went more than the 4 mm through
# the shell (median 34 mm, up to 168 mm). Each prism's inner face is moved QUILT_SHELL_DOWN_M further in (QuiltShellAsset), so it is
# 24 mm deep: 0/20 through (deepest 22 mm). The outer faces, the look and the rest heights of things on the quilt are unchanged.
# Everything inside or under the shell is excluded from it (bed, pillow, spring columns) or does not touch it (the resident).
QUILT_SHELL_DOWN_M = 0.020
# Shell friction for outside things (the audit's proposal): sliding 0.8 (holds up to 38.7 deg) and a rolling lever of 1 cm with condim 6,
# the sink-in resistance of a soft quilt (Crr about 0.25 for a 4 cm mug). Real fabric on fabric or ceramic is 0.5-0.6; the extra stands
# in for the cloth's give that a rigid shell lacks. Measured: a mug set on parts up to 30 deg stays (as before); on the flanks steeper than
# about 35 deg it still slides off (6/12 drops, 7/12 before).
QUILT_SHELL_FRICTION = 0.8
QUILT_SHELL_ROLL_M = 0.01


class QuiltShellAsset(Asset):
    """The shaped quilt asset with deeper collision pieces. The shell is a closed surface (the quilt's top, bottom and hem, about 30 mm
    apart) and Asset makes each triangle a prism +-2 mm about it. Here each prism keeps its outer face (the surface things rest on and
    the look) and its inner face moves QUILT_SHELL_DOWN_M further in, along the triangle's inward normal: under the top it reaches down
    into the quilt's thickness, under the hem sideways. Same mesh names, piece count and geoms as Asset; only the pieces' vertices differ."""

    @property
    def asset_xml(self):
        shells = {k: b.pop("collision_shell") for k, b in self.meta["bodies"].items() if b.get("collision_shell")}
        try:
            parts = [Asset.asset_xml.fget(self)]
        finally:
            for k, shell in shells.items():
                self.meta["bodies"][k]["collision_shell"] = shell
        for name, shell in shells.items():
            tri = np.asarray(shell["vertices"], dtype=float)[np.asarray(shell["triangles"], dtype=int)]
            normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            normals /= np.linalg.norm(normals, axis=1)[:, None]
            # consistently wound closed surface: the sign of the enclosed volume says whether the normals point out
            normals *= np.sign(np.einsum("ij,ij->", tri[:, 0], normals)) or 1.0
            half = shell["thickness_m"] / 2.
            outer = tri + (half * normals)[:, None]
            inner = tri - ((half + QUILT_SHELL_DOWN_M) * normals)[:, None]
            for i, prism in enumerate(np.concatenate((inner, outer), axis=1)):
                vertices = " ".join(f"{v:.7f}" for v in prism.ravel())
                parts.append(f'<mesh name="{self.name}_{name}_shell{i}" vertex="{vertices}" maxhullvert="6"/>')
        return "".join(parts)


def place_bed(S):
    """Nursing bed, mattress and pillow, shared by the whole room (furniture) and the resident's small scene
    (roboaide.resident.body.bench_scene): bed height, bed offset (BED_X_SHIFT), the lift frame moved down to the opening height with
    its ref set, the section holds and the semi-recline pillow are all here and nowhere else.
    Mattress: the plain tier (spring columns on the bed sections, s01_soft.add_mount_proxies). S.state must be set."""
    n0 = len(S.world)
    S.put("bed", (BED_XY[0] + BED_X_SHIFT, BED_XY[1]), yaw=0, prefix="bed")            # height-adjustable, adjustable backrest and knee, four side rails that fold down
    # Opening bed height BED_HEIGHT: move the lift frame body along the lift axis to this height and set the joint's reference value
    # (ref, i.e. qpos0) to it, so the joint value keeps its meaning (deck = BED_DECK0 + height), the model's initial configuration and
    # mj_resetData both give the low bed, and the placement rays measure the low bed
    bed = S.world[n0:]
    i = bed.index('<body name="bed_Lift_frame"')
    j = bed.index(">", i)
    head = bed[i:j]
    xyz = [float(v) for v in re.search(r'pos="([^"]+)"', head).group(1).split()]
    jt = bed.index('<joint name="bed_height"', j)
    jend = bed.index("/>", jt)
    jhead = bed[jt:jend]
    axis = np.array([float(v) for v in re.search(r'axis="([^"]+)"', jhead).group(1).split()])
    quat = [float(v) for v in re.search(r'quat="([^"]+)"', head).group(1).split()]
    ax_parent = R.from_quat(quat, scalar_first=True).apply(axis)          # lift axis direction in the parent body (Base)
    new = np.array(xyz) + ax_parent * BED_HEIGHT
    head2 = head.replace(re.search(r'pos="[^"]+"', head).group(0), f'pos="{new[0]:.5f} {new[1]:.5f} {new[2]:.5f}"')
    jhead2 = jhead + f' ref="{BED_HEIGHT}"'
    bed = bed[:i] + head2 + bed[j:jt] + jhead2 + bed[jend:]
    S.world = S.world[:n0] + bed
    # lift: the two actuators combined into one position actuator (bed_height_hold, kp 2e6, kv 4e4, force ±2800 N after the
    # LA 24; see drives.height in the meta)
    S.actuator += S.used["bed"].meta["drives"]["height"]["actuator_xml"].replace("{P}", "bed_")
    S.actuator += bed_hold_xml("bed")              # position holds of backrest, knee, calf board, overall tilt and rails (BED_HOLDS, shared with the tests)
    from .devices import soft as s01_soft
    s01_soft.add_mount_proxies(S, S.state, ["mattress"])
    if S.state == "semi":
        # The semi-recline pillow is a free top-level body lying on the backrest's spring surface and
        # follows the bed by contact and friction, so lowering the backrest with the resident no longer jams it against the headboard.
        S.put("pillow", (X[0] + 0.04 + 0.33, BED_Y), z=BED_TOP + 0.004, fixed=False, mass=0.6, prefix="pillow")
        s01_soft.move_semi_pillow(S, SEMI_DEG)
    else:
        S.put("pillow_dented" if S.state == "lying" else "pillow", (X[0] + 0.04 + 0.33, BED_Y),
              z=BED_TOP + 0.004, fixed=False, mass=0.6, prefix="pillow")


def place_quilts(S):
    """The shaped quilt of the opening state, and the other two shapes hidden and without collision (the renderer switches between
    them by stage: quilt_for and look["hidden"]). S.state must be set, the bed and the pillow placed."""
    B = Asset
    quilt_name = STATES[S.state][1]
    nq = len(S.world)
    S.put(QuiltShellAsset(quilt_name), z=BED_HEIGHT, raw=True, prefix="quilt")      # the quilt is shaped for the bed at height = 0: the whole quilt goes down with the bed by BED_HEIGHT
    # The shaped quilt of the plain tier exerts no force on the resident. It is a rigid shell fixed in the world (1400 convex pieces
    # 4 mm thick), not a 2 kg quilt: the resident's body has weight and moves, and the shell would clamp him between quilt and mattress
    # (lying flat, 1.1-1.2 kN between spine and shell; trapped fingers diverge within a few steps). So the shell only takes outside
    # things (small items on the quilt, the robot's hand); the resident's collision geoms have contype 0 / 8 and conaffinity 1 / 9,
    # the shell contype 4 and conaffinity 1: no contact with the resident either way, normal contact with ordinary objects (1, 1).
    # Known simplification: the resident moving under the quilt passes through its look (a flex quilt exists only in the offline tools).
    S.world = S.world[:nq] + S.world[nq:].replace('group="3" ', f'group="3" contype="{QUILT_CONTYPE_RIGID}" conaffinity="1" ')
    def _shell_contact(g):                      # the shell's own friction (QUILT_SHELL_FRICTION, QUILT_SHELL_ROLL_M)
        roll = f'{QUILT_SHELL_ROLL_M:g}" condim="6' if QUILT_SHELL_ROLL_M else g.group(3)
        return f'{g.group(1)} friction="{QUILT_SHELL_FRICTION:g} {g.group(2)} {roll}"'
    S.world = S.world[:nq] + re.sub(r'(<geom name="quilt_quilt_shell\d+"[^>]*?) friction="[^ "]+ ([^ "]+) ([^ "]+)"', _shell_contact, S.world[nq:])
    # The shaped quilt's contact surface is for outside objects. The bed and pillow below are already baked into its shape.
    for asset in ("bed", "pillow"):
        for body in S.used[asset].meta["bodies"]:
            S.contact += f'<exclude body1="quilt_quilt" body2="{asset}_{body}"/>'
    from .devices import soft as s01_soft
    S.contact += s01_soft.quilt_excludes(S)       # spring columns (mattress, pillow) are separate bodies: exclude them from the quilt shell too
    # the other two quilts are placed too, hidden and without collision by default: the renderer switches between them by stage
    # (see quilt_for and look["hidden"])
    for q in sorted({v[1] for v in STATES.values()} - {quilt_name}):
        alternate = B(q)
        alternate.meta["bodies"]["quilt"].pop("prims", None)
        alternate.meta["bodies"]["quilt"].pop("collision_shell", None)
        S.put(alternate, z=BED_HEIGHT, raw=True, prefix="alt" + q)


def _published_opening(resident, state):
    """The resident in the published settled opening of `state` (joints.apply_opening; a missing or mismatching file is an
    error), pose frozen."""
    from roboaide.resident import joints as _j2
    _j2.apply_opening(resident, state)
    resident.freeze()


def pose_lying(resident):
    """Lying on his back in bed, head on the pillow at the west end (published opening lying)."""
    _published_opening(resident, "lying")
SEMI_DEG = 45.0
def pose_semi(resident):
    """Semi-reclined: backrest raised to 45 degrees, upper body against it, legs flat (published opening semi)."""
    _published_opening(resident, "semi")


def pose_edge(resident):
    """Sitting on the bed edge (north side, facing the room), both feet on the floor, ready to stand up (published opening edge)."""
    _published_opening(resident, "edge")
WALKER_FOLDED_PARK_EAST_M = 0.015
# The full-function wheelchair wheelchair (outer size 0.68 x 1.08 m, asset origin on the frame's centre line, 0.13 m ahead of
# the rear axle). Parked position (when he is not in it): in the free space of the entry's south half between the bathroom doorway
# and the entry door, facing west with the push handles east (towards the open room, so the robot can stand behind the handles
# without squeezing into the passage in front of the doorway).
#   Care homes keep unused wheelchairs near the door with the brakes on, clear of the care positions on both sides of the bed (the
#   robot works at the bedside table on the south side and on the north side) and of the only north-south passage at the foot of
#   the bed; going out and to the bathroom both start here. Far from walls, doorway and curtains (>= 0.7 m); 0.76 m of passage is
#   left west to the doorway (for the walker and for the robot going to the bathroom). The hands' return stroke when someone pushes
#   the wheels himself reaches walls and curtains, so the park is at least 0.25 m from them.
# Clear of S04's hinged bathroom door: 0.23 m further east than -0.45, so the chair's right footplate is out of the door
# leaf's sweep with the lever margin (hinge -1.80, 2.60, leaf 1.144 m + 0.05 m, 0-92 deg; the footplate was 1.045 m from the hinge)
WHEELCHAIR_XY, WHEELCHAIR_YAW = (-0.22, 1.62), -90.0
# Wheelchair state: in the free space between window and bed, between the bedside table and the overbed table, facing east (the TV
# in view); 0.55 m from the curtains, 0.17 m from the bed, about 0.9 m of free space ahead (east), then north into the passage at
# the foot of the bed, so the occupant can wheel out unaided.
WHEELCHAIR_SEATED = ((-0.05, -1.55), 90.0)


def wheelchair_at(state):
    """The wheelchair's (x, y) and heading (degrees) in this state."""
    return WHEELCHAIR_SEATED if state == "wheelchair" else (WHEELCHAIR_XY, WHEELCHAIR_YAW)


# Position holds of the nursing bed sections (shared by the scene and the tests): [(joint, kp, kv, force limit N·m or N (None =
# unlimited))]
#   Backrest, knee, calf board: kp 8e4, kv 3000. A real nursing bed's actuators are self-locking spindles, so the boards should not
#     sink under a person; with kp 8000 a 70 kg person semi-reclined sank the backrest by 18.6 mrad (about 1.1°), the backrest angle
#     differed between empty / loaded / small scene / whole room and the openings did not match (the head drifted 22 mm in 10 s in
#     the whole room). Now 1.9 mrad.
#   Force limits: actuators at the top LINAK LA24 rating of 3500 N, with estimated lever arms (backrest 0.15 m, knee / calf board
#     0.10 m) -> 525 / 350 / 350 N·m. A 70 kg person semi-reclined at rest needs backrest 147, knee 22, calf board 62 N·m, raising the
#     backrest (0.05 rad/s) at most 187 N·m, all far below the limits; without a limit the force grows without bound when something
#     is caught (lowering from semi-recline, the pillow against the headboard drove the backrest actuator to 8900 N·m).
#   Overall tilt: with kp 8000, 90 kg sitting at the foot end tilted it 4.7°; it is 1e5 N·m/rad, kv 3000.
BED_SECTION_KP, BED_SECTION_KV = 8.0e4, 3000.0
BED_SECTION_LIMIT_NM = {"backrest": 525.0, "knee": 350.0, "calf": 350.0}
BED_HOLDS = [(["backrest", "knee", "calf"], BED_SECTION_KP, BED_SECTION_KV, BED_SECTION_LIMIT_NM),
             (["tilt"], 1.0e5, 3000.0, None),
             ([f"rail_{i}" for i in range(1, 5)] + [f"rail_{i}_panel" for i in range(1, 5)], 300.0, 12.0, None)]


def bed_hold_xml(prefix="bed", holds=None):
    """Actuator XML of BED_HOLDS (the lift comes separately from drives.height in the object's meta)."""
    out = ""
    for joints, kp, kv, lim in (holds or BED_HOLDS):
        for j in joints:
            f = lim.get(j) if isinstance(lim, dict) else lim
            fr = f' forcelimited="true" forcerange="{-f:g} {f:g}"' if f else ""
            out += f'<position name="{prefix}_{j}_hold" joint="{prefix}_{j}" kp="{kp:g}" kv="{kv:g}"{fr}/>'
    return out


def pose_armchair(resident):
    """Sitting in the armchair north of the bed, facing east (published opening armchair)."""
    _published_opening(resident, "armchair")


def pose_wheelchair(resident):
    """Sitting in the wheelchair (published opening wheelchair, placed relative to the wheelchair itself, so it also works after the
    robot has pushed the wheelchair elsewhere)."""
    import mujoco
    mujoco.mj_kinematics(resident.model, resident.data)
    _published_opening(resident, "wheelchair")


def pose_armchair_scene(resident):
    """The armchair opening: pose_armchair, then (when the fitted rest did not converge) the toes put down to the floor; then freeze."""
    pose_armchair(resident)
    # rested on the fitted collision shapes (rest_fit converged, toes already down): no toes_down (published openings have no
    # rest_fit)
    if not (getattr(resident, "rest_fit", None) or {}).get("ok"):
        toes_down(resident)
    resident.freeze()


def toes_down(human, clear=0.002, max_deg=45.0):
    """When the feet hang while sitting (armchair seat 0.49 m, about 4 cm above the back of his knee): keep the ankle and point the
    toes down until they just touch the floor (heels in the air), as people do on a high chair. Returns the degrees per foot."""
    out = {}
    root = R.from_quat(human.data.qpos[human.root_adr + 3:human.root_adr + 7], scalar_first=True)
    yaw = float(np.arctan2(*(root.apply([0, -1.0, 0])[[0, 1]] * [1, -1])))
    for s in "LR":
        n = f"foot.{s}"
        if human.lowest_point([n]) <= clear:
            out[s] = 0.0
            continue
        lo = human.world_rot(f"lowerleg01.{s}")

        def setp(p):
            human.set_joint(n, lo.inv() * R.from_euler("z", yaw) * R.from_euler("x", p, degrees=True))
            human.mj.mj_kinematics(human.model, human.data)
            return human.lowest_point([n])
        a, b = 0.0, max_deg
        if setp(b) > clear:
            out[s] = b
            continue
        for _ in range(30):
            m = (a + b) / 2
            if setp(m) > clear:
                a = m
            else:
                b = m
        setp(b)
        out[s] = round(b, 1)
    return out


# the two north side rails down: arms turn 180 degrees, panels -180 degrees (parallelogram), panels stay vertical and end below
# the mattress, along the bed edge
RAILS_DOWN = {"rail_2": 180.0, "rail_2_panel": -180.0, "rail_4": 180.0, "rail_4_panel": -180.0}


def set_bed(model, data, cfg):
    """Set the bed joints to the given angles (degrees; the lift `height` in metres) and update the position hold targets.
    Tilt interlock: no tilt with the bed below BED_TILT_MIN_HEIGHT (the four deck sections would hit the floor)."""
    import mujoco
    if abs(cfg.get("tilt", 0.0)) > 1e-9:
        h = cfg.get("height")
        if h is None:
            jh = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "bed_height")
            h = float(data.qpos[model.jnt_qposadr[jh]]) if jh >= 0 else 0.0
        if h < BED_TILT_MIN_HEIGHT:
            raise ValueError(f"bed height {h:.3f} is below the tilt interlock {BED_TILT_MIN_HEIGHT}; cannot tilt")
    for j, deg in cfg.items():
        jid = model.joint("bed_" + j).id
        val = np.radians(deg) if model.jnt_type[jid] == 3 else deg
        data.qpos[model.jnt_qposadr[jid]] = val
        aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"bed_{j}_hold")
        if aid >= 0:
            data.ctrl[aid] = val


# locked brake (design A toggle, lever at its 53 deg stop): shoe arm angle (rad) and pad compression (m), measured on a brake bench;
# the 2-D design gives 19.24 deg and 12.5 mm less the contacts' give
WC_LOCK = dict(shoearm=0.33325, shoe=0.01085)


def set_wheelchair(model, data, state):
    """The wheelchair's initial configuration in this state (wheelchair; all joints at 0 is unfolded, both brakes off, armrests
    down, footrests down, footrest hangers locked forward, anti-tip bars down).
    - Unoccupied and parked (lying, semi-reclined, bed edge, armchair): both brakes locked (lever 53°, self-locking 5° past the
      toggle's dead centre; shoe arm and pad at their locked values WC_LOCK, as measured on the bench once locked), everything else 0.
    - Wheelchair: both feet on the footrests (down), brakes off, since he propels the hand rims himself; locking the brakes and
      flipping the footrests is the robot's job, done by the task opening or the robot.
    The settled file holds the joint values after placing as here and resting 6 seconds.
    The brake angles are also written into model.qpos0 (this model's initial values): mj_resetData returns the locked state too,
    the settled file is checked against it, and the room checks do not mistake a locked brake for a joint knocked open.

    Note: MuJoCo hinge and slide joints use qpos - qpos0 in the kinematics (qpos0 is the joint's reference position ref), so
    changing only qpos0 moves the part's zero: with qpos0 = 53°, qpos = 53° would put the lever geometrically at the released 0°,
    the shoe 5 mm from the tyre, and the brake could not lock. So together with qpos0 the body's pose in its parent is rotated about
    the joint axis (moved along it for a slide joint) by the same amount: the kinematics stay exactly as before and only the initial
    value changes. The correction is by the increment of qpos0, so any number of calls is correct (calling again on a state change
    restores it)."""
    import mujoco
    if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "wheelchair_frame_r") < 0:
        return
    from scipy.spatial.transform import Rotation as _R

    def set_ref(jname, target):
        j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        if j < 0:
            return
        a, b = model.jnt_qposadr[j], model.jnt_bodyid[j]
        delta = float(target) - float(model.qpos0[a])
        if abs(delta) > 1e-12:
            Rb = _R.from_quat(model.body_quat[b], scalar_first=True)
            n = Rb.apply(model.jnt_axis[j])                       # joint axis (parent body coordinates)
            if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE:
                p = model.body_pos[b] + Rb.apply(model.jnt_pos[j])  # a point on the joint axis (parent body coordinates)
                Rd = _R.from_rotvec(n * delta)
                model.body_pos[b] = p + Rd.apply(model.body_pos[b] - p)
                model.body_quat[b] = (Rd * Rb).as_quat(scalar_first=True)
            elif model.jnt_type[j] == mujoco.mjtJoint.mjJNT_SLIDE:
                model.body_pos[b] = model.body_pos[b] + n * delta
            else:
                raise ValueError(jname)
            model.qpos0[a] = target
        data.qpos[a] = target

    for s in "lr":
        j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"wheelchair_brake_{s}")
        locked = state != "wheelchair"
        set_ref(f"wheelchair_brake_{s}", float(model.jnt_range[j][1]) if (locked and j >= 0) else 0.0)
        # design A toggle: when locked the shoe arm is set to its locked angle (the lobe holds it there) and the pad to
        # its locked compression on its spring (bench values, WC_LOCK): left at 0 the arm would start on its open stop with the lobe
        # 11 mm inside its face, or the pad 8 mm inside the tyre
        set_ref(f"wheelchair_shoearm_{s}", WC_LOCK["shoearm"] if locked else 0.0)
        set_ref(f"wheelchair_shoe_{s}", WC_LOCK["shoe"] if locked else 0.0)


# state -> (posing function, which quilt, bed joint targets)
STATES = dict(
    lying=(pose_lying, "quilt_lying", {}),
    semi=(pose_semi, "quilt_semi", {"backrest": SEMI_DEG}),
    edge=(pose_edge, "quilt_aside", RAILS_DOWN),
    armchair=(pose_armchair_scene, "quilt_aside", {}),      # armchair with the toes down, wheelchair on the real geometry
    wheelchair=(pose_wheelchair, "quilt_aside", {}),
)


_INTERLOCK = {}


def hold(model, data):
    """Scene stepping hook (called after every physics step). It only does the bed's tilt interlock: with a non-zero tilt target
    the lift target is at least BED_TILT_MIN_HEIGHT; with the bed already below that height the tilt target returns to 0. Does
    nothing without a bed or these actuators."""
    ids = _INTERLOCK.get(id(model))
    if ids is None:
        import mujoco
        a = lambda n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n)
        jh = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "bed_height")
        ids = _INTERLOCK[id(model)] = (a("bed_height_hold"), a("bed_tilt_hold"), int(model.jnt_qposadr[jh]) if jh >= 0 else -1)
    ah, at, qh = ids
    if ah < 0 or at < 0 or qh < 0:
        return
    if abs(data.ctrl[at]) > 1e-9:
        if data.ctrl[ah] < BED_TILT_MIN_HEIGHT:
            data.ctrl[ah] = BED_TILT_MIN_HEIGHT
        if data.qpos[qh] < BED_TILT_MIN_HEIGHT - 0.002:
            data.ctrl[at] = 0.0


ROOM_STATE = os.path.join(paths.ROOT, "benchmark", "s01", "data", "room_state.json")      # settled positions per posture, cord routes


def room_state(key):
    """One top-level entry of room_state.json (a posture name or "cords"); empty when the file or the entry is missing.
    Reads the module-level ROOM_STATE at call time, so a tool can point it at its own copy."""
    if not os.path.exists(ROOM_STATE):
        return {}
    with open(ROOM_STATE) as f:
        return json.load(f).get(key, {})


def settled(state):
    """The settled positions of `state`: {joint name: [qpos0 when it was settled, settled qpos]} (7 numbers for a free body)."""
    return room_state(state)


def apply_settled(model, data, state):
    """Set the positions found by settling offline as the initial positions.
    Each object is checked on its own: its entry is used only if its placement in the scene is the one it was settled from, so a
    change to the scene invalidates only the objects that changed. Returns (number used, number stale)."""
    import mujoco
    d = settled(state)
    ok = stale = 0
    for name, (init, q) in d.items():
        j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if j < 0:
            continue                      # fixed in lite mode
        a, n = model.jnt_qposadr[j], len(q)       # 7 numbers for a free body, 1 for joints such as doors, drawers, bed boards
        if np.abs(model.qpos0[a:a + n] - init).max() > 1e-4:
            stale += 1
            continue
        data.qpos[a:a + n] = q
        ok += 1
    if stale:
        print(f"[s01] {state}: the settled poses of {stale} objects are out of date (placement changed); settle the room again")
    return ok, stale


def _seat_props_on_quilt(model, data):
    """Small items on the bed start settling from the actual quilt surface instead of the mattress plane's height."""
    import mujoco

    quilt = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "quilt_quilt")
    if quilt < 0:
        return
    patches = np.flatnonzero((model.geom_bodyid == quilt) & (model.geom_contype != 0))
    for name in ("remote_tv_remote_free", "call_button_pendant_free"):
        joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if joint < 0:
            continue
        root = model.jnt_bodyid[joint]
        geoms = np.flatnonzero((model.body_rootid[model.geom_bodyid] == root) & (model.geom_contype != 0))
        pairs = []
        for g in geoms:
            near = np.linalg.norm(data.geom_xpos[patches, :2] - data.geom_xpos[g, :2], axis=1)
            pairs.extend((int(g), int(p)) for p in patches[near <= model.geom_rbound[g] + model.geom_rbound[patches]])
        if not pairs:
            continue
        z = int(model.jnt_qposadr[joint]) + 2
        floor = data.qpos[z]
        for rise in np.linspace(0., .050, 26):
            data.qpos[z] = floor + rise
            mujoco.mj_kinematics(model, data)
            if all(mujoco.mj_geomDistance(model, data, g, p, .02, None) >= -.001 for g, p in pairs):
                break


def apply_state(model, data, resident, state, settled=True):
    """Pose the resident and set the bed for this state (joint angles and position hold targets together)."""
    import mujoco
    pose, _, bed = STATES[state]
    resident._state = state                                      # remember the state: resident_stepper passes the posture explicitly when it builds the dynamic body
    set_bed(model, data, {"height": BED_HEIGHT, **bed})      # the one opening bed height of the whole room
    set_wheelchair(model, data, state)
    # commode leg positions (set_state, also writes qpos0)
    set_state(model, data)
    if settled:
        apply_settled(model, data, state)     # also restores the small sink of the deck joints under their holds; otherwise things on the bed would start a few mm inside
    if state in ("lying", "semi"):
        mujoco.mj_kinematics(model, data)
        _seat_props_on_quilt(model, data)
    mujoco.mj_kinematics(model, data)
    from .bindings import park_twins
    park_twins(model, data)                   # park the stand-in caps (collision and display off, at their jointed caps): even entry points that bind no behaviours do
                                              # not get caps popping off or drawn twice
    mujoco.mj_forward(model, data)
    pose(resident)


def make_resident(state="lying", prefix="p_", asleep=None):
    """The resident of this room. Barefoot in the bed states (slippers by the bed), wearing shoes in the armchair and the wheelchair.
    asleep: whether he is asleep at the opening (sleep.asleep of the task's role card). None = by state (glasses off lying, on
    otherwise); True = asleep, glasses off (also semi-reclined); False = awake, glasses on (also lying). Changes only what he wears,
    not joints or pose."""
    from roboaide.resident.body_model import (
        RESIDENT_MALE_ASLEEP,
        RESIDENT_MALE_BAREFOOT,
        RESIDENT_MALE_CLOTH_SHOES,
        RESIDENT_SHAPE,
        Human,
    )
    # barefoot lying and semi-reclined; cloth shoes on from the bed edge onwards (standing, armchair, wheelchair)
    outfit = RESIDENT_MALE_ASLEEP if state == "lying" else RESIDENT_MALE_BAREFOOT if state == "semi" else RESIDENT_MALE_CLOTH_SHOES
    if asleep is not None:
        base = RESIDENT_MALE_BAREFOOT if state in ("lying", "semi") else outfit
        outfit = dict(base, wear=[w for w in base["wear"] if not (asleep and "glasses" in w[0])])
    h = Human(prefix, **RESIDENT_SHAPE, outfit=outfit)      # male, 82, 1.71 m, 70 kg (body shape parameters in human.RESIDENT_SHAPE)
    from roboaide.resident import contact_body
    contact_body.install(h)          # collision shapes fitted to the body: installed before the model is built; off by default, switched on with the
                                     # dynamic body (resident_stepper)
    return h


def resident_stepper(model, data, resident):
    """Call after apply_state: returns the function to call after every physics step (mj_step).
    The resident becomes the dynamic body (roboaide.resident.body.Body: body weight 70 kg, fitted collision shapes, muscle tone,
    range-of-motion limits, force records; the root joint's armature is zeroed in Body), and the function calls body.step()."""
    from roboaide.resident import body as dynamic
    body = dynamic.Body(model, data, human=resident, posture=getattr(resident, "_state", None) or "auto")     # the posture name comes from the state apply_state recorded

    def fn():
        body.step()
    fn.body = body                                   # force records etc. are on fn.body (body.forces)
    return fn


def quilt_hidden(state, show):
    """The prefixes to hide when rendering: state is the state the scene was built in, show the quilt asset to show in this frame."""
    active = STATES[state][1]
    names = sorted({v[1] for v in STATES.values()})
    return [("quilt_" if q == active else "alt" + q + "_") for q in names if q != show]


BED_XY = (X[0] + 1.16 + 0.04, BED_Y)         # centre of the nursing bed
TABLE = (0.28, -2.26)                          # parked position of the overbed table (under the window)


TASK_OBJECTS = ("walker", "wheelchair", "overbed_table", "bedside_table", "lidded_cup", "glasses_case_hard", "tray", "bowl", "plate_small", "spoon", "chopstick",
                "call_button", "hung_", "hanger", "pill_organizer", "pill_bottle", "remote_tv", "wooden_stool", "pillow", "blanket_fold", "armchair")
# Functional devices and their removable parts must move in the lite scene too.
# The knitted hat lies on newspaper1; the newspaper must take part in settling too so that the full room's hat pose can be reused.
FX_TASK_OBJECTS = ("blister_box", "enamel_mug_lid", "fan_heater", "forehead_thermometer", "glasses_case", "hearing_aid_", "mop", "nasal_cannula", "oximeter",
                   "oxygen_concentrator", "oxygen_humidifier_bottle", "pillbox_rotary", "spittoon", "thermos_flask", "tissue_box", "wet_wipes",
                   "commode", "blister_a", "pillbox_day", "beanie", "newspaper1")


def place_armchair_cushions(S):
    """The armchair's seat and back cushions: spring-column surfaces on the chair. S.state must be set, the armchair placed."""
    from .devices import soft as s01_soft
    s01_soft.add_mount_proxies(S, S.state, ["armchair_seat", "armchair_back"])


def place_stains(S):
    """The second set of wear marks. Those on moving things (cabinet doors, sashes, bedside table, overbed table) are appearance
    entries attached to that body and must come first in the list."""
    stains = Asset("room_stains")
    S.put(stains, raw=True)
    S.looks[:0] = [stains.look_entry(body, part) for part, body in stains.meta["attach"].items()]


def place_walker_lock_pairs(S):
    """The contact pairs between the folding walker's lock pins and their sectors (benchmark.s01.devices.specs.contact_pairs)."""
    S.contact += specs.contact_pairs("walker")


def _body_span(world, name):
    """(start, end) of the element <body name="name" ...>...</body> in the model text, or None."""
    a = world.find(f'<body name="{name}"')
    if a < 0:
        return None
    depth, i = 0, a
    while True:
        o, c = world.find("<body", i), world.find("</body>", i)
        if o >= 0 and o < c:
            if world[o + 5] in " >":
                depth += 1
            i = o + 5
        else:
            depth -= 1
            i = c + 7
            if depth == 0:
                return a, i


def attach_soft(S):
    """Soft goods in storage and decor become static children of what carries them (data/soft.json): the
    item's free joint is removed and its root body is moved into the support body at the recorded relative pose
    (a support of "world" fixes it in the room). Items not in this opening are skipped. Must be the last layout row."""
    spec = json.load(open(os.path.join(paths.ROOT, "benchmark", "s01", "data", "soft.json"), encoding="utf-8"))
    done = []
    for r in spec["attach"]:
        span = _body_span(S.world, r["body"])
        if span is None or (r["support"] != "world" and f'<body name="{r["support"]}"' not in S.world):
            continue
        a, b = span
        item = S.world[a:b]
        S.world = S.world[:a] + S.world[b:]
        head_end = item.find(">")
        head = re.sub(r' (pos|quat)="[^"]*"', "", item[:head_end])
        head += ' pos="{:.6f} {:.6f} {:.6f}" quat="{:.7f} {:.7f} {:.7f} {:.7f}"'.format(*r["pos"], *r["quat"])
        item = head + re.sub(r'<freejoint name="[^"]*"/>', "", item[head_end:], count=1)
        if r["support"] == "world":
            S.world += item
        else:
            sa, sb = _body_span(S.world, r["support"])
            S.world = S.world[:sb - 7] + item + S.world[sb - 7:]
        done.append(r["instance"])
    S.soft_attached = done


# the rear wheels only: each caster wheel is ONE cylinder over its tyre width that collides with everything (its ~8.7 mm
# protrusion at the tyre's rounded corners is a recorded exception of the S01 wheel rebuild)
ROLLING = ("wheelchair_wheel_l_prim0", "wheelchair_wheel_r_prim0")


def wheel_rolling(S):
    """The wheelchair's tyre cylinders roll on the floor and the shell's floors only (contype 16, conaffinity 4; the floor plane takes
    conaffinity 1 | 16): a solid disc would fill the spoke gaps against everything else, which touches the tyre, push-rim and spoke
    pieces instead (tyre recess <= 1 mm, smooth rolling, spoke gaps open)."""
    for g in ROLLING:
        S.world = S.world.replace(f'<geom name="{g}" ', f'<geom name="{g}" contype="16" conaffinity="4" ')
    S.world = S.world.replace('<geom name="floor" type="plane" ', '<geom name="floor" type="plane" conaffinity="17" ')


CURTAIN_OPEN = {"a": 0.768, "b": 0.768, "s": 0.768, "t": 0.768}   # drapes AND sheers open (gathered) in every opening.
                                               # Kit curtain slide: 0 = drawn across the window (the panels meet at x 0), the top of the
                                               # range (lead 0.7837) = gathered at the window's sides. The lead goes to 0.768 (98 %), the
                                               # sheers' published open value; the settle starts every panel there (segments at i/K of the
                                               # lead) and room_state.json keeps the values. The former 1.5525 (twice the range) made the
                                               # joint limit throw the drapes back to 0, so every opening had the drapes drawn.


STEPS = dict(wheel_rolling=wheel_rolling, bed=place_bed, quilts=place_quilts, armchair_cushions=place_armchair_cushions, stains=place_stains, walker_lock_pairs=place_walker_lock_pairs,
             soft_attach=attach_soft)
LAYOUT = os.path.join(paths.ROOT, "benchmark", "s01", "data", "layout.json")
OPTIONS = dict(state=("lying", "semi", "edge", "armchair", "wheelchair"), lite=(False, True), tv_on=(False, True), walker_folded=(False, True),
               worn_cannula=(False, True))      # what a row's "when" can name, and the values of each


def layout(**opening):
    """The rows of the layout table that belong to one opening (a value for every key of OPTIONS), in order."""
    if not hasattr(layout, "rows"):
        with open(LAYOUT, encoding="utf-8") as f:
            layout.rows = json.load(f)["rows"]
    return [row for row in layout.rows if all(opening[k] in values for k, values in row.get("when", {}).items())]


def build(state="lying", lite=False, tv_on=True, hdri="xiequ_yuan", hdri_rot=120.0, hdri_strength=1.6,
          sun=True, exposure=0.8, walker_folded=False, worn_cannula=False):
    """build_room() with S01's own physics rule switches on while it is made (room_state.json "physics_rules"; none: unchanged)."""
    from roboaide.physics import table_rules
    rules = table_rules.room_rules("s01")
    with table_rules.scoped(rules):
        out = build_room(state=state, lite=lite, tv_on=tv_on, hdri=hdri, hdri_rot=hdri_rot, hdri_strength=hdri_strength, sun=sun,
                         exposure=exposure, walker_folded=walker_folded, worn_cannula=worn_cannula)
    return table_rules.tag_scene(out, rules)


def build_room(state="lying", lite=False, tv_on=True, hdri="xiequ_yuan", hdri_rot=120.0, hdri_strength=1.6,
               sun=True, exposure=0.8, walker_folded=False, worn_cannula=False):
    """The room of one opening, from the layout table. lite=True keeps only the things the tasks use movable and fixes the rest
    at their settled poses.
    Every soft thing is in the plain tier: the mattress and the two armchair cushions are spring-column surfaces on the furniture
    (s01_soft.add_mount_proxies), the quilt is the shaped rigid quilt, the other soft goods are their rigid assets."""
    if worn_cannula and state != "semi":
        raise ValueError("the S01 opening with the worn nasal cannula needs the semi-reclined state")
    S = Scene(meta_equality=True)
    S.state, S.lite = state, lite
    for row in layout(state=state, lite=lite, tv_on=tv_on, walker_folded=walker_folded, worn_cannula=worn_cannula):
        S.add(row)
    from . import decor  # bed-wall mural, wainscot and dado rail, pinboard, framed painting (benchmark/s01/decor.py)
    lights = [dict(pos=(x, y, H - 0.06), size=(0.3, 0.3), power=p, color=(1.0, 0.95, 0.88)) for (x, y), p in zip(LAMPS, (55, 40))]
    look = dict(lights=lights, ambient=0.0, assets=S.looks, exposure=exposure, hidden=quilt_hidden(state, STATES[state][1]),
                # hue towards yellow: the outdoor image has spring-summer green trees, the calendar in the room says November
                hdri=os.path.join(HDRI_DIR, hdri + ".hdr"), hdri_strength=hdri_strength, hdri_rot=hdri_rot, hdri_view=3.0, hdri_hsv=(0.43, 0.80, 1.0),
                textures=decor.textures())
    if sun:      # early morning sun slanting in through the south window
        look["sun"] = dict(dir=(0.35, 0.80, -0.48), strength=4.0, color=(1.0, 0.93, 0.82), angle=1.0)
    from roboaide.render import presets
    look = presets.s01_look(look, "standard")      # lighting and exposure from the render preset (bright day; time="evening" for the evening; images for the model switch to the
                                                   # "agent" preset on the rendering side)
    d_assets, d_world = decor.xml()     # code-built like the camera targets, so the layout table (and its check) stays the placed objects only
    out = dict(assets=S.mesh + d_assets, world=S.world + d_world, look=look, contact=S.contact, equality=S.equality, actuator=S.actuator, used=S.used, info=S.info, scene=S,
               soft_mounts=dict(getattr(S, "soft_mounts", None) or {}), soft_proxies=list(getattr(S, "soft_proxies", None) or []))
    return out
                                      # the bathroom doorway is 0.49 m to the west
COMMODE_STEP = 2                        # leg position 2 (seat height 0.471 m, the recommended initial position)
TABLE_TOP = 0.7402          # height of the overbed table's top (measured with rays, plus 0.5-1 mm)


def mop_extras():
    """The mop and bucket stand at the north side inside the bathroom, the mop resting in the wringer basket."""
    xy, yaw = (-2.65, 2.50), 180.0
    bucket = _a("mop_bucket")
    mop = _a("mop")
    offset = np.array(bucket.meta["frames"]["basket_seat"]["pos"]) - mop.meta["frames"]["seat"]["pos"]
    mop_xy = np.array(xy) + _rot(yaw, offset[:2])
    return (("mop_bucket", xy, yaw, "mop_bucket"),
            ("mop", tuple(mop_xy), yaw, "mop", {"z": float(offset[2] + 0.0005)}))


def _a(name):
    return Asset(name)


def _rot(yaw, v):
    c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


# ---- opening joint values: the positions of the commode's four legs (no power cords in the home). Called in
#      apply_state (settling, checks and rendering all go through it). Done as set_ref in set_wheelchair: MuJoCo hinge and slide
#      joints compute the pose from qpos - qpos0, so together with qpos0 the body's pose in its parent is rotated about the joint
#      axis (moved along it for a slide joint) by the same amount; the kinematics stay the same, only the initial value becomes the
#      placed configuration, which mj_resetData also returns to, and the room checks do not take it for a joint knocked open.
#      Corrected by the increment of qpos0, so any number of calls is correct. Does nothing when the model lacks these joints.


def _set_ref(model, data, j, target):
    import mujoco
    a, b = model.jnt_qposadr[j], model.jnt_bodyid[j]
    delta = float(target) - float(model.qpos0[a])
    if abs(delta) > 1e-12:
        Rb = R.from_quat(model.body_quat[b], scalar_first=True)
        n = Rb.apply(model.jnt_axis[j])
        if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE:
            p = model.body_pos[b] + Rb.apply(model.jnt_pos[j])
            Rd = R.from_rotvec(n * delta)
            model.body_pos[b] = p + Rd.apply(model.body_pos[b] - p)
            model.body_quat[b] = (Rd * Rb).as_quat(scalar_first=True)
        elif model.jnt_type[j] == mujoco.mjtJoint.mjJNT_SLIDE:
            model.body_pos[b] = model.body_pos[b] + n * delta
        else:
            raise ValueError(model.joint(j).name)
        model.qpos0[a] = target
    data.qpos[a] = target


def set_state(model, data):
    import mujoco
    O = mujoco.mjtObj
    vals = {}
    if mujoco.mj_name2id(model, O.mjOBJ_JOINT, "commode_foot_fl") >= 0:
        vals.update({f"commode_foot_{f}": COMMODE_STEP * 0.0254 for f in ("fl", "fr", "rl", "rr")})
    for k, v in vals.items():
        j = mujoco.mj_name2id(model, O.mjOBJ_JOINT, k)
        if j < 0:
            continue
        _set_ref(model, data, j, v)


# ====================================================================================================
# The worn nasal cannula of the semi-reclined opening: head end and tube geometry (add_route, prongs_frame). The releasable weld to
# the oxygen concentrator is handled by its behaviour as before.

# The connector first hangs outwards and down, the tube runs back below the cup to the east side of the bedside table, then over
# the side rail. The guide points are coordinates for the semi-reclined bed position and are used only by the worn-cannula opening.
GUIDES = np.array([
    [-1.065, -1.882, .402], [-1.058, -1.862, .255],
    [-1.080, -1.670, .243], [-1.100, -1.450, .361],
    [-1.104, -1.246, .486], [-1.108, -1.112, .649],
    [-1.111, -1.043, .751], [-1.111, -1.007, .7633],
    [-1.111, -.980, .7632], [-1.106, -.950, .818],
    [-1.084, -.915, .854], [-1.025, -.805, .916],
    [-.979, -.756, .981], [-.958, -.744, 1.066],
    [-.932, -.700, 1.111], [-.914, -.644, 1.121],
])
PARK = np.array([6.0, 6.0, 3.0])


def _vec(v):
    return " ".join(f"{p:.7f}" for p in v)


def _capsule(name, a, b, radius):
    return (f'<geom name="{name}" type="capsule" fromto="{_vec(a)} {_vec(b)}" '
            f'size="{radius:.6f}" group="3" contype="2" conaffinity="1" '
            'friction="0.33 0.0005 0.0001" rgba="0.65 0.88 0.76 1"/>')


def add_route(scene):
    """Add the colliding tube segments and the Blender material assets to the S01 scene description. Call once before compiling."""
    blend = Path(paths.object_dir(specs.CANNULA_ASSET)) / "look.blend"
    assets = scene["look"]["assets"]
    xml, exclusions = [], []
    for i in range(specs.N_SEGMENTS):
        body = f"{specs.ROUTE}{i:02d}"
        capsule = _capsule(body + "_geom", (0, 0, -specs.TUBE_HALF), (0, 0, specs.TUBE_HALF), specs.TUBE_R)
        xml.append(f'<body name="{body}" mocap="true" pos="{_vec(PARK)}">{capsule}</body>')
        assets.append(dict(body=body, object=specs.CANNULA_ASSET, part="tube", blend=str(blend), collection=f"{specs.CANNULA_ASSET}__tube"))
        exclusions.append(f'<exclude body1="{specs.CONNECTOR}" body2="{body}"/>')
    parts = []
    for name, points, radius in specs.head_runs():
        points = specs.sample(points, 0.006)
        for i, (a, b) in enumerate(zip(points[:-1], points[1:])):
            parts.append(_capsule(f"worn_cannula_{name}_{i:02d}", a, b, radius))
    for side, sign in (("left", 1), ("right", -1)):
        tip = (sign * specs.PRONG_TIP[0], *specs.PRONG_TIP[1:])
        parts.append(f'<site name="worn_cannula_prong_{side}" pos="{_vec(tip)}" size=".001" rgba="0 0 0 0"/>')
    parts.append(f'<site name="worn_cannula_prongs" pos="{_vec(prongs_frame()["pos"])}" size=".001" rgba="0 0 0 0"/>')
    xml.append(f'<body name="{specs.HEAD}" mocap="true" pos="{_vec(PARK)}">{"".join(parts)}</body>')
    assets.append(dict(body=specs.HEAD, blend=str(blend), collection=f"{specs.CANNULA_ASSET}__head"))
    scene["world"] += "".join(xml)
    scene["contact"] = scene.get("contact", "") + "".join(exclusions)


def prongs_frame():
    return dict(body=specs.HEAD, pos=[0.0, *specs.PRONG_TIP[1:]], quat=[1.0, 0.0, 0.0, 0.0])


class WornCannula:
    """A geometric tracker owned by one replay. Its inputs are the current poses of the head bone and the connector; it writes
    neither qpos nor behaviour state.

    The nasal cannula hung over the side rail and behind the ears is a geometric approximation constrained by guide points; it
    cannot compute tension or slack dynamics.
    """
    def __init__(self, model, data, human):
        self.model, self.data = model, data
        self.head = model.body(human.prefix + "head").id
        self.connector = model.body(specs.CONNECTOR).id
        self.worn_head = model.body(specs.HEAD).mocapid.item()
        self.hose = np.array([model.body(f"{specs.ROUTE}{i:02d}").mocapid.item() for i in range(specs.N_SEGMENTS)])
        self.route = None
        self._last = None

    def sync(self):
        """Read the source bodies just updated by forward kinematics. The following mj_forward/mj_step updates the segments' collision and
        render poses."""
        d = self.data
        p, R = d.xpos[self.head], d.xmat[self.head].reshape(3, 3)
        cp, CR = d.xpos[self.connector], d.xmat[self.connector].reshape(3, 3)
        # Both are unchanged on most resting steps; keep the geometry synced last time.
        key = np.r_[p, R.ravel(), cp, CR.ravel()]
        if self._last is not None and np.max(np.abs(key - self._last)) < 1e-7:
            return
        self._last = key
        d.mocap_pos[self.worn_head] = p
        d.mocap_quat[self.worn_head] = d.xquat[self.head]
        start, direction = cp + CR @ specs.TAIL, CR @ specs.OUTWARD
        inlet = p + R @ specs.JUNCTION
        # Leave a little curved slack for turning the head; the end tangent approaches the slider under the chin.
        upper = inlet + R @ np.array([-.034, .013, -.047]) + [.008, 0.0, .010]
        control = np.vstack((start, start + .038 * direction, GUIDES, upper, inlet))
        knots = specs.distances(control)
        curve = PchipInterpolator(knots, control)(np.linspace(0, knots[-1], len(control) * 12))
        points = specs.sample(curve, specs.TUBE_STEP)
        if len(points) - 1 > specs.N_SEGMENTS:    # when disconnected show a finite length; the tube is not stretched beyond its range
            points = points[:specs.N_SEGMENTS + 1]
        self.route = points
        a, b = points[:-1], points[1:]
        z = b - a
        z /= np.linalg.norm(z, axis=1, keepdims=True)
        lateral = np.cross([0.0, 0.0, 1.0], z)
        vertical = np.linalg.norm(lateral, axis=1) < 1e-4
        lateral[vertical] = np.cross([0.0, 1.0, 0.0], z[vertical])
        lateral /= np.linalg.norm(lateral, axis=1, keepdims=True)
        normal = np.cross(z, lateral)
        mat = np.stack((lateral, normal, z), axis=2)
        slots = self.hose[:len(a)]
        d.mocap_pos[slots] = (a + b) / 2
        d.mocap_quat[slots] = Rotation.from_matrix(mat).as_quat(scalar_first=True)
        d.mocap_pos[self.hose[len(a):]] = PARK

"""Every camera of every robot, in one place.

A camera DEVICE is recorded once (DEVICES): its colour and depth streams with field of view and native picture size, the depth range,
and where the numbers come from. A robot lists the devices it carries (ROBOTS): which device, where it sits, whether the robot's
maker ships it there or this project added it, and the names of its streams as the model sees them. Everything else (the robot
tool's camera lists, picture sizes, depth ranges, the robot manual) is derived from these two tables; no camera number is written
anywhere else.

What is ideal here and not on a real camera: a pinhole without lens distortion, no noise, no holes in the depth, colour and depth of
the same instant. Pixels are square: the vertical field of view is the device's, the horizontal one follows from the picture's
proportions (within 3 degrees of the maker's figure for every device here).

Depth is the distance along the optical axis to the first physical surface, by ray casting on the simulation's geometry, with
the device's error. All the depth devices here triangulate: what they measure is a disparity in pixels, and distance = a constant
/ disparity. So:
  - nearer than the device's nearest distance a pixel has no value, as on the real device: the disparity is searched over a
    limited shift, so the nearest distance depends on the depth resolution in use. It is taken from the maker's table for the
    resolution given here (RealSense D400 datasheet, table 4-12 "Minimum-Z Depth"; a lower resolution reaches nearer and is less
    precise);
  - the disparity carries a noise of fixed size. In distance that is an error which grows with the square of the distance:
    reported = true / (1 + rms_per_m2 x true x n), n drawn from a standard normal distribution; near the camera this is
    true - rms_per_m2 x true^2 x n. `rms_per_m2` is scaled to the largest spatial noise the maker's specification allows at one
    distance (D400 datasheet, table 4-15, "RMS error", stated for 1280 x 720). At 424 x 240 the maker's own formula (rms =
    distance^2 x 0.08 pixel / (focal length in pixels x baseline), "Best-Known-Methods for Tuning D400 Depth Cameras") gives 0.007
    per m^2 for the D435 and 0.020 for the D405: the figures used here (0.01, 0.02) cover them;
  - reject axial distances outside the near limit and RAY_LENGTH_M before and after disparity noise. This upper
    bound is a simulation limit, independent of the maker's useful working range.
The error is drawn from the episode's seed, the camera's name and the simulation step, so the same instant gives the same picture.
Not modelled: missing values on black, shiny or transparent surfaces; the band without depth at the left edge of a stereo
device's picture, which widens as things come near (D400 datasheet, 4.5); the shadow beside a near thing (seen by one imager,
hidden from the other); scattered dropouts; the few millimetres over which the nearest distance is not sharp; and the growing
share of missing values far away (a real device loses pixels there; here every surface has a value, so the far field is
optimistic in how much it covers, not in how exact it is).

Status of a number: `sensor maker` (the device's maker publishes it), `robot maker` (the robot's maker publishes it), `distributor`
(integrators and distributors state it, the maker does not), `project` (set by this project).
"""

import numpy as np

from robocare.render.presets import AGENT, AGENT_COMPACT

DEFAULT_COLOUR_SIZE = AGENT["res"]
RAY_LENGTH_M = 50.0  # how far a depth ray is followed: farther than any room; not a property of a device
# Depth pictures are given in a mode the device has (`given` in its record). For the RealSense devices 424 x 240, their smallest
# mode: a depth picture is 100,000 rays, a second on four cores (848 x 480, the size their maker recommends for the best precision,
# is 16 s on one core); the nearest distance is then the device's smallest.

DEVICES = dict(
    d435=dict(
        name="Intel RealSense D435 family (D435, D435i, D435if: the same optics)",
        colour=dict(fov_deg=(69.4, 42.5), native=(1920, 1080)),
        depth=dict(
            fov_deg=(87.0, 58.0),
            native=(1280, 720),
            given=(424, 240),
            ideal_m=(0.3, 3.0),
            rms_per_m2=0.01,
            min_z_m={"1280x720": 0.280, "848x480": 0.195, "640x360": 0.150, "480x270": 0.120, "424x240": 0.105},
            error="D400 datasheet table 4-15: rms error at most 2 % up to 2 m (0.04 m at 2 m gives 0.01 per m^2)",
        ),
        # two infrared imagers 50 mm apart give the depth (its origin is the left one); the colour sensor is a third lens beside them
        colour_from_depth_m=0.015,
        source="Intel product brief and product pages: colour 69.4 x 42.5 deg, 1920 x 1080; depth 87 x 58 deg, 1280 x 720, ideal range 0.3 to 3 m "
        "(values come back to about 10 m, with errors that grow fast beyond 3 to 4 m; the depth here has no noise, so the range is "
        "where the sensor is good). Colour sensor 15 mm from the depth origin: realsense2_description, _d435.urdf.xacro",
        status="sensor maker",
    ),
    d405=dict(
        name="Intel RealSense D405",
        colour=dict(fov_deg=(87.0, 58.0), native=(1280, 720)),
        depth=dict(
            fov_deg=(87.0, 58.0),
            native=(1280, 720),
            given=(424, 240),
            ideal_m=(0.07, 0.5),
            rms_per_m2=0.02,
            min_z_m={"1280x720": 0.100, "848x480": 0.070, "640x360": 0.055, "480x270": 0.045, "424x240": 0.040},
            error="D400 datasheet table 4-15: rms error at most 1 % up to 0.5 m (0.005 m at 0.5 m gives 0.02 per m^2)",
        ),
        colour_from_depth_m=0.0,  # no separate colour sensor: the colour picture comes from the left one of the two depth imagers
        # the two imagers are 18 mm apart, the left one (the origin of depth and colour) 9 mm to the camera's left of the middle of the
        # front; the connector is on the camera's left side (D400 datasheet, figure 10-14); 58 g (table 3-54)
        lens_x_m=-0.009,
        box_m=(0.042, 0.042, 0.023),
        mass_kg=0.058,
        source="RealSense D405 product page: 87 x 58 deg, 1280 x 720, ideal range 7 to 50 cm, 42 x 42 x 23 mm",
        status="sensor maker",
    ),
    ov9782_wide=dict(
        name="Arducam wide-angle colour camera (OV9782, global shutter)",
        colour=dict(fov_deg=(None, 74.0), native=(1280, 800)),
        depth=None,
        colour_from_depth_m=None,
        source="Hello Robot hardware overview: Arducam OV9782 wide-angle global-shutter colour camera, 1280 x 800; Hello Robot states a 140 deg "
        "field of view for it. The real lens is a fisheye; here it is a pinhole with the 74 deg vertical field of view of the "
        "Menagerie model (101 deg horizontal), so it sees less to the sides than the real one and without its distortion",
        status="project",
    ),
)

# Hand cameras. Three of the four robots come without a camera at the hand; their head camera loses sight of what the hand reaches
# (measured at 63 reach poses: the G1's fixed camera had the target outside its picture in 5 of 7, the RB-Y1's own arm hid 61 % of the
# target on average, the TIAGo++'s 41 %). So each hand of those three gets a D405, the camera the Stretch 3 carries in its gripper.
# Where it sits follows the robot's maker where the maker shows a place:
#   G1         Unitree's own wrist mount for the D405 on a G1 with Dex3-1 hands (xr_teleoperate, Device.md 5.2.3; bracket drawings in
#              hardware/ at commit 7cd188c, Apache-2.0): a ring clamped on the wrist and a bracket that holds the camera beside it, on
#              the side away from the thumb (Unitree's photos of both hands). Read from the bracket drawing:
#                - the ring: inner radius 30 mm, outer 38 mm, 10 mm wide. The model's wrist is a cylinder of 30.0 to 30.5 mm radius
#                  from 10 mm behind to 20 mm ahead of the last link's origin: the ring fits there and nowhere else;
#                - the camera sits in a pocket of 43 x 43 x 25 mm (a D405 is 42 x 42 x 23 mm), open towards the hand; the pocket's
#                  depth is the camera's optical axis: 31.6 deg off the wrist axis (0.852 along the fingers, 0.423 back towards the
#                  axis, 0.310 towards the palm side);
#                - the camera body's centre is 96.5 mm from the wrist axis, 7.5 mm towards the palm, 11.3 mm behind the ring's plane.
#                - which way up the camera is: the pocket's floor has the camera's two M3 holes, 20 mm apart along the line from the
#                  wrist axis outwards, and the wall on the ring's side has the 20 mm cut for the connector. The D405's connector is
#                  on its left side (D400 datasheet, figure 10-14), so the camera's left is towards the wrist. On the right hand the
#                  top of the picture is then the back of the hand.
#              The left bracket is the mirror image (Unitree's photo of the left hand; the model's hands mirror each other across the
#              link's y), on the side of the middle finger like the right one. The camera itself is not mirrored: with its connector
#              towards the ring it sits the other way up than the right one.
#              Not in the drawing: where on the 30 mm cylinder the ring sits (here at its end next to the hand, as in the photos);
#              the bracket's arm (here a strut from the ring to the pocket's back wall) and its mass (a printed part, left out).
#   TIAGo++    PAL offers a camera inside the gripper (the "end-effector camera" option; no figures published). The lens is let into
#              the gripper's base between the roots of the fingers, flush with its surface, looking along the fingers: the point
#              between the pads is 11 cm ahead, both fingertips in the picture. The device is this project's choice (D405).
#   RB-Y1      No maker's reference (it ships without cameras). Let into the gripper's base the same way, the point between the pads
#              would be 5 cm from the lens, nearer than a D405 measures (7 cm), with the fingertips at the picture's corners; so the
#              camera rests on the side of the gripper's base instead: the point between the pads 13 cm ahead, the fingertips in
#              the picture, nothing that moves against it within 10 mm.
# One entry per device on a robot. colour / depth: the stream's name for the model (also the name of the camera in the robot's model).
# turns: quarter turns counter-clockwise by which the picture of a camera that does not roll is turned before it is given out (1: the
#        Stretch 3's head camera, mounted on its side).
# hand:  the camera moves with a hand, so its picture can be at any angle. It is turned by quarter turns to the one nearest to
#        upright at the moment it is taken (tool_layer.LineupLayer.picture_orientation), as a phone turns its pictures; what is
#        left (up to 45 deg) is reported with the picture. Quarter turns only: they lose nothing and keep the intrinsics simple.
# mount: for a camera this project adds: the body it is fixed to; `pos`, the centre of the device's box in that body's frame (with
# `embedded`, the lens, flush with the surface); `target`, the point between the finger pads (half way between open and closed);
# `look` and `up`, the direction it looks and the picture's up (without them it looks at the target, up away from the hand's axis);
# `bracket`, the ring and arm that hold it. See "Hand cameras" above.
ROBOTS = dict(
    stretch3=[
        dict(
            device="d435",
            colour="d435i_camera_rgb",
            depth="d435i_camera_depth",
            where="head (pan and tilt)",
            origin="robot maker",
            turns=1,
            note="mounted on its side; Hello Robot's software offers the upright view, which is what is given",
        ),
        dict(device="ov9782_wide", colour="nav_camera_rgb", where="head (pan and tilt)", origin="robot maker"),
        dict(device="d405", colour="d405_rgb", depth="d405_depth", where="gripper", origin="robot maker", hand=True),
    ],
    tiago_dual=[
        dict(
            device="d435",
            colour="head_front_camera",
            depth="head_depth",
            where="head (pan and tilt)",
            origin="replacement",
            note="Benchmark D435 at the existing head mount. The colour lens retains the original viewpoint.",
        ),
        dict(
            device="d405",
            colour="wrist_left_rgb",
            depth="wrist_left_depth",
            where="left wrist",
            origin="project",
            hand=True,
            mount=dict(
                body="arm_left_7_link",
                embedded=True,
                pos=[0.0, 0.0007, -0.1686],
                look=[0.0, 0.0, -1.0],
                up=[-1.0, 0.0, 0.0],
                target=[0.0, 0.0, -0.281],
                optical_offset_m=(0.0, 0.055, -0.020),
            ),
        ),
        dict(
            device="d405",
            colour="wrist_right_rgb",
            depth="wrist_right_depth",
            where="right wrist",
            origin="project",
            hand=True,
            mount=dict(
                body="arm_right_7_link",
                embedded=True,
                pos=[0.0, 0.0007, 0.1686],
                look=[0.0, 0.0, 1.0],
                up=[-1.0, 0.0, 0.0],
                target=[0.0, 0.0, 0.281],
                optical_offset_m=(0.0, 0.055, -0.020),
            ),
        ),
    ],
    rby1a=[
        dict(
            device="d435",
            colour="head_camera",
            depth="head_depth",
            where="head (pan and tilt)",
            origin="project",
            note="Rainbow Robotics ships the robot without any camera; this one is fixed on top of the head link",
        ),
        # Move both optical origins towards the top of the 42 mm face.
        # The coupled colour and depth axes still converge on the grasp.
        dict(
            device="d405",
            colour="wrist_left_rgb",
            depth="wrist_left_depth",
            where="left wrist",
            origin="project",
            hand=True,
            mount=dict(
                body="link_left_arm_6",
                pos=[0.0, -0.075, -0.12],
                target=[0.0, 0.0, -0.246],
                optical_offset_m=(0.0, 0.018, 0.0),
            ),
        ),
        dict(
            device="d405",
            colour="wrist_right_rgb",
            depth="wrist_right_depth",
            where="right wrist",
            origin="project",
            hand=True,
            mount=dict(
                body="link_right_arm_6",
                pos=[0.0, 0.075, -0.12],
                target=[0.0, 0.0, -0.246],
                optical_offset_m=(0.0, 0.018, 0.0),
            ),
        ),
    ],
    g1=[
        dict(
            device="d435",
            colour="head_rgb",
            depth="head_depth",
            where="top of the torso, fixed, pitched down 47.6 deg",
            origin="robot maker",
            note="Unitree states a depth camera at the d435_link of its robot description; that it is a D435i is stated by distributors",
        ),
        dict(
            device="d405",
            colour="wrist_left_rgb",
            depth="wrist_left_depth",
            where="left wrist",
            origin="project",
            hand=True,
            mount=dict(
                body="left_wrist_yaw_link",
                pos=[0.0037, -0.0075, -0.0962],
                look=[0.8517, -0.31, 0.4226],
                up=[-0.342, -0.9397, 0.0],
                target=[0.134, -0.0254, 0.0121],
                bracket=dict(
                    ring_x=0.015,
                    ring_radius=0.038,
                    ring_half_width=0.005,
                    arm_radius=0.008,
                    plate=[-0.0074, -0.0035, -0.1017],
                ),
            ),
        ),
        dict(
            device="d405",
            colour="wrist_right_rgb",
            depth="wrist_right_depth",
            where="right wrist",
            origin="project",
            hand=True,
            mount=dict(
                body="right_wrist_yaw_link",
                pos=[0.0037, 0.0075, -0.0962],
                look=[0.8517, 0.31, 0.4226],
                up=[0.342, -0.9397, 0.0],
                target=[0.134, 0.0254, 0.0121],
                bracket=dict(
                    ring_x=0.015,
                    ring_radius=0.038,
                    ring_half_width=0.005,
                    arm_radius=0.008,
                    plate=[-0.0074, 0.0035, -0.1017],
                ),
            ),
        ),
    ],
)


def _fit(native, long_side):
    w, h = native
    k = long_side / max(w, h)
    return int(round(w * k)), int(round(h * k))


def colour_size(robot, name, default=DEFAULT_COLOUR_SIZE):
    """(width, height) of the colour picture as the sensor gives it (before any upright turn), or None when `name` is not a colour stream."""
    for c in ROBOTS[robot]:
        if c.get("colour") == name:
            # The three benchmark robots share one RGB profile across all mounts.
            profile = AGENT_COMPACT if robot == "stretch3" else AGENT
            return _fit(DEVICES[c["device"]]["colour"]["native"], min(max(default), max(profile["res"])))
    return None


def colour_names(robot):
    return tuple(c["colour"] for c in ROBOTS[robot] if c.get("colour"))


for _dev in DEVICES.values():  # the nearest distance: the maker's figure for the depth size that is given out
    if _dev.get("depth"):
        _dev["depth"]["nearest_m"] = _dev["depth"]["min_z_m"]["%dx%d" % tuple(_dev["depth"]["given"])]


def depth_stream(robot, name):
    """TIAGo used its RGB name for depth before the two lenses had separate frames."""
    if robot == "tiago_dual" and name == "head_front_camera":
        return "head_depth"
    return name


def depth_table(robot):
    """{depth stream: (width, height, nearest m, length of a ray in m, model, vertical field of view in deg)}, sizes as the sensor gives them."""
    out = {}
    for c in ROBOTS[robot]:
        dev = DEVICES[c["device"]]
        if c.get("depth") and dev.get("depth"):
            w, h = tuple(dev["depth"]["given"])
            out[c["depth"]] = (
                w,
                h,
                dev["depth"]["nearest_m"],
                RAY_LENGTH_M,
                f"{dev['name']} depth ({dev['depth']['fov_deg'][0]:g} deg x {dev['depth']['fov_deg'][1]:g} deg)",
                dev["depth"]["fov_deg"][1],
            )
    return out


def depth_error(robot, name):
    """rms error of this depth stream per metre of distance squared (the error at distance z is this times z^2)."""
    for c in ROBOTS[robot]:
        if c.get("depth") == name:
            return float(DEVICES[c["device"]]["depth"]["rms_per_m2"])
    return 0.0


def moves_with_hand(robot, name):
    """Whether this colour or depth stream belongs to a camera that moves with a hand (its picture is turned upright when taken)."""
    return any(c.get("hand") and name in (c.get("colour"), c.get("depth")) for c in ROBOTS[robot])


def upright_turns(robot, name):
    for c in ROBOTS[robot]:
        if name in (c.get("colour"), c.get("depth")):
            return int(c.get("turns", 0))
    return 0


def vertical_fov(robot, name):
    """The vertical field of view (deg) of a stream of this robot, colour or depth; None when the robot has no such stream."""
    for c in ROBOTS[robot]:
        dev = DEVICES[c["device"]]
        if c.get("colour") == name:
            return float(dev["colour"]["fov_deg"][1])
        if c.get("depth") == name and dev.get("depth"):
            return float(dev["depth"]["fov_deg"][1])
    return None


def describe(robot):
    """One line per device for the robot manual: what it is, where it sits, its streams, whether the maker ships it."""
    lines = []
    for c in ROBOTS[robot]:
        dev = DEVICES[c["device"]]
        w, h = colour_size(robot, c["colour"])
        if c.get("turns", 0) % 2:
            w, h = h, w
        s = f"{c['colour']}: {dev['name']}, {c['where']}; colour {w} x {h}"
        if c.get("depth") and dev.get("depth"):
            dw, dh = tuple(dev["depth"]["given"])
            if c.get("turns", 0) % 2:
                dw, dh = dh, dw
            s += f"; depth {c['depth']} {dw} x {dh}, from {dev['depth']['nearest_m']:g} m"
        if c["origin"] == "project":
            s += "; added by this benchmark (the robot's maker does not ship it)"
        if c["origin"] == "replacement":
            s += "; benchmark replacement for the original head sensor"
        if c.get("turns", 0) % 2:
            s += "; mounted on its side, pictures given upright"
        if c.get("hand"):
            s += "; moves with the hand, pictures turned to the quarter turn nearest to upright"
        lines.append(s)
    return "; ".join(lines)


# ---------------------------------------------------------------------------------------------- cameras this project adds to a robot
def _quat(look, up):
    """Quaternion of a MuJoCo camera frame (x right, y up, looking along -z) that looks along `look` with the picture's up along `up`."""
    import mujoco

    z = -np.asarray(look, float) / np.linalg.norm(look)
    y = np.asarray(up, float) - z * (np.asarray(up, float) @ z)
    y /= np.linalg.norm(y)
    x = np.cross(y, z)
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(np.stack([x, y, z], 1)).flatten())
    return q


def add_project_cameras(spec, robot):
    """Add to the robot's MjSpec the cameras that ROBOTS marks as added by this project and gives a mount for: a body with the device's
    box (it collides like the link it sits on and has the device's mass) and one camera per stream, the lens at the front face."""
    import mujoco

    for c in ROBOTS[robot]:
        mt = c.get("mount")
        if not mt:
            continue
        dev = DEVICES[c["device"]]
        hx, hy, hz = (np.asarray(dev["box_m"], float) / 2).tolist()
        parent = spec.body(mt["body"])
        if parent is None:
            raise ValueError(f"{robot}: no body {mt['body']} for the camera {c['colour']}")
        pos, target = np.asarray(mt["pos"], float), np.asarray(mt["target"], float)
        axis = target / np.linalg.norm(target)
        look = np.asarray(mt["look"], float) if "look" in mt else target - pos
        up = np.asarray(mt["up"], float) if "up" in mt else pos - axis * (pos @ axis)
        look = look / np.linalg.norm(look)
        m_ = float(dev["mass_kg"])
        ref = next((g for g in parent.geoms if g.contype or g.conaffinity), None)

        def solid(owner, **kw):
            """One part twice, as on the rest of the robot: what is seen (group 2) and what collides (like the link it sits on)."""
            owner.add_geom(rgba=[0.12, 0.12, 0.13, 1], group=2, contype=0, conaffinity=0, **kw)
            if ref is not None:
                g = owner.add_geom(rgba=list(ref.rgba), group=int(ref.group), **kw)
                g.contype, g.conaffinity, g.condim, g.priority = ref.contype, ref.conaffinity, ref.condim, ref.priority
                g.friction, g.solref, g.solimp, g.margin = (
                    list(ref.friction),
                    list(ref.solref),
                    list(ref.solimp),
                    ref.margin,
                )

        if mt.get(
            "embedded"
        ):  # inside the hand: nothing sticks out; the lens is a mark on the surface, the device's mass sits behind it
            body = parent.add_body(
                name=c["colour"].replace("_rgb", "") + "_cam",
                pos=(pos - look * hz).tolist(),
                quat=_quat(look, up).tolist(),
            )
            body.add_geom(
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                size=[0.008, 0.0005, 0],
                pos=[0.0, 0.0, -hz],
                rgba=[0.03, 0.03, 0.04, 1],
                group=2,
                contype=0,
                conaffinity=0,
            )
            lens_z, lens_x = -hz - 0.001, 0.0
        else:
            body = parent.add_body(
                name=c["colour"].replace("_rgb", "") + "_cam", pos=pos.tolist(), quat=_quat(look, up).tolist()
            )
            solid(body, type=mujoco.mjtGeom.mjGEOM_BOX, size=[hx, hy, hz])
            lens_z, lens_x = -hz - 0.001, float(dev.get("lens_x_m", 0.0))
        # The box inertia below is about the centre in the camera's own axes.
        body.ipos, body.iquat = [0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]
        body.mass, body.explicitinertial = m_, True
        body.inertia = [m_ * (hy * hy + hz * hz) / 3, m_ * (hx * hx + hz * hz) / 3, m_ * (hx * hx + hy * hy) / 3]
        br = mt.get("bracket")
        if br:  # a ring clamped on the wrist (its axis is the link's x) and an arm from the ring to the camera's plate
            x0, r0, hw = float(br["ring_x"]), float(br["ring_radius"]), float(br["ring_half_width"])
            plate = np.asarray(br["plate"], float)
            solid(parent, type=mujoco.mjtGeom.mjGEOM_CYLINDER, fromto=[x0 - hw, 0, 0, x0 + hw, 0, 0], size=[r0, 0, 0])
            out = plate - np.array([x0, 0, 0])
            out = out / np.linalg.norm(out)
            solid(
                parent,
                type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                fromto=(np.array([x0, 0, 0]) + out * r0).tolist() + plate.tolist(),
                size=[float(br["arm_radius"]), 0, 0],
            )
        lens = np.array([lens_x, 0.0, lens_z])
        orientation = [1.0, 0.0, 0.0, 0.0]
        if "optical_offset_m" in mt:
            # Both virtual streams share one calibrated frame. The physical
            # wrist, inertias, visual rig and all contact geometries stay fixed.
            offset = np.asarray(mt["optical_offset_m"], float)
            lens += offset
            orientation = _quat(np.array([0.0, 0.0, -0.14]) - offset, [0.0, 1.0, 0.0]).tolist()
        for stream in ("colour", "depth"):
            if c.get(stream) and dev.get(stream):
                w, h = dev[stream]["native"]
                body.add_camera(
                    name=c[stream],
                    pos=lens.tolist(),
                    quat=orientation,
                    fovy=float(dev[stream]["fov_deg"][1]),
                    resolution=[int(w), int(h)],
                )
    return spec


def apply_fields_of_view(model, robot, prefix=""):
    """Give every camera of the robot in a compiled model the vertical field of view of its device (the robot's own model files and
    the Menagerie models carry rounded or other values)."""
    import mujoco

    for c in ROBOTS[robot]:
        for stream in ("colour", "depth"):
            name = c.get(stream)
            if not name:
                continue
            ci = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, prefix + name)
            if ci >= 0 and not (stream == "depth" and c.get("depth") == c.get("colour")):
                model.cam_fovy[ci] = vertical_fov(robot, name)

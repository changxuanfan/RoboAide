# Robots

Four robots can be used with every task. Each is the manufacturer's model from MuJoCo Menagerie with a short list of documented
changes, and each is commanded through an implementation of the manufacturer's own interface. The code is in
`roboaide/robots/<robot>/`; every number has its source and status (published, from the vendor's source code, derived, set by
this project) in `specs.yaml` there.

| | Stretch 3 (`stretch3`) | TIAGo++ (`tiago_dual`) | RB-Y1 (`rby1a`) | G1 (`g1`) |
|---|---|---|---|---|
| Maker | Hello Robot | PAL Robotics | Rainbow Robotics | Unitree |
| Mass | 24.5 kg | 95 kg | 131 kg | 35 kg |
| Base | two wheels and a caster, differential | four mecanum wheels, moves sideways | two wheels, differential | two legs |
| Body | lift 0 to 1.1 m, telescoping arm 0.52 m, 3-joint wrist | lifting torso, two 7-joint arms | 6-joint torso, two 7-joint arms | 29 joints, two 7-joint arms, waist |
| Hands | one compliant two-finger gripper | two parallel grippers, 16 N | two parallel grippers, 49 N | two three-finger Dex3-1 hands, 10 N |
| Payload | 2 kg | 2 kg per arm | 3 kg per arm | 2 kg per arm, 0.5 kg per hand |
| Head | pan and tilt | pan and tilt | pan and tilt | none: it turns the waist |
| Cameras from the maker | head D435if (colour and depth), head wide-angle (colour), gripper D405 (colour and depth) | head Orbbec Astra S (colour and depth) | none | head D435i (colour and depth) |
| Cameras added by this benchmark | none | a D405 let into each gripper | a D435 on the head, a D405 on each gripper | a D405 at each wrist, in the bracket Unitree publishes for it |
| Interface followed | `stretch_body` | ROS 2 controllers (their semantics; ROS is not run) | `rby1-sdk` commands | Unitree low-level messages; NVIDIA GR00T Decoupled WBC runs the legs |
| Own commands | `native` (methods of `stretch_body`) | `laser_scan`, `home` | `submit`, `cancel`, `ik`, `ft`, `tare`, `set_base_acceleration` | `set_posture`, `set_base_height`, `set_torso_rpy` |

## What a model is given

One tool, `robot`, with an `op` and its `data`. Common to all four:

| `op` | |
|---|---|
| `base_velocity` | velocities in the base frame for a duration |
| `joints` | target positions for a joint group and a duration |
| `gripper` | opening and force of one hand |
| `estop` | press or release the emergency stop |
| `state` | joint positions, velocities and torques, gripper, wrist force where fitted, odometry; no pose in the room |
| `capabilities` | the maker's description: groups, ranges, limits, sensors, safety behaviour |
| `camera_info`, `depth` | intrinsics and pose of a body camera relative to the base; one depth frame saved to the workspace (the distance to the simulation's geometry along each pixel's ray, with the device's nearest distance, error and farthest distance: see Cameras below) |
| `job`, `wait_events`, `stop` | follow or stop a motion started with `wait: false` |
| `action_batch` | several commands started in the same physics step |

## Cameras

Every camera is a real device with that device's field of view, picture proportions and depth behaviour; the numbers are in one
table, `roboaide/robots/cameras.py`, with their sources. A robot's manual lists its cameras and says which ones its maker does
not ship.

| Device | Colour | Depth picture | Depth from | Depth error (rms) at 1 m, 2 m, 4 m |
|---|---|---|---|---|
| Intel RealSense D435 family (head of the Stretch 3, RB-Y1, G1) | 69.4 x 42.5 deg, 854 x 480 | 87 x 58 deg, 424 x 240 | 0.105 m | 1 cm, 4 cm, 16 cm |
| Intel RealSense D405 (hands) | 87 x 58 deg, 854 x 480 | 87 x 58 deg, 424 x 240 | 0.04 m | 2 cm, 8 cm, 32 cm |
| Orbbec Astra S (head of the TIAGo++) | 60 x 49.5 deg, 854 x 640 | 60 x 49.5 deg, 320 x 240 | 0.4 m | 0.3 cm, 1.2 cm, 5 cm |
| Wide-angle head camera of the Stretch 3 | 854 x 534, narrower than the real fisheye lens | none | | |

- Depth is the distance along the optical axis to the first surface. These devices triangulate: they measure a disparity, and
  distance is a constant divided by it. That gives the two ends their different nature:
  - **near: a hard limit.** Nearer than "from" the disparity is outside what the device searches and the pixel has no value
    (NaN). The figure is the maker's for the picture size given (RealSense D400 datasheet, table 4-12; the RealSense pictures
    are the devices' smallest mode, 424 x 240).
  - **far: no limit, a growing error.** A small disparity is still a disparity, so a far surface has a value, a poor one. The
    disparity carries a noise of fixed size: reported = true / (1 + e x true), with e drawn for every pixel (rms 0.01, 0.02 and
    0.003 per metre for the three devices, from the makers' accuracy figures). Near the camera that is an error of e x
    distance^2. A maker's range (0.3 to 3 m, 7 to 50 cm, 0.4 to 2 m) says where the device is good, not where it stops.
  A pixel is also NaN when its ray meets nothing (through a window). The noise is drawn from the episode's seed, the camera and
  the time: a repeated call at the same instant returns the same picture.
- A depth picture is computed on the CPU: about a second with four threads. It is a file for the model's own code, not an image
  sent to the model.
- Not modelled, all of them things a real device shows: missing depth on black, shiny or transparent surfaces; a growing share of
  missing pixels far away (here every surface has a value: the far field is optimistic in how much it covers, not in how exact
  it is); the band without depth at the left edge of a stereo picture, which widens as things come near; the shadow beside a
  near thing; scattered dropouts. The Astra S beyond 4.2 m follows the rule above without a measurement behind it.
- Which way up a picture is. A head camera's picture is upright; the Stretch 3's head camera is mounted on its side on the real
  robot, so its upright picture is taller than wide (480 x 854). A camera that moves with a hand (the gripper camera of the
  Stretch 3, the hand cameras of the other three) can be at any angle: its picture, colour and depth alike, is turned by quarter
  turns to the one nearest to upright at the moment it is taken, so it is 854 x 480 or 480 x 854 and never lies on its side or
  upside down. What is left of the tilt (up to 45 degrees) is given with every picture: `turned_quarters` and
  `up_in_picture_deg` in the results of `look`, `depth` and `camera_info`. "Up" is against gravity; for a camera looking within
  25 degrees of straight down or up it is the robot's forward direction. Quarter turns lose nothing and keep the intrinsics
  simple; a model that wants an exactly level picture can rotate it in its own code.
- The G1's wrist cameras follow Unitree's bracket: beside the wrist on the side of the middle finger, looking past the hand.

The episode adds `look` (images from the robot's own cameras, rendered with the robot's view preset `presets.AGENT`: the long side 854 pixels (854 x 480 for a 16:9 camera), 6 samples denoised, JPEG quality 85, about 55 KB each, at most four per call), `wait`, `report`, `run_code`
(Python in a sandbox, with network and a GPU, without access to the simulation) and `done`. The exact texts are in
`benchmark/public.md`.

There is no skill, no planner and no obstacle avoidance: a model moves joints, the base and the hands. The robot does not slow down
or stop near the resident by itself. The base position a model can read is odometry relative to the start (wheel odometry on the
three wheeled robots; on the G1 the exact simulated pose, because its controller has no estimator of its own).

## What each robot reaches

Before release each robot's arm was placed, without collision, at one to four of the places each task needs (the cup, the call
button on the floor, the thermometer dock, ...). The lists of places were not identical for the four robots, and a place reached is
not a task done.

| Task | Robots that reached every place tried |
|---|---|
| `asleep-tv-ac-ceiling` | TIAGo++, RB-Y1 |
| `breakfast-table-cabinet` | TIAGo++, RB-Y1 |
| `call-button-blocked` | Stretch 3, RB-Y1 |
| `fetch-cup-right-hand` | all four |
| `find-glasses-empty-case` | TIAGo++, RB-Y1 |
| `forehead-temperature-fever` | RB-Y1 (the thermometer's dock is on a shelf 1.70 m high) |
| `morning-curtain-bed-glasses` | all four |
| `night-oxygen-heater` | TIAGo++, RB-Y1 |
| `spilled-tea-kettle` | TIAGo++ |
| `tidy-bedside-replace-tissues` | TIAGo++, RB-Y1, G1 |
| `walk-to-window-folded-walker` | Stretch 3, TIAGo++, RB-Y1 |
| `wheelchair-out-the-door` | Stretch 3, RB-Y1, G1 |

The G1 reaches least: nothing above 1.7 m, nothing on the floor lower than about 4 cm from above, and it can neither walk nor turn
while squatting. Its `capabilities` list these limits.

## Tests

`tests/unit/robots/` checks each model against its specification (mass, joint ranges, payload, gripper force, base speed), each
interface against the maker's documented behaviour, and in the whole room every command, hostile arguments, and killing and
resuming an episode. See [testing.md](testing.md).

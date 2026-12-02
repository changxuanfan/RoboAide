"""Manufacturer parameters of Stretch 3, copied from robot_params_SE3.py of stretch_body (nominal values); the patches and the
interface layer take their numbers from here.

The comment after each number gives source and status (the same terms as stretch3/specs.yaml):
    vendor_source  stretch_body source code (https://github.com/hello-robot/stretch_body/tree/master/body/stretch_body)
    published      manufacturer documentation (http://docs-arch.hello-robot.com/0.3/hardware/hardware_guide_stretch_3/)
    derived        derived, with the method next to it
    model          value of the Menagerie model author
    project        set by the project (the manufacturer gives none and none can be derived)
"""
import math
import os

import yaml

from roboaide.paths import ROOT, THIRD_PARTY
MENAGERIE_XML = os.path.join(THIRD_PARTY, "mujoco_menagerie/hello_robot_stretch_3/stretch.xml")


def specs():
    """This robot's specs.yaml: (the robot section, the gripper section)."""
    s = yaml.safe_load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "specs.yaml")))
    return s["robot"], s["gripper"]


D2R = math.pi / 180.0

# ---------------------------------------------------------------------------------------------- whole robot
MASS_KG = 24.5              # published: hello-robot.com product page "Weight 24.5 Kg. Size 33x34x141 cm" (see also the launch coverage in IEEE Spectrum and The Robot Report).
                            # The spec sheet's 23.7 is the model value (status: model); the patch adds 0.8 kg to the base to reach 24.5 (the battery is in the base)
FOOTPRINT_M = (0.33, 0.34)  # published: as above, 33 × 34 cm
HEIGHT_M = 1.41             # published: as above, 141 cm

# ---------------------------------------------------------------------------------------------- base (stretch_body base)
BASE = dict(
    wheel_diameter_m=0.1016,            # vendor_source
    wheel_separation_m=0.3153,          # vendor_source
    gr=3.8,                             # vendor_source: gear ratio from motor to wheel
    motion=dict(slow=(0.04, 0.06), default=(0.12, 0.12), fast=(0.25, 0.25), max=(0.30, 0.30)),   # vendor_source: (vel_m, accel_m)
    contact_thresh=dict(translate_default=60.0, rotate_default=60.0, translate_max=100.0, rotate_max=100.0),   # vendor_source, effort_pct
    enable_guarded_mode=0,              # vendor_source: enable_guarded_mode of hello-motor-left/right-wheel is 0 - the wheels' current-threshold stop is off by default
    force_N_per_A=21.18,                # vendor_source (marked Legacy in the source): per wheel
    iMax=4.4,                           # vendor_source: hello-motor-*-wheel iMax_pos
    sentry=dict(limit_vel_m=0.1, limit_accel_m=0.15, max_arm_extension_m=0.03, max_lift_height_m=0.3, min_wrist_yaw_rad=2.54),   # vendor_source: sentry_max_velocity
)
BASE["wheel_force_max_n"] = BASE["force_N_per_A"] * BASE["iMax"]                                   # derived: 21.18 N/A × 4.4 A = 93.2 N (at the rim of each wheel)
BASE["wheel_torque_max_nm"] = BASE["wheel_force_max_n"] * BASE["wheel_diameter_m"] / 2             # derived: 4.73 N·m
# Wheel rotor inertia: Menagerie gives armature 0.1 kg·m², which at the base is like 39 kg extra per wheel (0.1 / 0.0508²), so the robot
# feels like 100 kg when pushed or hit. Derived from the typical rotor inertia of a 1.26 N·m class two-phase stepper (2-5e-5 kg·m²) ×
# gear ratio² 3.8², taking 4e-4. derived
WHEEL_ARMATURE = 4e-4

# ---------------------------------------------------------------------------------------------- lift, telescoping arm (stretch_body prismatic_joint)
LIFT = dict(
    range_m=(0.0, 1.10),                # vendor_source
    motion=dict(slow=(0.05, 0.05), default=(0.11, 0.2), fast=(0.13, 0.25), max=(0.15, 0.3)),       # vendor_source
    contact_thresh_default=(-15.0, 70.0), contact_thresh_max=(-100.0, 100.0),                       # vendor_source, effort_pct
    i_feedforward=1.2,                  # vendor_source (A)
    force_N_per_A=75.0,                 # vendor_source (Legacy)
    iMax=4.4,                           # vendor_source
    enable_guarded_mode=1,              # vendor_source
    pinion_t=12, belt_pitch_m=0.005,    # vendor_source: 0.06 m per revolution
)
LIFT["force_max_n"] = LIFT["force_N_per_A"] * LIFT["iMax"]          # derived: 75 × 4.4 = 330 N. Cross-check: holding torque 1.9 N·m / rated 2.8 A ÷ (0.06 m / 2π) = 71 N/A
ARM = dict(
    range_m=(0.0, 0.52),                # published / vendor_source
    motion=dict(slow=(0.05, 0.05), default=(0.14, 0.14), fast=(0.3, 0.3), max=(0.4, 0.4)),          # vendor_source
    contact_thresh_default=(-55.0, 55.0), contact_thresh_max=(-90.0, 90.0),                         # vendor_source
    i_feedforward=0.0,                  # vendor_source
    force_N_per_A=55.9,                 # vendor_source (Legacy)
    iMax=4.4,                           # vendor_source
    enable_guarded_mode=1,              # vendor_source
    gr_spur=3.875, chain_pitch=0.0167, chain_sprocket_teeth=10,         # vendor_source: 0.0431 m per motor revolution
)
ARM["force_max_n"] = ARM["force_N_per_A"] * ARM["iMax"]             # derived: 55.9 × 4.4 = 246 N. Cross-check: 1.26 N·m / 2.8 A × 2π / 0.0431 m = 65.6 N/A
PAYLOAD_KG = 2.0                        # published: Recommended Max payload

# ---------------------------------------------------------------------------------------------- wrist, head, gripper (Dynamixel)
# motion: (vel rad/s, accel rad/s²), vendor_source. range_deg: published (hardware guide). stall_torque_nm, no_load_rpm: ROBOTIS e-manual 12 V. gr: vendor_source
# The servo torque-speed characteristic (DC motor: τ = τ_stall × (1 - ω/ω0)) is represented by joint damping = stall torque / no-load speed, derived.
# Some of the manufacturer's max presets exceed the servo no-load speed (wrist yaw 6 rad/s versus 70 rpm / 2.4 = 3.05 rad/s; head
# pan 7 rad/s versus 61 rpm = 6.4 rad/s); the real robot cannot reach them either
DXL = dict(
    wrist_yaw=dict(range_deg=(-76.0, 256.0), servo="XC430-W240-T", stall_torque_nm=1.9, no_load_rpm=70, gr=2.4,
                   motion=dict(slow=(0.75, 1.5), default=(2.0, 3.0), fast=(2.5, 5.0), max=(6.0, 10.0)), stall=(20.0, 1.0, 0.1)),
    wrist_pitch=dict(range_deg=(-90.0, 20.0), servo="XM540-W270-T", stall_torque_nm=10.6, no_load_rpm=30, gr=1.0,
                     motion=dict(slow=(1.0, 4.0), default=(2.0, 6.0), fast=(2.0, 8.0), max=(3.0, 10.0)), stall=(25.0, 5.0, 0.1)),
    wrist_roll=dict(range_deg=(-172.5, 172.5), servo="XM430-W350-T", stall_torque_nm=4.1, no_load_rpm=46, gr=1.0,
                    motion=dict(slow=(1.0, 4.0), default=(2.0, 8.0), fast=(3.0, 10.0), max=(4.5, 12.0)), stall=(25.0, 2.0, 0.1)),
    # head: the guide names the two servos XL430-W250-T and XC430-W240-T without saying which drives which axis; taken from the Stretch 2 layout (pan XL430, tilt XC430), derived
    head_pan=dict(range_deg=(-234.0, 112.0), servo="XL430-W250-T", stall_torque_nm=1.5, no_load_rpm=61, gr=1.0,
                  motion=dict(slow=(1.0, 4.0), default=(3.0, 8.0), fast=(5.0, 10.0), max=(7.0, 14.0)), stall=(20.0, 1.0, 0.1)),
    # tilt: the guide says -25° to 90°, counting downwards as positive; in stretch_body downwards is negative (flip_encoder_polarity=1,
    # range_t [1775, 3150] converts to -97° to +24°), and in the model downwards is negative too, hence (-90, 25) here
    head_tilt=dict(range_deg=(-90.0, 25.0), servo="XC430-W240-T", stall_torque_nm=1.9, no_load_rpm=70, gr=1.0,
                   motion=dict(slow=(1.0, 4.0), default=(3.0, 8.0), fast=(5.0, 10.0), max=(7.0, 14.0)), stall=(20.0, 1.0, 0.1)),
)
for _k, _v in DXL.items():
    _v["range_rad"] = (_v["range_deg"][0] * D2R, _v["range_deg"][1] * D2R)
    _v["torque_max_nm"] = _v["stall_torque_nm"] * _v["gr"]           # derived: servo stall torque × gear ratio (wrist yaw 1.9 × 2.4 = 4.56)
    _v["no_load_rad_s"] = _v["no_load_rpm"] * 2 * math.pi / 60 / _v["gr"]   # no-load speed of the joint
    _v["damping"] = _v["torque_max_nm"] / _v["no_load_rad_s"]                # joint damping equivalent to the back EMF

GRIPPER = dict(
    servo="XL430-W250-T", stall_torque_nm=1.5,             # gripper section of specs.yaml
    zero_t=3279, range_t=(0, 9102),                        # vendor_source: 0 is fingertips just touching, range_t[0] is -100 (fully closed)
    open_aperture_m=0.09, open_robotis=70.0,               # vendor_source: calibration point of GripperConversion - opening 0.09 m at command 70 (linear)
    finger_length_m=0.171,                                 # vendor_source
    motion=dict(slow=(3.0, 4.0), default=(6.0, 10.0), fast=(8.0, 10.0), max=(20.0, 20.0)),   # vendor_source, servo rad/s
    stall_max_effort=20.0, stall_max_time=0.5, stall_min_vel=0.1, stall_backoff=2.0,          # vendor_source
    overload_sentry=False,                                 # off by default in this project (overload_sentry.project_default in the gripper section of specs.yaml: the
                                                           # hardware capability of 33 N counts, the controller's default limit is
                                                           # recorded separately). To switch on:
                                                           # native.set_sentry('stretch_gripper_overload', True)
    overload_sentry_vendor_default=True,                   # vendor_source: robot_sentry.stretch_gripper_overload = 1 (on by default for the manufacturer)
    grip_force_max_n=33.0,                                 # gripper section of specs.yaml (derived: 2 kg, pad friction 0.6)
)
GRIPPER["ticks_per_pct"] = (GRIPPER["zero_t"] - GRIPPER["range_t"][0]) / 100.0               # 32.79
GRIPPER["pct_per_rad"] = 4096.0 / (2 * math.pi) / GRIPPER["ticks_per_pct"]                   # 19.9: percentage points per servo radian
GRIPPER["pct_max_open"] = (GRIPPER["range_t"][1] - GRIPPER["zero_t"]) / GRIPPER["ticks_per_pct"]   # 177.6: the 'open' pose of stretch_body
GRIPPER["aperture_per_pct"] = GRIPPER["open_aperture_m"] / GRIPPER["open_robotis"]            # 0.0012857 m


def gripper_pct_to_aperture(pct):
    """stretch_body GripperConversion: opening = 0.09 / 70 × command (linear; negative means closed past contact, opening recorded as 0)."""
    return max(0.0, GRIPPER["aperture_per_pct"] * pct)


def gripper_aperture_to_pct(aperture_m):
    return aperture_m / GRIPPER["aperture_per_pct"]


# ---------------------------------------------------------------------------------------------- cameras (published ones with their source; the others marked project)
CAMERAS = {
    "d435i_camera_rgb": dict(model="Intel RealSense D435if (colour)", hfov_deg=69.0, vfov_deg=42.0, resolution=(1920, 1080), status="published",
                             source="Intel RealSense D400 series datasheet: RGB 69° × 42°, 1920 × 1080"),
    "d435i_camera_depth": dict(model="Intel RealSense D435if (depth)", hfov_deg=87.0, vfov_deg=58.0, resolution=(1280, 720), depth_range_m=(0.3, 3.0), status="published",
                               source="Intel D435if product page: depth 87° × 58°, 1280 × 720, ideal range 0.3-3 m"),
    "nav_camera_rgb": dict(model="Arducam B0385 + LK001 wide-angle lens", hfov_deg=None, vfov_deg=74.0, resolution=(1280, 800), status="project",
                           source="sensor OV9782 1280 × 800 (Arducam B0385 datasheet); the field of view of the LK001 wide-angle lens was not found, the vertical field of view of 74° is taken from the Menagerie model"),
    "d405_rgb": dict(model="Intel RealSense D405 (colour)", hfov_deg=87.0, vfov_deg=58.0, resolution=(1280, 720), status="published",
                     source="RealSense D405 product page: 87° × 58°, 1280 × 720, ideal range 7-50 cm"),
    "d405_depth": dict(model="Intel RealSense D405 (depth)", hfov_deg=87.0, vfov_deg=58.0, resolution=(1280, 720), depth_range_m=(0.07, 0.5), status="published",
                       source="as above"),
}

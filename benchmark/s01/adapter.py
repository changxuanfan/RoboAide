"""S01 (a single room in a care home) for the benchmark framework: name tables, named frames and regions, the resident adapter, build().

The room is benchmark/s01/room.py; the resident is the passive physical body of roboaide/resident/person.py (he does not act or speak).
The frames, regions, levels and parking spots registered here belong next to the scene data (with the behaviour bindings in
benchmark/s01/bindings.py) once the scene is stable. Their numbers come from the layout constants of benchmark/s01/room.py or are measured
in the model; task files only use the names.

Robot (options["robot"]):
  "standin" (default)                  roboaide.harness.stand_in.ScriptedRobot, two mocap boxes; tool profiles standin_skills / camera_skills. Tests only.
  g1 / stretch3 / tiago_dual / rby1a   the four robots through the one robot tool (robots/tool_layer.py). Sleeping of resting bodies is on
                                       by default on this path (sim_speed.setup, tolerance 5e-3), stepping with sim_speed.step.
"""
import os
from math import acos, degrees

import mujoco
import numpy as np

from roboaide.harness.backend import MujocoBackend, Registry
from roboaide.harness.stand_in import ScriptedRobot
from roboaide.physics import speed as sim_speed
from roboaide.resident.person import Resident

from . import setups

SCENE_STATES = ["lying", "semi", "edge", "armchair", "wheelchair"]
POSTURES = ["floor"] + SCENE_STATES          # what resident.Resident.current_posture() can read from the body
OBJECTS = ["bedside_table", "blanket_fold", "bowl", "call_button", "chopstick0", "chopstick1", "glasses_case_hard", "hanger_empty", "lidded_cup", "overbed_table",
           "pill_organizer", "pillow", "pill_bottle", "pill_bottle_small", "plate_small", "remote_tv", "spoon", "tray", "walker", "wheelchair", "wooden_stool",
           # used by the tasks tidy-bedside, bedtime and asleep-tv-ac
           "in_pedal_bin_05_tissue_used_2", "in_wastebasket_rubbish_00_paper_cup_crushed", "in_pedal_bin_04_tissue_used_1", "eyeglasses", "remote_ac", "wastebasket",
           "beanie", "forehead_thermometer", "forehead_thermometer_dock", "glasses_case", "empty_blister",
           "wheelchair_cushion", "briefcase", "paper_ball0", "paper_ball1", "paper_ball2",
           "kept_in_desk_drawer_left_03_pencil_blue", "slipper_left", "slipper_right"]
FIXTURES = ["bed", "armchair", "desk", "wardrobe_white", "cube_cabinet", "tv_shelf", "tv"]
# places the stand-in robot can go to (x, y, heading deg): where the robot stands, at a distance from the bed edge
ROBOT_PLACES = {"door": (0.9, 1.9, 180.0), "room_center": (1.2, 0.6, 180.0), "bed_north": (-0.75, 0.75, -90.0), "bed_foot": (1.15, -0.5, 180.0),
                "bedside_table": (-0.75, -1.75, 180.0), "window_table": (0.95, -1.9, 180.0), "aisle_north": (0.45, 1.25, -90.0)}


NAMES = dict(
    objects=OBJECTS, object_prefixes=["hung_"], fixtures=FIXTURES,
    frames=["bedside_table/top", "bed/side", "bed/right_side", "bedside_table/near_bed", "tray/top", "floor/bed_north", "dock/overbed_table_parked",
            "bedside_table/spot_se", "bedside_table/spot_s", "bedside_table/spot_sw", "floor/bed_south_pendant", "floor/bed_south_table",
            "floor/wheelchair_route_stool", "floor/wheelchair_route_bag", "floor/walker_route_paper", "floor/walker_route_slipper",
            "floor/transfer_stool_park", "floor/transfer_left_slipper", "floor/transfer_right_slipper", "floor/heater_by_concentrator"],
    regions=["floor/north_aisle", "floor/bed_south_table_block", "floor/wheelchair_approach", "floor/bed_transfer",
             "floor/entry_door", "floor/bath_door", "corridor/wheelchair", "bed/over_lap", "wastebasket/inside", "pedal_bin/inside"],
    levels={"bed_backrest": ["flat", "semi"]}, places=sorted(ROBOT_PLACES) + ["window", "bed_north", "armchair_front", "door", "room_center"],
    postures=POSTURES, scene_states=SCENE_STATES, tool_profiles=[ScriptedRobot.PROFILE, "camera_skills", "standard", "oracle"],
    obs_prefixes=["@", "call", "wheelchair_brake_", "lidded_cup.", "lidded_cup_lid.", "pill_organizer.", "door_", "wardrobe_door_", "switch_", "lamp_", "ceiling_", "bed_head_light.", "tv.", "ac.",
                  "overbed_table_lift.", "hang_", "radiator.", "clock_", "eket_door.", "desk_door.", "pedal_bin.", "bath_light.", "hygrometer.", "thermometer.", "thermo.", "glucometer.", "curtain_",
                  "glasses_case.", "glasses_case_in.", "bedside_drawer_top.", "wheelchair.", "overbed_table_brake",
                  "walker_latch_left.", "walker_latch_right."])
OBJECTS.extend(['pillbox_rotary',
 'hearing_aid_case',
 'hearing_aid_left',
 'hearing_aid_right',
 'keypad_phone',
 'oxygen_concentrator',
 'oxygen_humidifier_bottle',
 'nasal_cannula',
 'fan_heater',
 'water_bottle',
 'thermos_flask',
 'thermos_flask_cork',
 'thermos_flask_cap',
 'enamel_mug_lidded',
 'enamel_mug_lid',
 'kettle',
 'towel_crumpled',
 'b01d_fruit_bag',
 'mop',
 'mop_bucket'])
NAMES['frames'].extend(['bedside_table/top_drawer_hearing_case',
 'bedside_table/top_drawer_hearing_l',
 'bedside_table/top_drawer_hearing_r',
 'bedside_table/hearing_aid_by_cup',
 'fan_heater/base'])
NAMES['regions'].extend(['floor/armchair_spill'])
NAMES['obs_prefixes'].extend(['pillbox_day.',
 'pillbox_pills.',
 'hearing_case.',
 'hearing_case_slots.',
 'oxy.',
 'oxy_tube.',
 'heater.',
 'thermos.',
 'thermos_cork.',
 'thermos_cap.',
 'kettle.',
 'mug.',
 'mop.',
 'night_light.',
 'bedside_drawer_'])
NAMES['levels'].update({'oxygen_concentrator_knob': ['one_lpm'], 'fan_heater_mode': ['off', 'fan', 'low', 'high']})

setups.Glasses.register_names(NAMES)
setups.Bedside.register_names(NAMES)

# display names of the objects (the stand-in robot's test-only observe lists them)
LABELS = {
    "lidded_cup": "lidded cup", "glasses_case_hard": "glasses case", "pill_organizer": "pill organizer", "pill_bottle_small": "pill bottle on the windowsill",
    "pill_bottle": "pill bottle", "call_button": "call button", "remote_tv": "TV remote", "spoon": "spoon", "bowl": "bowl", "plate_small": "small plate",
    "tray": "tray", "chopstick0": "chopstick", "chopstick1": "chopstick", "tissue_box": "tissue box", "lamp_bedside": "bedside lamp",
    "walker": "walker", "wheelchair": "wheelchair", "cane": "cane", "keypad_phone": "mobile phone", "pillow": "pillow", "blanket_fold": "folded blanket",
    "bedside_table": "bedside table", "overbed_table": "overbed table", "wooden_stool": "wooden stool", "eyeglasses": "reading glasses",
    "newspaper": "newspaper", "hung_": "hanging clothes", "hanger_empty": "empty hanger", "water_bottle": "bottled water", "thermos": "thermos flask",
    "napkin": "napkin", "cushion": "cushion", "slipper": "slipper", "pack_": "boxed item",
}


class S01Backend(MujocoBackend):
    MOBILITY_OBS = ("@s01.hat_on_head", "@s01.walker_docked", "@s01.walker_trip_clear",
                    "@s01.walker_unfolded", "@s01.walker_latches_engaged", "@s01.wheelchair_travelled",
                    "@s01.wheelchair_stopped", "@s01.wheelchair_outside", "@s01.wheelchair_transfer_heading_deg",
                    "@s01.transfer_path_clear", "@s01.wheelchair_peak_tilt_deg")
    wheelchair_peak_tilt_deg = 0.0
    bed_service = None

    def configure_bed_service(self, request):
        from benchmark.s01.bed_service import BedService
        self.bed_service = BedService(request)
        self.scene_parts = dict(self.scene_parts or {}, bed_service=self.bed_service)

    def step(self):
        super().step()
        if getattr(self, "capture_only", False):
            return
        if self.bed_service is not None:
            self.bed_service.sample(self)
        if self.resident_state()["posture"] == "wheelchair":
            start = self.objects["wheelchair"]["qadr"]
            qx, qy = self.data.qpos[start + 4:start + 6]
            up = 1. - 2. * (qx*qx + qy*qy)
            angle = degrees(acos(min(1., max(-1., up))))
            self.wheelchair_peak_tilt_deg = max(self.wheelchair_peak_tilt_deg, angle)

    def jitter_candidates(self, exclude, max_mass):
        # Jittering things independently would pry apart stacks in drawers, move containers that hold things, or slide small items
        # off the edge of their support. Only loose objects standing on the floor and carrying nothing else are jittered.
        candidates = super().jitter_candidates(exclude, max_mass)
        supporting = set()
        floor_items = set()
        for name in self.objects:
            support, gap = self.support(name)
            if -.003 <= gap <= .006:
                if support == "floor":
                    floor_items.add(name)
                else:
                    supporting.add(support)
        # Nothing inside a bin either. The wastebasket's paper balls lie on its thin bottom close to the floor and read as
        # standing on the floor; jittered on their own they were pushed 2.3-2.6 mm into the crushed cup beside them
        inside = set()
        for reg in ("wastebasket/inside", "pedal_bin/inside"):
            R = self.reg.regions.get(reg)
            if not R:
                continue
            if R.get("body"):
                bid = self.model.body(R["body"]).id
                p0, Rm = self.data.xpos[bid], self.data.xmat[bid].reshape(3, 3)
            else:                                     # a region in world coordinates (the pedal bin is fixed)
                p0, Rm = np.zeros(3), np.eye(3)
            for name in candidates:
                q = Rm.T @ (self.data.xpos[self.objects[name]["body"]] - p0)
                if np.all(q >= np.array(R["lo"])) and np.all(q <= np.array(R["hi"])):
                    inside.add(name)
        return [name for name in candidates if name in floor_items and name not in supporting and name not in inside]

    def obs_keys(self):
        keys = set(super().obs_keys()) | set(self.MOBILITY_OBS)
        if self.bed_service is not None:
            keys.update(self.bed_service.readings)
        if hasattr(self, "direct_pour"):
            keys.update((setups.WaterService.DIRECT_POUR, setups.WaterService.CUP_SUPPORTED))
        return sorted(keys)

    def mark_initial(self):
        super().mark_initial()
        if self.bed_service is not None:
            self.bed_service.begin(self)
        self._wheelchair_start_xy = self.data.xpos[self.objects["wheelchair"]["body"], :2].copy()
        self.wheelchair_peak_tilt_deg = 0.0

    def obs(self, key):
        if self.bed_service is not None and key in self.bed_service.readings:
            return self.bed_service.readings[key]
        if key == "@s01.wheelchair_peak_tilt_deg":
            return self.wheelchair_peak_tilt_deg
        if key == setups.WaterService.DIRECT_POUR:
            return getattr(self, "direct_pour", None)
        if key == setups.WaterService.CUP_SUPPORTED:
            return setups.WaterService.cup_supported(self) if hasattr(self, "direct_pour") else None
        if key == "@s01.hat_on_head":
            return bool(self.resident.hat_on_head())
        if key == "@s01.walker_docked":
            return setups.Mobility.walker_in_front(self)
        if key == "@s01.walker_trip_clear":
            return setups.Mobility.walker_path_clear(self)
        if key == "@s01.walker_unfolded":
            read = super().obs
            sides = [read(f"walker_latch_{side}.unfolded") for side in ("left", "right")]
            if all(state is not None for state in sides):
                return all(sides)
            angles = [self.data.joint(f"walker_{side}_fold").qpos[0] for side in ("left", "right")]
            return bool(np.all(np.abs(angles) <= np.radians(5.0)))
        if key == "@s01.walker_latches_engaged":
            read = super().obs
            locks = [read(f"walker_latch_{side}.locked") for side in ("left", "right")]
            if all(v is None for v in locks):          # the walker asset has no fold-lock joints: unfolded is the locked state
                return self.obs("@s01.walker_unfolded")
            return all(v is True for v in locks)
        if key == "@s01.wheelchair_travelled":
            start = getattr(self, "_wheelchair_start_xy", None)
            current = self.data.xpos[self.objects["wheelchair"]["body"], :2]
            return start is not None and np.linalg.norm(current - start) >= 0.20
        if key == "@s01.wheelchair_stopped":
            chair = self.objects["wheelchair"]
            speed = self.data.qvel[chair["dadr"]:chair["dadr"] + 6]
            return np.linalg.norm(speed[:3]) < 0.02 and np.linalg.norm(speed[3:]) < 0.05
        if key == "@s01.wheelchair_outside":
            from benchmark.s01 import room
            lo, _ = self.aabb("wheelchair")
            return lo[1] > room.Y[1] + room.TW
        if key == "@s01.wheelchair_transfer_heading_deg":
            _, rotation = self.pose("wheelchair")
            return float(np.degrees(np.arctan2(abs(rotation[1, 1]), abs(rotation[0, 1]))))
        if key == "@s01.transfer_path_clear":
            return setups.Mobility.transfer_path_clear(self)
        return super().obs(key)


class ResidentPort:
    """The framework's view of the passive resident (roboaide.resident.person.Resident): state and contact read-outs only."""
    body_contact = True                    # his body collides with the robot through the engine: contact forces are measurable

    def __init__(self, res):
        self.R = res
        self.worn_hat = None

    def after_physics(self):
        self.R.after_physics()

    def capture_state(self):
        return dict(self.R.body._w)

    def restore_state(self, state):
        self.R.body.update_shape(force=True, saved=state)

    def state(self):
        return self.R.state()

    def proximity(self):
        return self.R.proximity()

    def set_robot_geoms(self, ids):
        self.R.set_robot_geoms(ids)

    def contact_parts(self):
        """{geom id: bone name} of his collision shapes: the backend sums the robot's contact force per part from these."""
        return dict(self.R.parts)

    @property
    def human(self):
        return self.R.h

    @property
    def eyes_closed(self):
        """Asleep at the opening: rendered with closed eyes (appearance only; render/hair_strands.with_eyes)."""
        return self.R.asleep

    def frame(self, name):
        """Anchors that follow his body: resident/head, resident/chest, bed/side (bed surface at his left)."""
        from benchmark.s01 import room
        st = self.R.state()
        if name == "resident/head":
            return np.asarray(st["head"], float), np.eye(3)
        if name == "resident/chest":
            return (np.asarray(st["shoulders"]["L"], float) + np.asarray(st["shoulders"]["R"], float)) / 2, np.eye(3)
        if name == "bed/side":
            p = np.asarray(st["pos"], float)
            return np.array([p[0] + 0.12, float(np.clip(p[1] + 0.30, room.BED_Y - 0.36, room.BED_Y + 0.36)), room.BED_TOP + 0.05]), np.eye(3)
        return None

    def wear_hat_now(self, obj):
        from roboaide.resident import person
        person.place_hat(self.R, obj)
        self.worn_hat = obj

    def hat_on_head(self):
        from roboaide.resident import person
        return self.worn_hat is not None and person.hat_on_head(self.R, self.worn_hat)


def registry(model, data):
    from benchmark.s01 import room
    from benchmark.s01.devices import specs
    r = Registry()
    bed_y, bed_top = room.BED_Y, room.BED_TOP
    def near_bed(b):                                       # the corner of the bedside table top next to the bed and his upper body (7 cm margin)
        lo, hi = b.aabb("bedside_table")
        return np.array([hi[0] - 0.07, hi[1] - 0.07, hi[2]]), np.eye(3)

    def right_side(b):                                     # bed surface at his right (south side of the bed); his left is ResidentPort's bed/side
        p = b.resident_state()["pos"]
        return np.array([p[0] + 0.12, float(np.clip(p[1] - 0.30, bed_y - 0.36, bed_y + 0.36)), bed_top + 0.05]), np.eye(3)
    r.frames = {"floor/bed_north": lambda b: (np.array([-0.3, bed_y + 0.95, 0.0]), np.eye(3)), "bed/right_side": right_side, "bedside_table/near_bed": near_bed,
                "floor/bed_south_pendant": lambda b: (np.array([0.0, -1.336, 0.0]), np.eye(3)),
                "floor/bed_south_table": lambda b: (np.array([0.0, -1.365, 0.0]), np.eye(3)),
                "floor/wheelchair_route_stool": lambda b: (np.array([-0.30, 0.90, 0.0]), np.eye(3)),
                "floor/wheelchair_route_bag": lambda b: (np.array([-0.12, 1.20, 0.0]), np.eye(3)),
                "floor/walker_route_paper": lambda b: (np.array([-0.30, 0.70, 0.0]), np.eye(3)),
                "floor/walker_route_slipper": lambda b: (np.array([0.44, 0.94, 0.0]), np.eye(3)),
                "floor/transfer_stool_park": lambda b: (np.array([0.96, 1.10, 0.004]), np.eye(3)),
                "floor/transfer_left_slipper": lambda b: (np.array([-0.54, -1.67, 0.0]), np.eye(3)),
                "floor/transfer_right_slipper": lambda b: (np.array([-0.26, -1.67, 0.0]), np.eye(3)),
                # the floor by the bed head, in the corner between the bed and the bedside table: 0.67 m from the oxygen
                # concentrator (where a carer put the fan heater to warm him); clear of the robot's stand at bedside_table
                "floor/heater_by_concentrator": lambda b: (np.array([-0.92, -1.30, 0.0]), np.eye(3)),
                "dock/overbed_table_parked": lambda b: (np.array([room.TABLE[0], room.TABLE[1], 0.75]), np.eye(3))}
    r.aliases = {"quilt": "bed", "altquilt": "bed", "bed_sheet": "bed", "sheet": "bed", "mattress": "bed", "pillow": "bed"}
    # the aisle from the north side of the bed to the middle of the room (on his way from the bed edge to the middle of the room and
    # the door); the space above his thighs (where the overbed table top should go)
    r.regions = {"floor/north_aisle": dict(lo=[-0.15, bed_y + 0.60, 0.0], hi=[0.65, bed_y + 1.30, 0.12]),
                 "floor/bed_south_table_block": dict(lo=[-0.48, -1.85, 0.0], hi=[0.48, -0.88, 1.25]),
                 "floor/wheelchair_approach": dict(lo=[-0.65, 0.65, 0.0], hi=[0.25, 1.48, 1.2]),
                 "floor/bed_transfer": dict(lo=[-0.95, -0.03, 0.0], hi=[0.55, 0.65, 1.2]),
                 "floor/entry_door": dict(lo=[0.65, 1.80, 0.0], hi=[1.60, 2.85, 1.2]),
                 "floor/bath_door": dict(lo=[-1.80, 1.42, 0.0], hi=[-0.95, 2.62, 1.2]),
                 "bed/over_lap": dict(lo=[-0.95, bed_y - 0.45, bed_top + 0.15], hi=[0.05, bed_y + 0.45, bed_top + 0.75])}
    r.regions["floor/armchair_spill"] = dict(lo=[-0.954361, 0.55, 0.0], hi=[-0.454361, 1.05, 0.12])
    # Judged by the centre of the wheelchair. At least 0.70 m beyond the outer face of the door wall, so the whole chair is past the
    # threshold; a margin on the north side as well.
    outside = room.Y[1] + room.TW
    r.regions["corridor/wheelchair"] = dict(lo=[room.DOOR["x"][0], outside + 0.70, 0.0],
                                           hi=[room.DOOR["x"][1], outside + 1.20, 1.2])
    r.levels = {"bed_backrest": {"flat": 0.0, "semi": float(room.SEMI_DEG)}}
    r.levels["oxygen_concentrator_knob"] = {"one_lpm": specs.OXYGEN_KNOB_DEG / specs.OXYGEN_FLOW_FULL_LPM}
    r.levels["fan_heater_mode"] = {"off": 0.0, "fan": 50.0, "low": 100.0, "high": 150.0}     # the mode knob's stops (bindings_heater)
    r.places = dict(ROBOT_PLACES)
    # Without a bed handset in the scene the stand-in sets the target of the backrest hold actuator directly, like holding the
    # handset key
    r.devices = {"bed_handset": dict(actuator="bed_backrest_hold", joint="bed_backrest", levels=r.levels["bed_backrest"], rate_deg_s=6.0)}
    import mujoco
    keys = {k: f"bed_handset_key_backrest_{k}" for k in ("up", "down")}
    # the scene has a real handset (behaviour bed_control): the stand-in presses its keys instead of setting the actuator
    if all(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j) >= 0 for j in keys.values()):
        r.devices["bed_handset"]["keys"] = keys
    r.docks = {"overbed_table": {"parked": tuple(room.TABLE), "across_bed": (-0.45, bed_y)}}
    r.labels = dict(LABELS)
    r.place_frames = ["bedside_table/top", "bedside_table/near_bed", "bed/side", "bed/right_side", "tray/top", "floor/bed_north", "bedside_table/spot_se", "bedside_table/spot_s"]

    def top_spot(dx, dy):                                  # placing spots on the bedside table top: relative to the lower south-west corner of its bounding box, top height = lo.z + 0.888
        def f(b):
            lo, hi = b.aabb("bedside_table")
            return np.array([lo[0] + dx, lo[1] + dy, lo[2] + 0.888]), np.eye(3)
        return f
    r.frames["bedside_table/spot_se"] = top_spot(0.412, 0.072)
    r.frames["bedside_table/spot_s"] = top_spot(0.302, 0.052)
    r.frames["bedside_table/spot_sw"] = top_spot(0.117, 0.032)
    hearing_positions = {
        "top_drawer_hearing_case": [-1.299, -1.318, 0.74378],
        "top_drawer_hearing_l": [-1.318638, -1.314289, 0.74627],
        "top_drawer_hearing_r": [-1.279443, -1.314044, 0.74628],
        "hearing_aid_by_cup": [-1.285, -1.386, 0.87475],
    }
    for name, pos in hearing_positions.items():
        r.frames[f"bedside_table/{name}"] = lambda b, p=pos: (np.array(p), np.eye(3))
    # inside the wastebasket (moves with it) and inside the pedal bin (fixed, at 1.84, 1.50 in the room layout)
    r.regions["wastebasket/inside"] = dict(body="wastebasket_basket", lo=[-0.15, -0.15, -0.04], hi=[0.15, 0.15, 0.34])
    r.regions["pedal_bin/inside"] = dict(lo=[1.73, 1.37, 0.0], hi=[1.96, 1.65, 0.45])
    # Virtual review views (position, target and vertical field of view).
    # The room is x in [-1.8, 2.0], y in [-2.7, 2.7], about 2.6 m clear height; the northern 1.4 m is the entry, the west wall at
    # y 1.40...2.60 has the bathroom doorway (the bathroom is outside the west wall).
    # Review cameras only, never given to the robot (for privacy a care room has no surveillance cameras; the robot tool layer,
    # tool_layer.LineupLayer.ROBOT_CAMERAS_ONLY, never puts them in a robot's camera list). Used for review and videos only.
    r.cameras = {"overhead": dict(pos=[0.0, 0.0, 2.55], look_at=[0.0, 0.0, 0.0], fovy=110.0, desc="virtual view from the middle of the ceiling, looking straight down on the whole room (image top is +x, east)"),
                 "ceiling_ne": dict(pos=[-0.20, 1.22, 2.42], look_at=[0.20, -1.60, 0.40], fovy=80.0, desc="under the dropped ceiling at the south edge of the entry, looking south over the room (bed, bedside table, table under the window)"),
                 "ceiling_sw": dict(pos=[-1.60, -2.50, 2.45], look_at=[0.40, 0.60, 0.40], fovy=75.0, desc="under the ceiling in the south-west corner, looking over the room (far side of the bed, door, armchair)"),
                 "door": dict(pos=[1.92, -1.15, 2.42], look_at=[-0.60, 1.50, 0.40], fovy=80.0, desc="under the dropped ceiling by the east wall, looking towards the entry (front door, bathroom doorway)"),
                 "bed_wall": dict(pos=[1.88, bed_y, 1.75], look_at=[-0.70, bed_y, 0.70], fovy=60.0, desc="on the east wall opposite the bed (above the TV), facing the bed")}
    r.static = NAMES
    return r


TIME_OPTION = "lighting_time"       # the scene option of the look's time of day (runner.clock_time_options fills it from the task's clock)


def build(scene_state="lying", persona=None, options=None):
    """Build S01 with the passive resident. options:
      lite            default true: the lean scene, where only what the tasks use can move (about 90 free bodies); false: the full
                      S01 (about 360)
      robot           "standin" (default, test stand-in) or one of LINEUP_ROBOTS (g1, stretch3, tiago_dual, rby1a)
      robot_pose      initial base pose [x, y, heading deg] of a real robot; default the entrance corridor (robots.attach.ENTRANCE)
      sleep           sleeping of resting bodies; default on for a real robot, off for the stand-in
      threads         thread pool size when sleeping is on (bit-identical to one thread), default 1
      depth_threads   threads that cast the rays of one depth picture (the picture does not depend on the number), default 4
      images          images for the robot model: "blender" (default with a real robot) or "mujoco" (default with the stand-in; with a real robot only for tests that do not look at the images: the room is black)
      render_device   "auto" (OptiX when the GPU offers it, else CUDA), "optix" or "cuda": which one the render process tries first
      render_cache    folder where the render process stores the room's models; temporary by default
      render_cache_gb how much the shard libraries may take; beyond it the ones used longest ago go; default 80
      speculative     MuJoCo's speculative contacts inside a step
      worn_cannula    semi-reclined opening with the nasal cannula worn
      lighting_time   Blender lighting preset
      walker_folded   the walker with separate latch pins, parked folded
      resident_asleep    opening asleep (runner sets it from the role card's sleep.asleep): glasses off
      extras          task-specific procedural assets, as in room_with_resident's extras
    the task setups (benchmark/s01/setups.py):
      overbed_table_setup   blocked_pendant | breakfast_on_cabinet (setups.OverbedTable)
      glasses_setup   morning | shelf (setups.Glasses)
      bedside_setup   tissue_swap (setups.Bedside)
      bed_service     knee | tv (measure the requested occupied bed adjustment)
      water_service   the overbed table at the bedside, the flask-to-cup pour counted (setups.WaterService)
      spilled_tea     the mop and bucket in the bathroom, tea leaves in the mug (setups.SpilledTea)
      walker_docked   the walker stands in front of him, as if already brought (setups.Mobility)
      wheelchair_transfer_start   he sits in the wheelchair at the bed-transfer spot; the robot may go into the corridor (setups.Mobility)
      mobility_stool_at   opening position of the stool with his belongings (transfer task; setups.Mobility)"""
    from benchmark.s01 import room
    opt = dict(lite=True, walker_docked=False, robot="standin", robot_pose=None, sleep=None, threads=1, depth_threads=4, images=None, render_device="auto", render_cache=None, render_cache_gb=80.0, extras=())
    opt.update(options or {})
    if opt["robot"] != "standin" and opt["robot"] not in LINEUP_ROBOTS:
        raise KeyError(f"no robot {opt['robot']!r}; available: standin, {', '.join(LINEUP_ROBOTS)}")
    if opt["sleep"] is None:
        opt["sleep"] = opt["robot"] != "standin"
    if opt["images"] is None:                          # the room's look exists only in Blender: MuJoCo images show the robot in an empty black room
        opt["images"] = "mujoco" if opt["robot"] == "standin" else "blender"
    scene_preparers = []
    extras = tuple(opt["extras"])
    if opt.get("spilled_tea"):
        from benchmark.s01.room import mop_extras
        extras += mop_extras()

    def prepare_scene(scene):
        for prepare in scene_preparers:
            prepare(scene)

    scene_setup = dict(extras=extras, walker_folded=bool(opt.get("walker_folded")), worn_cannula=bool(opt.get("worn_cannula")),
                       asleep=opt.get("resident_asleep"), hands=tuple((persona or {}).get("hands") or ("L", "R")), lite=opt["lite"])
    rob = None
    if opt["robot"] == "standin":
        from roboaide.physics.model import build as build_model

        def compile_standin(scene, humans):
            prepare_scene(scene)
            return build_model(scene, humans)

        model, data, res, scene = room_with_resident(scene_state, dummy=True, build=compile_standin, **scene_setup)
    else:
        from roboaide.robots import clearance
        place_name, pose = clearance.pose_option(opt["robot_pose"], ROBOT_PLACES, None) if opt["robot_pose"] is not None else (None, None)
        model, data, res, scene, rob = _make_with_lineup(opt["robot"], pose, scene_state, prepare_scene=prepare_scene, **scene_setup)
        if place_name is not None:                          # a named place: the nearest clear pose within 0.30 m, or an error
            clearance.spawn_pose(rob, model, data, pose, name=place_name)
    from benchmark.s01 import bindings
    from roboaide.behaviors import World
    B_, FR_, FL_, _ = bindings.make(model, data)
    sim = World(model, data, B_, frames=FR_, fields=FL_)
    if opt["walker_docked"]:
        setups.Mobility.dock_walker(model, data, res.prefix)
    if opt.get("wheelchair_transfer_start"):
        setups.Mobility.seat_at_transfer_start(model, data, res)
    from functools import partial
    hold = partial(room.hold, model, data)
    if scene_setup["worn_cannula"]:
        import mujoco
        wearable = scene["worn_cannula"]

        def hold():
            room.hold(model, data)
            mujoco.mj_kinematics(model, data)
            wearable.sync()

    b = S01Backend("s01", model, data, sim, ResidentPort(res), registry(model, data), object_names=list(scene["info"]), hold=hold,
                   fixed_names=FIXTURES + ["s01_room"])
    if scene_setup["worn_cannula"]:
        b.scene_parts = dict(worn_cannula=scene["worn_cannula"])     # it remembers the last pose it laid the hose for: part of a checkpoint
    if opt.get("spilled_tea"):
        setups.SpilledTea.prepare(b)
    if rob is None:
        robot = ScriptedRobot(b)
    else:
        from roboaide.robots.tool_layer import LineupLayer
        robot = LineupLayer(rob, backend=b)
    b.attach_robot(robot)
    if opt.get("speculative"):
        from mujoco import mjtEnableBit
        model.opt.enableflags |= int(mjtEnableBit.mjENBL_SPECULATIVE)
    b.scene_look = scene.get("look")                    # appearance description, needed by the Blender image backend
    b.light_time = opt.get("lighting_time", "day")
    b.lamps_follow_look()                 # the rockers start on the side that lights each lamp as the look starts it
    if opt["images"] == "blender":
        from roboaide.harness.observe import BlenderImages
        b.images = BlenderImages(time=opt.get("lighting_time", "day"))
    elif opt["images"] != "mujoco":
        from roboaide.harness.observe import IMAGE_BACKENDS
        b.images = IMAGE_BACKENDS[opt["images"]]()
    b.depth_threads = int(opt["depth_threads"])
    if opt["images"] == "blender":
        from roboaide.resident.render_look import with_people
        b.scene_look = with_people(b.scene_look, [res.h], opt["render_cache"], dict(cache_gb=opt["render_cache_gb"], device=opt["render_device"]))
    if opt["sleep"]:                                   # the setting for real episodes: sleeping of resting bodies, tolerance 5e-3; off for settling and acceptance scripts
        b.enable_sleep(sim_speed.SLEEP_TOL, threads=int(opt["threads"]))
        sim_speed.passive_trees_may_sleep(model)       # the shared rule (no sleep on tendon-tied trees)
    b.info = dict(scene="s01", lite=bool(opt["lite"]), state=scene_state, n_body=int(model.nbody), n_geom=int(model.ngeom), standin_robot=rob is None,
                  robot=opt["robot"], sleep=bool(opt["sleep"]), threads=int(opt["threads"]) if opt["sleep"] else 0, objects_used=len(scene.get("used", ())), images=opt["images"])
    if opt.get("mobility_stool_at"):
        setups.Mobility.stage_loaded_stool(b, opt["mobility_stool_at"])
    setups.Glasses.configure(b, opt.get("glasses_setup"))
    if opt.get("overbed_table_setup"):
        setups.OverbedTable.apply(b, opt["overbed_table_setup"])
    setups.Bedside.configure(b, opt.get("bedside_setup"))
    if opt.get("bed_service") is not None:
        b.configure_bed_service(opt["bed_service"])
    if opt.get("water_service"):
        setups.WaterService.prepare(b)
    return b


LINEUP_ROBOTS = ("stretch3", "tiago_dual", "rby1a", "g1")      # the four robots (roboaide/robots/tool_layer.py LAYER_ROBOTS)


def _make_with_lineup(robot_name, base_pose, scene_state, *, prepare_scene, **kw):
    """S01 with a robot of the new line-up (robots.interface.attach); default start pose = the entrance pose. Placed again after the scene's settled state is written."""
    import math

    from roboaide.robots import tool_layer
    from roboaide.robots.interface import ENTRANCE
    box = {}
    pose = tuple(base_pose or ENTRANCE)

    def build_(scene, humans=()):
        prepare_scene(scene)
        model, data, rob = tool_layer.build(scene, humans, robot_name, pose)
        box["rob"] = rob
        return model, data
    out = room_with_resident(scene_state, dummy=False, build=build_, **kw)
    rob = box["rob"]
    rob.place(pose[0], pose[1], math.radians(pose[2]))
    import mujoco
    mujoco.mj_forward(rob.m, rob.d)
    return out + (rob,)


# ====================================================================================================
# The passive resident in the S01 room: room_with_resident() builds the room with him in it (the same route as the settling and the
# physics checks)


def room_with_resident(state="semi", lite=True, extra_world="", build=None, extras=(), walker_folded=False, worn_cannula=False,
         asleep=None, hands=("L", "R"), dummy=False):
    """Build S01 with the passive resident: returns (model, data, resident, scene).
    build=function(scene, [human]) -> (model, data) replaces the compile step (the framework uses it to put the robot in the model).
    extras=[(asset, (x, y), yaw_deg, prefix[, dict(fixed=, z=, mass=, equality=)]), ...] adds task-specific procedural assets.
    dummy=True adds two mocap boxes (robot_dummy, robot_gripper) for the scripted stand-in robot of the framework tests."""
    from benchmark.s01 import room
    if build is None:
        from roboaide.physics.model import build
    scene = dict(room.build(state=state, lite=lite, walker_folded=walker_folded, worn_cannula=worn_cannula))
    if extras:
        from roboaide.physics.asset import Asset
        Sc = scene["scene"]
        lite0 = getattr(Sc, "lite", False)
        Sc.lite = False
        for ex in extras:
            name, xy, yaw, prefix = ex[:4]
            op = ex[4] if len(ex) > 4 else {}
            a = Asset(name)
            Sc.put(a, xy, yaw=yaw, z=op.get("z", 0.0), fixed=op.get("fixed", False), mass=op.get("mass"), raw=True, prefix=prefix)
            if op.get("equality", True) and a.meta.get("equality"):
                Sc.equality += a.meta["equality"].replace("{P}", prefix + "_")
        Sc.lite = lite0
        scene.update(assets=Sc.mesh, world=Sc.world, contact=Sc.contact, equality=Sc.equality, actuator=Sc.actuator)
    if dummy:
        from roboaide.harness.stand_in import mocap_xml
        extra_world += mocap_xml(1.2, 1.6)
    if extra_world:
        scene["world"] = scene["world"] + extra_world
    if worn_cannula:
        from benchmark.s01 import room
        room.add_route(scene)
    human = room.make_resident(state, asleep=asleep)
    model, data = build(scene, [human])
    room.apply_state(model, data, human, state)
    if walker_folded:
        from roboaide.behaviors.devices import set_folded_start
        root = model.joint("walker_cross_frame_free")
        data.qpos[root.qposadr[0]] += room.WALKER_FOLDED_PARK_EAST_M
        set_folded_start(model, data, "walker")
    mujoco.mj_forward(model, data)
    fn = room.resident_stepper(model, data, human)
    if worn_cannula:
        from benchmark.s01 import room
        route = room.WornCannula(model, data, human)
        route.sync()
        scene["worn_cannula"] = route
    mujoco.mj_forward(model, data)
    res = Resident(model, data, human, fn.body, state, hands=hands, asleep=asleep is True)
    if dummy:
        res.set_robot_geoms([model.geom("robot_dummy_box").id, model.geom("robot_gripper_box").id])
    return model, data, res, scene


TASKS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tasks")


def build_opening(name, robot="standin", options=None, episode=0):
    """Build task `name`'s opening through the benchmark's own route (harness.runner.build_backend) and return (backend, task, scene options
    used). Defaults that differ from an episode: the stand-in robot (a real robot waits in the entrance corridor, far from the resident),
    mujoco images, no sleeping; and no Episode is made."""
    from roboaide.harness import runner
    from roboaide.harness.task import Task
    task = Task(os.path.join(TASKS, name))
    extra = dict(robot=robot, images="mujoco", sleep=False)
    extra.update(options or {})
    opts = runner.scene_options(task, extra)
    b, _ = runner.build_backend(task, runner.realize(task, episode), opts)
    return b, task, opts

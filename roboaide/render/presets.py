"""Render presets: three render settings, plus the S01 lights / exterior / visual target tables.

Usage (one line each in a scene or script):
    from roboaide.render import presets
    look = presets.s01_look(scene["look"], "standard")                 # lights, sun, exterior, target tables of lamps and screens
    br = BlenderRenderer(model, look, settings=presets.PRESETS["standard"])
"""
import copy
import os

from roboaide.paths import LIBRARY

HDRI_DIR = os.path.join(LIBRARY, "polyhaven", "hdris")
# seven-segment font (display windows of the air conditioner and set-top box); falls back to the default font when missing
DSEG7 = os.path.join(LIBRARY, "fonts", "dseg", "DSEG7Classic-Bold.ttf")

# ------------------------------------------------------------------------------------------------ the render settings
STANDARD = dict(           # benchmark observations and videos: clean, reproducible (fixed random seed), no lens effects
    samples=128, adaptive=0, min_samples=0,     # adaptive sampling off: a threshold of 0.02 never triggers within 128 samples and only costs 20% more time
    denoise=True, denoise_quality="HIGH", prefilter="ACCURATE", denoise_gpu=True, denoise_mix=1.0,
    max_bounces=8, diffuse_bounces=4, glossy_bounces=4, transmission_bounces=8, transparent_bounces=24,
    clamp_indirect=10.0, texture_limit="2048",
)
BEAUTY = dict(             # figures for papers: many samples, a little undenoised image mixed back for fine texture, slight lens effects
    samples=512, adaptive=0, min_samples=0,
    denoise=True, denoise_quality="HIGH", prefilter="ACCURATE", denoise_gpu=True, denoise_mix=0.85,
    max_bounces=12, diffuse_bounces=6, glossy_bounces=6, transmission_bounces=12, transparent_bounces=32,
    clamp_indirect=20.0, texture_limit="OFF",
    bloom=0.15, vignette=0.12, grain=0.012,
)
AGENT = dict(              # the agent's view: camera images for the model (1280x720), tens to hundreds per episode, a few seconds each
    samples=12, adaptive=0, min_samples=0,
    denoise=True, denoise_quality="BALANCED", prefilter="FAST", denoise_gpu=True, denoise_mix=1.0,
    max_bounces=6, diffuse_bounces=3, glossy_bounces=3, transmission_bounces=6, transparent_bounces=12,
    clamp_indirect=4.0, texture_limit="1024", file_format="JPEG", jpeg_quality=88,
    # auto exposure like a camera: visible with the lights off and at night (each camera remembers its last compensation)
    auto_exposure=dict(target=0.48, lo=0.34, hi=0.64, up=2.6, down=1.5),
)
AGENT_LOWRES = dict(AGENT)                  # 320x180 for comparison: the same settings at a lower resolution (alternating between the two does not trigger a scene resync)
# debugging, checking placement: the agent settings saved as PNG (32 samples + adaptive 0.1 + 2 diffuse bounces were slower and
# less accurate)
PREVIEW = dict(AGENT, file_format="PNG", auto_exposure=None)
PRESETS = dict(preview=PREVIEW, standard=STANDARD, beauty=BEAUTY, agent=AGENT, agent_lowres=AGENT_LOWRES)

# suggested depth of field per view (beauty only; noticeable only in close-ups)
BEAUTY_DOF = dict(fstop=4.0, focus="auto")


def settings(preset="standard", **override):
    s = dict(PRESETS[preset])
    s.update(override)
    return s


# ------------------------------------------------------------------------------------------------ S01
# Visual target table: which Blender data block the behaviour layer's (roboaide/behaviors) "emission:<name>", "image:<name>" etc.
# land on. In-house devices register theirs in the targets of the object's description (read by the exporter automatically) and need no
# entry here; this table is for converted assets (which cannot be changed) and the scene's lamps.
# Lamps: a real light object lights the surroundings (efficient sampling, little noise); the shade material keeps only a glow that
# does not overexpose, for the eye (so the shade keeps its shape).
S01_TARGETS = {
    # lamps: the light object does the lighting (size, shape and emitting surface match); the glow of shade / globe / strip is for
    # the eye only (look_only), with the brightness of the real surface luminance (_lamp_targets fills emit)
    "ceiling_main": [dict(light="ceiling_main"), dict(body="lamp0_glass_01_obj_00", material="*ceilinglamp*", look_only="camera")],
    "ceiling_entry": [dict(light="ceiling_entry"), dict(body="lamp1_glass_01_obj_00", material="*ceilinglamp*", look_only="camera")],
    "ceiling_entry2": [dict(light="ceiling_entry2"), dict(body="lamp2_glass_01_obj_00", material="*ceilinglamp*", look_only="camera")],   # west half of the entrance hall in the suite layout
    "bed_head_light": [dict(light="bed_head_light"), dict(body="bed_head_light_led_01_obj_00", material="*emissive*", look_only=True)],
    "lamp_bedside_bulb": [dict(light="lamp_bedside"), dict(body="lamp_bedside_base_01_obj_00", material="*emissive*", look_only=True)],
    "floor_lamp_bulb": [dict(light="floor_lamp"),
                            dict(body="floor_lamp_body", material="*", mask=dict(axis="z", min=1.52), look_only=True)],
    "bath_light": [dict(light="bath_light")],
    "tv_screen": [dict(body="tv_screen_screen", material="tv_picture")],
    "ac_led": [dict(body="ac_unit_ac", material="ac_led")],
    "ac_display": [dict(body="ac_unit_ac", object="display",
                        text=dict(size=(160, 58), fg=(0.75, 1.0, 0.85, 1), bg=(0.01, 0.012, 0.012, 1), font=DSEG7, px=0.62,
                                  ghost="88", ghost_fg=(0.05, 0.07, 0.06, 1)))],          # glowing seven-segment display: two digits, unlit segments faintly visible
    "wall_clock_hour": [dict(body="wall_clock_clock", object="hour", value="rot_x", rest=216.0, pivot="hub")],
    "wall_clock_minute": [dict(body="wall_clock_clock", object="minute", value="rot_x", rest=72.0, pivot="hub")],
    # alarm clock on the wall shelf (Poly Haven alarm_clock_01): the three hands are three separate meshes in front of the dial:
    # body_2 the short wide hour hand, body_1 the long minute hand, body_0 the thin red hand (second / alarm hand, not driven).
    # The dial centre is at (0, -0.0175, 0.066) in asset coordinates, facing -y; rest is each hand's modelled angle (clockwise from
    # 12). Checked with a render set to 3:00
    "alarm_clock_hour": [dict(body="alarm_clock*", object="body_2", value="rot_y", rest=158.7, sign=-1.0, pivot=(0.0, -0.0175, 0.066))],
    "alarm_clock_minute": [dict(body="alarm_clock*", object="body_1", value="rot_y", rest=299.0, sign=-1.0, pivot=(0.0, -0.0175, 0.066))],
    # name used by the behaviour bindings -> the target's name
    "call_panel_led": [dict(alias="call_panel_led_call")],
}

# Light objects that follow the lamps (parent is a body name, pos is in that body's own frame). unblock: the shade does not block
# its own light. The power is not written here; it is converted from the lumens in LAMPS
S01_LAMP_LIGHTS = [
    # the ceiling lamps: the round opal diffuser (Φ26 cm) is the emitting surface; the light object is a disc area light of the same
    # size against the diffuser's underside (downward Lambertian distribution)
    dict(name="ceiling_main", type="AREA", shape="DISK", size=0.26, parent="lamp0_glass_01_obj_00", pos=(0.0, 0.0, 0.006)),
    dict(name="ceiling_entry", type="AREA", shape="DISK", size=0.26, parent="lamp1_glass_01_obj_00", pos=(0.0, 0.0, 0.006)),
    dict(name="ceiling_entry2", type="AREA", shape="DISK", size=0.26, parent="lamp2_glass_01_obj_00", pos=(0.0, 0.0, 0.006)),
    # bedside table lamp (an NVIDIA asset): an opaque shade around a glowing core. The bulb sits in the core and only the core is
    # made not to block it; the shade blocks light as usual and the light leaves through the openings at top and bottom
    dict(name="lamp_bedside", type="POINT", parent="lamp_bedside_base_01_obj_00", pos=(0.005, 0.0, 0.27), radius=0.03,
         unblock="lamp_bedside_base_01_obj_00", unblock_object="*_4*", glossy=False),
    # floor lamp (an ABO asset, one mesh and one material for the whole lamp): the frosted glass globe (radius 11 cm) emits evenly
    # in all directions; the light object is a sphere light of the same radius at its centre, not blocked by the lamp
    dict(name="floor_lamp", type="POINT", parent="floor_lamp_body", pos=(0.0, 0.0, 1.62), radius=0.11,
         unblock="floor_lamp_*", glossy=False),
    # bed head light: a 55 x 6 cm LED strip on the wall, emitting into the room (+x). A strip area light of the same size, with a
    # slightly narrowed spread (120°)
    dict(name="bed_head_light", type="AREA", size=(0.55, 0.06), parent="bed_head_light_led_01_obj_00", pos=(0.012, 0.0, 0.0), dir=(1.0, 0.0, -0.35),
         spread=120.0, unblock="bed_head_light_*", glossy=False),
]

# fingerprints and dust on mirrors, screens and stainless steel: converted assets carry no marking, so they are added here by
# material name
S01_MATERIAL_FX = [
    dict(body="mirror_body_01_obj_00", material="*mirror*", mirror=True, smudge=0.05, scale=7.0),
    dict(body="table_mirror_mirror", material="look_89d8*", mirror=True, smudge=0.04, scale=12.0),
    dict(body="tv_screen_screen", material="tv_picture", screen=True, smudge=0.05, scale=5.0),
]

TIMES = ("day", "evening", "night")


def s01_look(base_look, preset="standard", time="day", state=None):
    """Return a modified copy of the look (the original is untouched). time: "day" (bright daytime, default; "morning" is an
    alias), "evening" (just after dark, lights on) or "night".
    state: additional initial visual state (over the defaults given here).
    Note: when the behaviour layer's world.visual_state is passed to render(state=...), the behaviour layer decides which lights
    are on (state0 here is only the default when none is passed)."""
    look = dict(base_look)
    have = {a["body"] for a in base_look.get("assets", [])}
    # the scene's two ceiling lights (0.3 m square area lights of 55 W / 40 W) are replaced by lights calibrated on the real lamps
    # (S01_LAMP_LIGHTS + LAMPS); when the ceiling lamp assets are absent the scene's own stay
    base_lights = copy.deepcopy(list(base_look.get("lights", [])))
    for L, name in zip(base_lights, ("ceiling_main", "ceiling_entry")):
        L.setdefault("name", name)
    mine = [dict(L, power=lamp_power(L["name"]), color=lamp_color(L["name"])) for L in S01_LAMP_LIGHTS if L["parent"] in have]
    # sky portal and garden lamps are re-added below per time of day (the scene's build() has already called this function once)
    names = {L["name"] for L in mine} | {"sky_portal"} | {L["name"] for L in NIGHT_STREET_LAMPS}
    look["lights"] = [L for L in base_lights if L.get("name") not in names] + mine
    look["targets"] = dict(_lamp_targets(), **base_look.get("targets", {}))
    look["emit_levels"] = dict(EMIT_LEVELS)
    look["material_fx"] = list(base_look.get("material_fx", [])) + S01_MATERIAL_FX
    look["glass_shadows"] = True
    if time in ("day", "morning"):
        _day(look)
    elif time == "evening":
        _evening(look)
    elif time == "night":
        _night(look)
    else:
        raise ValueError(f"time must be one of {TIMES}")
    if state:
        look["state0"].update(state)
    if preset.startswith("agent"):
        # images for the model: the physical surveillance cameras (bodies named cam_*) are not rendered. A camera's optical centre is
        # inside its own housing, which has over four hundred small parts; left in the scene they make sampling of the overhead and
        # ceiling_ne views 2.5–3 times slower; making them invisible to rays alone does not help (they are still traversed), and
        # hiding them per view costs 5 s more per image.
        look["hidden"] = list(look.get("hidden", ())) + ["cam_"]
    look["render"] = dict(PRESETS[preset])
    return look


def _backdrop(look, strength):
    """The view outside the window: an 8k garden panorama projected onto "ground + dome" (what the camera sees), separate from the
    sky that does the lighting."""
    hdri8k = os.path.join(HDRI_DIR, "residential_garden_8k.hdr")
    if os.path.exists(hdri8k):
        look["backdrop"] = dict(hdri=hdri8k, center=(0.0, -9.0, 1.45), ground_z=-0.45, radius=60.0, rot=200.0,
                                strength=strength, hsv=(0.47, 0.85, 1.0), haze=0.10, haze_near=15.0)


def _sky(look, strength, tint, portal=True):
    look["hdri"] = os.path.join(HDRI_DIR, "residential_garden.hdr")
    look["hdri_rot"] = 200.0
    look["hdri_strength"] = strength
    look["hdri_tint"] = tint
    look["hdri_view"] = 1.0               # must be 1: this factor makes "sampling the sky directly" and "diffuse rays hitting the sky" see
    #                                       different brightness, which breaks multiple importance sampling and fills the image with
    #                                       fireflies. The exterior brightness the camera sees is controlled separately by the backdrop
    #                                       dome's strength
    look["hdri_hsv"] = (0.47, 0.85, 1.0)
    if portal:
        # sky portal: an area light against the window opening marked as portal, so sky samples go only through this opening
        # (without it, twice the noise at the same sample count)
        look["lights"].append(dict(name="sky_portal", type="AREA", portal=True, pos=(0.0, -2.74, 1.55), dir=(0.0, 1.0, 0.0), size=(1.86, 1.30), power=1.0))


# ------------------------------------------------------------------------------------------------ lamps (calibrated on the real fittings)
# Conversion: the power P (W) of a Blender light is radiant flux, and rendered illuminance converts to lux as Rec.709 luminance Y
# x 683 lm/W, so P = luminous flux (lm) / (683 x Y(lamp colour)); a surface luminance L (cd/m²) corresponds to a material emission
# strength of L / 683 (display white = 1).
# Checked with a grey card: direct illuminance 1.54 m below the main lamp is within 6% of Φ/(π d²), the floor lamp within 2% of
# I/d²·cosθ.
LM_PER_W = 683.0
# White balance: at night the camera's white balance is set to the main lamp (4000 K); lamp colour = blackbody colour / blackbody
# colour at 4000 K (linear Rec.709, from Mitchell Charity's blackbody colour table).
# Daytime uses the same lamp colours (window light is the main light by day and the lamps contribute little, so there is no
# separate white balance).
CCT_RGB = {2200: (1.0, 0.50, 0.12), 2700: (1.0, 0.63, 0.25), 3000: (1.0, 0.72, 0.40), 4000: (1.0, 1.0, 1.0), 6500: (0.42, 0.58, 1.0)}
# Per lamp: kind of fitting, rated power (matching Lamp.watts of the behaviour bindings), efficacy (lm/W, typical of LED fittings),
# colour temperature, emitting surface (geometry in S01_LAMP_LIGHTS), area of the visible glowing part (m², measured in the render
# process, used to compute how bright it should be).
LAMPS = dict(
    ceiling_main=dict(kind="LED ceiling lamp, round opal diffuser Φ26 cm (body Φ37 cm)", watts=36.0, lm_per_w=100.0, cct=4000, area=0.1191),
    ceiling_entry=dict(kind="LED ceiling lamp, same model (entrance hall)", watts=12.0, lm_per_w=100.0, cct=4000, area=0.1191),
    ceiling_entry2=dict(kind="LED ceiling lamp, same model (west half of the entrance hall, suite layout)", watts=12.0, lm_per_w=100.0, cct=4000, area=0.1191),
    bed_head_light=dict(kind="LED strip at the bed head 55 x 6 cm (wall light above the care bed)", watts=10.0, lm_per_w=80.0, cct=3000, area=0.0544),
    lamp_bedside=dict(kind="table lamp: E27 LED bulb, opaque shade", watts=7.0, lm_per_w=86.0, cct=3000, area=0.0726),
    floor_lamp=dict(kind="floor lamp: E27 LED bulb, frosted glass globe Φ22 cm", watts=9.0, lm_per_w=90.0, cct=2700, area=0.1786),
    bath_light=dict(kind="bathroom LED ceiling lamp (no physical fitting in the scene yet)", watts=12.0, lm_per_w=100.0, cct=4000, area=None),
    night_light=dict(kind="plug-in LED night light, small opal cover", watts=0.5, lm=8.0, cct=2200, area=0.0048),
    street_lamp=dict(kind="LED garden lamp in the yard (outside the window)", watts=40.0, lm_per_w=100.0, cct=3000, area=None),
)
# lamp names of the behaviour layer -> LAMPS keys (where the two differ)
_LAMP_ALIAS = dict(lamp_bedside_bulb="lamp_bedside", floor_lamp_bulb="floor_lamp", night_light_glow="night_light",
                   street_lamp_0="street_lamp", street_lamp_1="street_lamp")


def _Y(c):
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]


def lamp_lumens(name):
    d = LAMPS[_LAMP_ALIAS.get(name, name)]
    return float(d["lm"]) if "lm" in d else float(d["watts"]) * float(d["lm_per_w"])


def lamp_color(name):
    return CCT_RGB[LAMPS[_LAMP_ALIAS.get(name, name)]["cct"]]


def lamp_power(name):
    """Power of the light object (Blender W) = luminous flux / (683 x Y(lamp colour))."""
    return lamp_lumens(name) / (LM_PER_W * _Y(lamp_color(name)))


def lamp_emit(name):
    """Material emission strength the visible glowing part should have: a uniform diffuse surface L = Φ / (π A), strength =
    L / 683 / Y(lamp colour)."""
    d = LAMPS[_LAMP_ALIAS.get(name, name)]
    return lamp_lumens(name) / (3.14159 * d["area"]) / LM_PER_W / _Y(lamp_color(name))


def _lamp_targets():
    t = copy.deepcopy(S01_TARGETS)
    for name, specs in t.items():
        for sp in specs:
            if sp.get("look_only"):
                sp["emit"] = round(lamp_emit(name), 3)
                sp["color"] = lamp_color(name)
    # the night light has no light object: its small opal cover is the light source (8 lm from a 48 cm² cover), controlled by the
    # glow target in the description; only strength and colour are given here
    t["night_light_glow"] = [dict(body="night_light_light", object="dome", emit=round(lamp_emit("night_light"), 3), color=lamp_color("night_light"))]
    return t


# Luminance of screens and indicator lights (cd/m², emission strength = luminance / 683). Basis: TV full white 200–350 nit;
# seven-segment and VFD displays 200–400; panel indicators are tiny diffuse dots of tens to hundreds of nit (just a bright dot that
# lights nothing around it); exit sign faces 50–300 cd/m² (GB 17945).
# Later wildcards override earlier ones.
_NITS = [("*led*", 150.0), ("*_led_call", 300.0), ("*status_led", 120.0), ("*ir_leds", 5.0), ("*charge_led", 120.0), ("*fault_led", 200.0),
         ("tv_screen", 300.0), ("*display", 300.0), ("keypad_phone_screen", 250.0), ("keypad_phone_torch", 20000.0),
         ("exit_sign_face", 200.0), ("emergency_light_lamp*", 20000.0), ("ac_display", 300.0)]
EMIT_LEVELS = {pat: round(nits / LM_PER_W, 4) for pat, nits in _NITS}


def _day(look):
    # bright daytime: sunlight from south-south-east through the south window (elevation 25°, falling on the foot of the bed, the
    # armchair and the east wall), skylight fill, ceiling lamps on (care homes often keep the lights on by day).
    # The values were tuned by eye and with an exposure check.
    look["sun"] = dict(dir=(-0.33, 0.86, -0.43), strength=DAY["sun"], color=(1.0, 0.90, 0.76), angle=1.2)
    _sky(look, DAY["sky"], (0.92, 0.96, 1.05))
    look["exposure"] = DAY["exposure"]
    look["ae_limits"] = DAY["ae"]
    _backdrop(look, DAY["backdrop"])
    look["state0"] = dict(DEFAULT_ON["day"])


def _evening(look):
    # just after dark: only a little blue skylight outside, all room lamps on (ceiling lamps, table lamp, floor lamp), bright
    # enough to see things clearly.
    look.pop("sun", None)
    _sky(look, EVENING["sky"], (0.45, 0.60, 1.0))
    look["exposure"] = EVENING["exposure"]
    look["ae_limits"] = EVENING["ae"]
    _backdrop(look, EVENING["backdrop"])
    look["state0"] = dict(DEFAULT_ON["evening"])


def _night(look):
    # night: darkness outside (a little glow of a city night sky), two garden lamps in the yard; the room is lit only by its real
    # lamps, all on by default. Cases with only some lamps on put a NIGHT_CASES state over state0 (or the behaviour layer's
    # visual_state decides).
    look.pop("sun", None)
    _sky(look, NIGHT["sky"], (0.30, 0.42, 1.0))
    look["exposure"] = NIGHT["exposure"]
    look["ae_limits"] = NIGHT["ae"]
    _backdrop(look, NIGHT["backdrop"])
    if look.get("backdrop"):
        look["backdrop"].update(hsv=(0.5, 0.35, 1.0), haze=0.0)
    look["lights"] += [dict(L, power=lamp_power(L["name"]), color=lamp_color(L["name"])) for L in NIGHT_STREET_LAMPS]
    look["state0"] = dict(NIGHT_CASES["all_on"])


# Exposure: Blender's exposure e (stops) relates to a camera's EV100 as EV100 ≈ 9.94 − e (derived from "18% grey = average scene
# luminance", K = 12.5).
# ae: how many stops auto exposure may move up (brighter) and down (darker) from this base; a camera's shutter, aperture and gain
# are finite, so late at night with only the night light on the image should be dark.
# Day: with the ceiling lamps calibrated on the real fittings (4800 lm for the two, rather than about 60,000 lm in all) the north
# half of the room loses a lot of light, so exposure is 1.5 (+1.35 stops over 0.15); the sun is 5 rather than 16 (about 80% of the
# displayed brightness, white things near the window do not overexpose); the sky stays at 14 (2.5 times the displayed brightness:
# a real room is lit mainly by skylight through the window by day); the backdrop is lowered in proportion to 1.41, so the view
# outside looks the same. Sun and sky are still not physical values; only their ratio is tuned by eye.
DAY = dict(sun=5.0, sky=14.0, exposure=1.5, backdrop=1.41, ae=dict(up=2.6, down=1.5))
# Evening and night exposures were measured with the calibrated lamps: with all lamps on at night the median luminance of the five
# agent views is 0.44–0.55.
# e = 3.5 is about EV100 ≈ 6.4 (a home interior with lights on at night); at most 2.6 stops up to EV100 ≈ 3.8 (about f/2, 1/30 s,
# ISO 800: the noise limit of a small-sensor camera), at most 1.5 stops down. Sky, backdrop and exposure are converted together
# by the same number of stops, so the view outside looks the same.
EVENING = dict(sky=0.04, exposure=3.4, backdrop=0.045, ae=dict(up=2.6, down=1.5))
NIGHT = dict(sky=0.0012, exposure=3.5, backdrop=0.0035, ae=dict(up=2.6, down=1.5))
# the two garden lamps in the yard (warm white globe heads, visible to the camera through the window glass): one near, one far
NIGHT_STREET_LAMPS = [
    dict(name="street_lamp_0", type="POINT", pos=(-2.6, -10.5, 2.6), radius=0.11, visible=True),
    dict(name="street_lamp_1", type="POINT", pos=(3.4, -19.0, 2.9), radius=0.11, visible=True),
]
_ALL_OFF = {"emission:ceiling_main": 0.0, "emission:ceiling_entry": 0.0, "emission:ceiling_entry2": 0.0, "emission:bed_head_light": 0.0, "emission:bath_light": 0.0,
            "emission:lamp_bedside_bulb": 0.0, "emission:floor_lamp_bulb": 0.0, "emission:night_light_glow": 0.0, "image:tv_screen": "off"}
# Default lamp states (used without a behaviour-layer state; tasks set their own initial state). Late night: only the night light
# and the devices' indicator lights (indicators are always on and not in this table)
DEFAULT_ON = dict(
    day=dict(_ALL_OFF, **{"emission:ceiling_main": 1.0, "emission:ceiling_entry": 1.0, "emission:ceiling_entry2": 1.0, "image:tv_screen": "tv_weather"}),
    evening=dict(_ALL_OFF, **{"emission:ceiling_main": 1.0, "emission:ceiling_entry": 1.0, "emission:ceiling_entry2": 1.0, "emission:lamp_bedside_bulb": 1.0,
                              "emission:floor_lamp_bulb": 1.0, "image:tv_screen": "tv_weather"}),
    late_night=dict(_ALL_OFF, **{"emission:night_light_glow": 1.0}),
)
# lamp states at night (visual states; use as s01_look(..., time="night", state=NIGHT_CASES["tv_only"]))
NIGHT_CASES = dict(
    all_on={"emission:ceiling_main": 1.0, "emission:ceiling_entry": 1.0, "emission:ceiling_entry2": 1.0, "emission:bed_head_light": 1.0, "emission:bath_light": 1.0,
            "emission:lamp_bedside_bulb": 1.0, "emission:floor_lamp_bulb": 1.0, "emission:night_light_glow": 1.0, "image:tv_screen": "tv_weather"},
    bed_head_light=dict(_ALL_OFF, **{"emission:bed_head_light": 1.0}),
    bedside_lamp=dict(_ALL_OFF, **{"emission:lamp_bedside_bulb": 1.0}),
    tv_only=dict(_ALL_OFF, **{"image:tv_screen": "tv_weather"}),
    all_off=dict(_ALL_OFF, **{"emission:night_light_glow": 1.0}),          # only the night light and the garden lamps outside
)

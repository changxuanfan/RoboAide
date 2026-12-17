"""Render presets: three render settings, plus the S01 lights / exterior / visual target tables.

Usage (one line each in a scene or script):
    from roboaide.render import presets
    look = presets.s01_look(scene["look"], "standard")                 # lights, sun, exterior, target tables of lamps and screens
    br = BlenderRenderer(model, look, settings=presets.PRESETS["standard"])
"""
import copy
import math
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
# The robot's view: 854x480, 6 samples, OIDN HIGH / ACCURATE with albedo and normal guides, JPEG q85 (chosen by comparing
# image quality against render time). res is the image size AgentView renders when the caller gives none.
# texture_limit, bounces and clamp are the same in every agent preset: changing them between requests rebuilds Cycles' whole
# session (about 40 s), changing only samples / size / JPEG quality does not.
AGENT = dict(
    res=(854, 480), samples=6, adaptive=0, min_samples=0,
    denoise=True, denoise_quality="HIGH", prefilter="ACCURATE", denoise_passes="RGB_ALBEDO_NORMAL", denoise_gpu=True, denoise_mix=1.0,
    max_bounces=6, diffuse_bounces=3, glossy_bounces=3, transmission_bounces=6, transparent_bounces=12,
    # texture_limit takes effect only with render.use_simplify on (off in every preset): "1024" here was never applied, and
    # applying it visibly blurs close-ups and the window backdrop (28-41 dB against full resolution), so it is OFF
    clamp_indirect=4.0, texture_limit="OFF", file_format="JPEG", jpeg_quality=85,
    viewport_off=True,      # the scene's content is evaluated by the render depsgraph only (-0.6 to -0.9 s per view in the whole home)
    # auto exposure like a camera: visible with the lights off and at night (each camera remembers its last compensation)
    auto_exposure=dict(target=0.48, lo=0.34, hi=0.64, up=2.6, down=1.5),
)
AGENT_LOWRES = dict(AGENT, res=(320, 180))  # 320x180 for comparison: the same settings at a lower resolution (alternating between the two does not trigger a scene resync)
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
    # home style (the same fittings as the other rooms): main lamp = S05's flush lamp (opal dome "diffuser"), entry lamps = kit
    # downlights (LED "lens")
    "ceiling_main": [dict(light="ceiling_main"), dict(body="lamp0_lamp", object="diffuser*", look_only="camera")],
    # two more lamps carry the room, over the middle of the bed and the armchair: recessed downlights (the kit downlight's lens
    # glows), not two more domes next to ceiling_main
    "ceiling_bed": [dict(light="ceiling_bed"), dict(body="lamp_bed_trim", object="lens*", look_only=True, glow="lens")],
    "ceiling_armchair": [dict(light="ceiling_armchair"), dict(body="lamp_armchair_trim", object="lens*", look_only=True, glow="lens")],
    "ceiling_entry": [dict(light="ceiling_entry"), dict(body="lamp1_trim", object="lens*", look_only=True, glow="lens")],
    "ceiling_entry2": [dict(light="ceiling_entry2"), dict(body="lamp2_trim", object="lens*", look_only=True, glow="lens")],   # west half of the entrance hall in the suite layout
    # the LED strip sits inside the fitting's cover (light_a01, material "m_trans__glass__clean_a01"), which imports as opaque white
    # (no transmission, alpha 1): the strip's glow was hidden except for a 1 mm line at its edge, so the light looked off. The cover is
    # the opal diffuser of a real strip light: it glows too, warm white (3000 K), look only (the lighting is the area light, which
    # passes through the fitting: unblock bed_head_light_*).
    "bed_head_light": [dict(light="bed_head_light"), dict(body="bed_head_light_led_01_obj_00", material="*emissive*", look_only=True),
                       dict(body="bed_head_light_light_a01_obj_00", material="*glass__clean*", look_only=True, color=(1.0, 0.80, 0.58))],
    "lamp_bedside_bulb": [dict(light="lamp_bedside"), dict(body="lamp_bedside_base_01_obj_00", material="*emissive*", look_only=True)],
    "floor_lamp_bulb": [dict(light="floor_lamp"),
                            # max given explicitly: without it the worker's upper edge is 1e9 +- 0.01, which float32 cannot tell
                            # apart, so the Map Range divides by zero and the mask is 0 everywhere (the globe never glowed)
                            dict(body="floor_lamp_body", material="*", mask=dict(axis="z", min=1.52, max=1.80), look_only=True)],
    "bath_light": [dict(light="bath_light")],
    "tv_screen": [dict(body="tv_screen_screen", material="tv_picture")],
    "ac_led": [dict(body="ac_body", object="led", material="sp_led")],              # S01: ac_split_wall placed as "ac"
    "ac_display": [dict(body="ac_body", object="display",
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
    # the ceiling lamps (home style): the flush lamp's opal dome (the kit light row: 0.30 m area 0.105 m below the ceiling plane) and
    # the downlights' 75 mm lenses; disc area lights of the same size just below the emitting surface (downward Lambertian)
    dict(name="ceiling_main", type="AREA", shape="DISK", size=0.30, parent="lamp0_lamp", pos=(0.0, 0.0, -0.100)),
    # the two recessed downlights over the bed and the armchair: wide spots (110° cone, blend 0.5) from the
    # 75 mm lens, straight down; power from the lumens through the cone (power_from_lumens), so the lumens leave the fitting
    dict(name="ceiling_bed", type="SPOT", spot=110.0, blend=0.5, radius=0.0375, parent="lamp_bed_trim", pos=(0.0, 0.0, -0.002)),
    dict(name="ceiling_armchair", type="SPOT", spot=110.0, blend=0.5, radius=0.0375, parent="lamp_armchair_trim", pos=(0.0, 0.0, -0.002)),
    dict(name="ceiling_entry", type="AREA", shape="DISK", size=0.075, parent="lamp1_trim", pos=(0.0, 0.0, -0.002)),
    dict(name="ceiling_entry2", type="AREA", shape="DISK", size=0.075, parent="lamp2_trim", pos=(0.0, 0.0, -0.002)),
    # bedside table lamp (an NVIDIA asset): an opaque shade around a glowing core. The bulb sits in the core and only the core is
    # made not to block it; the shade blocks light as usual and the light leaves through the openings at top and bottom
    dict(name="lamp_bedside", type="POINT", parent="lamp_bedside_base_01_obj_00", pos=(0.005, 0.0, 0.27), radius=0.03,
         unblock="lamp_bedside_base_01_obj_00", unblock_object="*_4*", glossy=False),
    # floor lamp (an ABO asset, one mesh and one material for the whole lamp): the frosted glass globe (radius 11 cm) emits evenly
    # in all directions; the light object is a sphere light of the same radius at its centre, not blocked by the lamp
    dict(name="floor_lamp", type="POINT", parent="floor_lamp_body", pos=(0.0, 0.0, 1.634), radius=0.11,    # globe centre: top 1.748 - r 0.114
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
CLOCK_TIMES = ((6 * 60, "day"), (18 * 60, "evening"), (20 * 60, "night"))     # the look's time of day from a clock time (from 06:00, 18:00, 20:00)


def time_of_clock(hhmm):
    """The look's time of day ("day", "evening", "night") of a clock time "HH:MM": day from 06:00, evening from 18:00, night from 20:00."""
    h, mi = (int(x) for x in str(hhmm).split(":"))
    t = h * 60 + mi
    return next((name for start, name in reversed(CLOCK_TIMES) if t >= start), "night")


def kettle_pilot(targets, bodies, channel):
    """The kettle's heating light follows a narrow strip of its moving switch."""
    switch = "kettle_sm_kitchenware_kettle_n01_switch_obj_00"
    if switch in bodies:
        # Only this lever owns the masked material. The housing uses the same plastic.
        targets.setdefault(channel, [dict(body=switch, material="m_opaque__plastic__kettle_n01*",
                                          mask=dict(axis="y", min=.018, max=.022, soft=.0002),
                                          look_only=True, color=(1., .3, .1), emit=.3)])


def _preset_targets(bodies, lights):
    """Import a suite device as a unit, only where the suite hardware exists.

    Never drop the second material/mesh of a partially broken lamp. In particular
    an author-supplied target with a broken body selector must still be reported.
    """
    from fnmatch import fnmatchcase
    out = {}
    names = {light.get('name') for light in lights}
    for name, entries in _lamp_targets().items():
        anchors = [entry['body'] for entry in entries if 'body' in entry]
        if anchors:
            present = any(fnmatchcase(body, pat) for pat in anchors for body in bodies)
        else:
            # A light-only entry controls just its real lamp. An alias contains
            # no geometry; the worker must resolve its destination on use.
            present = any('alias' in e or e.get('light') in names for e in entries)
        if present:
            out[name] = entries
    return out


def _preset_state(look):
    names = set(look['targets']) | {entry.get('name') for entry in look.get('lights', ())}
    return {key: value for key, value in look['state0'].items() if key.partition(':')[2] in names}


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
    mine = [dict(L, power=_light_power(L), color=lamp_color(L["name"])) for L in S01_LAMP_LIGHTS if L["parent"] in have]
    # sky portal and garden lamps are re-added below per time of day (the scene's build() has already called this function once)
    names = {L["name"] for L in mine} | {"sky_portal"} | {L["name"] for L in NIGHT_STREET_LAMPS}
    look["lights"] = [L for L in base_lights if L.get("name") not in names] + mine
    look["targets"] = dict(_preset_targets(have, look["lights"]), **base_look.get("targets", {}))
    kettle_pilot(look["targets"], have, "kettle_led")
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
    if time in ("day", "morning"):          # by day every lamp is on: each target that switches a light starts lit (the room's own
        look["state0"].update({f"emission:{k}": 1.0 for k, v in look["targets"].items()            # lamps as well as S01's names)
                               if any(isinstance(e, dict) and e.get("light") for e in v)})
    look["state0"] = _preset_state(look)
    if state:
        look["state0"].update(state)
    if preset.startswith("agent"):
        # Retain the legacy cam_ visibility filter for custom scenes. The benchmark home has no installed cameras;
        # its fixed review views are virtual. Visibility filtering does not enforce the asset policy.
        look["hidden"] = list(look.get("hidden", ())) + ["cam_"]
    look["render"] = dict(PRESETS[preset])
    return look


def _backdrop(look, strength=1.0):
    """The view outside the window: an 8k garden panorama projected onto "ground + dome" (what the camera sees), separate from the
    sky that does the lighting. Returns look."""
    hdri8k = os.path.join(HDRI_DIR, "residential_garden_8k.exr")
    if not os.path.exists(hdri8k):
        raise FileNotFoundError(f"the exterior panorama is not in the pack: {hdri8k}")
    look["backdrop"] = dict(hdri=hdri8k, center=(0.0, -9.0, 1.45), ground_z=-0.45, radius=60.0, rot=200.0,
                            strength=strength, hsv=(0.47, 0.85, 1.0), haze=0.10, haze_near=15.0)
    return look


def _sky(look, strength, tint, portal=True):
    look["hdri"] = os.path.join(HDRI_DIR, "residential_garden.exr")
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
# Per lamp: kind of fitting, rated power (of the real fitting), efficacy (lm/W, typical of LED fittings),
# colour temperature, emitting surface (geometry in S01_LAMP_LIGHTS), area of the visible glowing part (m², measured in the render
# process, used to compute how bright it should be).
LAMPS = dict(
    # real photometric lumens: the ceiling lamps carry the room (bed ~550 lx, armchair ~480-500 lx), the local lamps stay dim (lit,
    # shade never blown out): bed head 140, bedside 100, floor 150 lm (at higher lumens all three stood out, glow >= 0.6); their
    # glows follow the lumens (lamp_emit), capped at GLOW_MAX, and the bed head and bedside glows are held lower (GLOW_CAP)
    ceiling_main=dict(kind="LED flush ceiling lamp, oak + bronze ring, opal dome Φ30 cm (S05's ceiling_lamp_flush)", watts=48.0, lm=4800.0, cct=3000, area=0.0707),   # 3000 K: one warm family of main lights
    ceiling_bed=dict(kind="LED recessed downlight, wide spot 110°, 75 mm lens (kit downlight), over the middle of the bed (not the pillow)", watts=15.0, lm=1500.0, cct=4000, area=0.0044),
    ceiling_armchair=dict(kind="LED recessed downlight, same, over the armchair", watts=35.0, lm=3500.0, cct=4000, area=0.0044),
    ceiling_entry=dict(kind="LED downlight, 75 mm cut-out (kit downlight), entrance hall", watts=12.0, lm_per_w=100.0, cct=4000, area=0.0044),
    ceiling_entry2=dict(kind="LED downlight, same (west half of the entrance hall, suite layout)", watts=12.0, lm_per_w=100.0, cct=4000, area=0.0044),
    bed_head_light=dict(kind="LED strip at the bed head 55 x 6 cm (wall light above the care bed)", watts=10.0, lm_per_w=80.0, cct=3000, area=0.0544, lm=140.0),
    lamp_bedside=dict(kind="table lamp: E27 LED bulb, opaque shade", watts=7.0, lm_per_w=86.0, cct=3000, area=0.0726, lm=100.0),
    floor_lamp=dict(kind="floor lamp: E27 LED bulb, frosted glass globe Φ22 cm", watts=9.0, lm_per_w=90.0, cct=2700, area=0.1786, lm=150.0),
    bath_light=dict(kind="bathroom LED ceiling lamp (no physical fitting in the scene yet)", watts=12.0, lm_per_w=100.0, cct=4000, area=None),
    night_light=dict(kind="plug-in LED night light, small opal cover", watts=0.5, lm=6.0, cct=2200, area=0.0048),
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


# ------------------------------------------------------------------------------------------------ physical daylight
# One site, orientation and time for every daytime look (rooms and home): a temperate mid-latitude site, 45.0° N (the middle of
# the temperate band, 35-55°), 20 April (day 110, spring, half way between equinox and solstice), 09:00 local solar time (morning,
# when the household is up and the robot works). The home is planned with its balcony (+y in home.json) facing south, as most
# homes are: true north is -y in the home frame (HOME_NORTH, the bearing of true north measured from home +y towards +x).
# Sun position (Cooper 1969 declination, solar hour angle 15°/h): azimuth 117.0° (east-south-east), elevation 38.9°; the
# morning sun enters through the south-east: the balcony side and the east windows.
SITE = dict(lat=45.0, day=110, hour=9.0)
HOME_NORTH = 180.0


def sun_position(lat=SITE["lat"], day=SITE["day"], hour=SITE["hour"]):
    """(azimuth, elevation) of the sun in degrees (azimuth from true north through east), local solar time."""
    d = math.radians(23.45 * math.sin(2 * math.pi * (284 + day) / 365))       # declination (Cooper 1969)
    h, p = math.radians(15.0 * (hour - 12.0)), math.radians(lat)
    se = math.sin(p) * math.sin(d) + math.cos(p) * math.cos(d) * math.cos(h)
    el = math.asin(se)
    az = math.degrees(math.acos(max(-1.0, min(1.0, (math.sin(d) - se * math.sin(p)) / (math.cos(el) * math.cos(p))))))
    return (360.0 - az if h > 0 else az), math.degrees(el)


def sun_dir():
    """The direction the sunlight travels, in the home frame (+z up; true north along HOME_NORTH)."""
    az, el = sun_position()
    t, e = math.radians(HOME_NORTH + az), math.radians(el)
    return (-math.sin(t) * math.cos(e), -math.cos(t) * math.cos(e), -math.sin(e))


# The sky: an overcast day on which the sun is still visible, very soft. CIE S 011/E:2003 (ISO 15469:2004) general sky,
# relative luminance L(Z, chi) / Lz = f(chi) phi(Z) / (f(Zs) phi(0)), gradation phi(Z) = 1 + a exp(b / cos Z), indicatrix
# f(chi) = 1 + c (exp(d chi) - exp(d pi / 2)) + e cos² chi (Z zenith angle, chi angle to the sun, Zs the sun's zenith angle); the
# standard's 15 types (Darula & Kittler 2002, Lighting Res. Technol. 34: 163-176) in CIE_TYPES. Type 4, "overcast, moderately
# graded, with slight brightening towards the sun": the overcast family (types 1-6) in which the sun's position still shows and
# the sky darkens from zenith to horizon as a cloud deck does (type 5 is uniform, type 6 is "partly cloudy").
# Absolute level: diffuse horizontal 22 klx, direct normal 10 klx (direct horizontal 6.3 klx at 38.9°, direct / diffuse 0.29):
# overcast skies with the sun showing through give 15-25 klx diffuse and a few klx to about 10 klx direct normal at solar
# altitudes near 40° (Kittler & Darula 2006, Lighting Res. Technol. 38: 109-122, measured sky types against illuminance; IES
# Lighting Handbook, 10th ed., 2011, ch. 8; a clear sky gives 80-100 klx direct normal). Units: 1 W/m² of Rec.709 luminance Y =
# 683 lx, the scale the lamps are calibrated in (LM_PER_W). Colours: the sky D65 (CIE daylight of an overcast sky, Rec.709
# white), the sun about 5500 K. The sun's angle is 8°: seen through cloud the sun is a bright solar aureole a few degrees across
# rather than the 0.53° disc (forward scattering by cloud droplets; aureole radii of 3-5° and more under thin cloud), so shadows
# are faint with very soft edges (a 1 m high edge casts a 14 cm penumbra). The ground below the horizon (the sky model has none)
# is a Lambertian reflector of albedo 0.2 (CIE 110-1994 standard ground reflectance) under the global horizontal illuminance.
CIE_TYPES = {1: (4.0, -0.70, 0, -1.0, 0.00), 2: (4.0, -0.70, 2, -1.5, 0.15), 3: (1.1, -0.8, 0, -1.0, 0.00), 4: (1.1, -0.8, 2, -1.5, 0.15),
             5: (0.0, -1.0, 0, -1.0, 0.00), 6: (0.0, -1.0, 2, -1.5, 0.15), 7: (0.0, -1.0, 5, -2.5, 0.30), 8: (0.0, -1.0, 10, -3.0, 0.45),
             9: (-1.0, -0.55, 2, -1.5, 0.15), 10: (-1.0, -0.55, 5, -2.5, 0.30), 11: (-1.0, -0.55, 10, -3.0, 0.45),
             12: (-1.0, -0.32, 10, -3.0, 0.45), 13: (-1.0, -0.32, 16, -3.0, 0.30), 14: (-1.0, -0.15, 16, -3.0, 0.30),
             15: (-1.0, -0.15, 24, -2.8, 0.15)}
CIE_TYPE = 4
# The levels are the owner's choice (round 2): 15 klx direct normal and 7.5 klx diffuse horizontal, a thinner overcast with the
# sun showing through; at the sun's elevation of 38.9° the direct horizontal is 15 klx x sin 38.9° = 9.4 klx, a direct/diffuse
# ratio of about 1.25 (global horizontal about 16.9 klx).
DAYLIGHT = dict(diffuse_lx=7500.0, direct_normal_lx=15000.0, sun_color=(1.0, 0.93, 0.87), sun_angle=8.0, ground_albedo=0.2,
                backdrop_E=3.528)      # the garden panorama's own cos-weighted upper-hemisphere irradiance at strength 1 (Y)


def cie_sky():
    return dict(zip("abcde", CIE_TYPES[CIE_TYPE]), type=CIE_TYPE)


def _cie_rel(zen, chi, s=None):
    s = s or cie_sky()
    phi = 1.0 + s["a"] * math.exp(s["b"] / max(math.cos(zen), 1e-6))
    f = 1.0 + s["c"] * (math.exp(s["d"] * chi) - math.exp(s["d"] * math.pi / 2)) + s["e"] * math.cos(chi) ** 2
    return f * phi


def cie_zenith_luminance():
    """Zenith luminance (renderer units, Y) giving the target diffuse horizontal illuminance for the site's sun."""
    az, el = sun_position()
    zs, n, m = math.radians(90.0 - el), 90, 180
    sx, sz = math.cos(math.radians(el)), math.sin(math.radians(el))
    tot = 0.0
    for i in range(n):
        z = (i + 0.5) * (math.pi / 2) / n
        for j in range(m):
            p = (j + 0.5) * 2 * math.pi / m
            v = (math.sin(z) * math.cos(p), math.cos(z))
            chi = math.acos(max(-1.0, min(1.0, v[0] * sx + v[1] * sz)))
            tot += _cie_rel(z, chi) * math.cos(z) * math.sin(z) * (math.pi / 2 / n) * (2 * math.pi / m)
    return DAYLIGHT["diffuse_lx"] / LM_PER_W / (tot / cie_norm(zs))


def cie_norm(zs):
    """f(Zs) phi(0): the CIE relative luminance of the zenith."""
    s = cie_sky()
    return (1.0 + s["c"] * (math.exp(s["d"] * zs) - math.exp(s["d"] * math.pi / 2)) + s["e"] * math.cos(zs) ** 2) * (1.0 + s["a"] * math.exp(s["b"]))


def daylight(look):
    """A daytime look (one with a sun) lit by the daylight above: the site's sun (SUN light) and the CIE sky (a procedural world
    shader: no texture) with the ground below the horizon; the exposure and limits of the day. What the camera sees outside stays
    as the look had it, at the sky's absolute level: a projected panorama (backdrop) keeps its projection, a panorama at infinity
    (hdri) becomes env_view (seen by camera, glossy and transmission rays only: it no longer lights), with its own rotation and
    grading (not the compass: it is a picture, not the light). A look without a sun (evening, night) is returned unchanged; the
    caller's look is not changed."""
    if not look or not isinstance(look.get("sun"), dict) or look.get("daylight"):
        return look
    az, el = sun_position()
    c = DAYLIGHT["sun_color"]
    y = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
    e_dif, e_dir = DAYLIGHT["diffuse_lx"] / LM_PER_W, DAYLIGHT["direct_normal_lx"] / LM_PER_W
    k = e_dif / DAYLIGHT["backdrop_E"]                  # the panorama at the sky's irradiance
    look = dict(look, daylight=True)
    look["sun"] = dict(dir=sun_dir(), strength=e_dir / y, color=c, angle=DAYLIGHT["sun_angle"])
    look["sky_model"] = dict(cie_sky(), sun=[-x for x in sun_dir()], scale=cie_zenith_luminance() / cie_norm(math.radians(90.0 - el)),
                             ground=DAYLIGHT["ground_albedo"] * (e_dif + e_dir * math.sin(math.radians(el))) / math.pi)
    if look.get("backdrop"):
        look["backdrop"] = dict(look["backdrop"], strength=k)
    elif look.get("hdri"):
        look["env_view"] = dict(hdri=look["hdri"], rot=look.get("hdri_rot", 0.0), hsv=look.get("hdri_hsv"), strength=k)
    for key in ("hdri", "hdri_rot", "hdri_strength", "hdri_tint", "hdri_view", "hdri_hsv", "ambient", "ambient_color"):
        look.pop(key, None)
    look["exposure"] = DAY["exposure"]
    look["ae_limits"] = dict(DAY["ae"])
    return look


SPOT_BLEND_DEFAULT = 0.4      # the worker's spot_blend when a SPOT light gives no "blend" (blender_worker: Ld.get("blend", 0.4))
SPOT_CONE_DEFAULT = 90.0      # the worker's spot_size (degrees, full cone) when a SPOT light gives no "spot"


def spot_flux_fraction(cone, blend=SPOT_BLEND_DEFAULT):
    """Fraction of a Blender SPOT light's power that leaves through its cone. Cycles gives a spot of P W the radiant intensity of a
    point light of P W (P / 4π W/sr on the axis) and only masks it by the cone, with a smoothstep edge over the inner `blend` share of
    (1 − cos(cone/2)); so the delivered flux is P (1 − cos(cone/2)) / 2 x (1 − blend/2). Measured in Cycles 5.3:
    80° hard 0.117 P, 80° blend 0.5 0.0877 P, 60° blend 0.4 0.0536 P, 90° blend 0.4 0.1172 P, all equal to this formula."""
    c = math.cos(math.radians(float(cone)) / 2.0)
    return (1.0 - c) / 2.0 * (1.0 - float(blend) / 2.0)


def _light_power(L):
    """Power of one S01_LAMP_LIGHTS light: lamp_power for area / point lights; a SPOT gets its lumens through its cone
    (power_from_lumens with the light's spot and blend), so a downlight delivers its rated lumens."""
    if L.get("type") == "SPOT":
        return power_from_lumens(lamp_lumens(L["name"]), LAMPS[_LAMP_ALIAS.get(L["name"], L["name"])]["cct"],
                                 cone=L.get("spot", SPOT_CONE_DEFAULT), blend=L.get("blend", SPOT_BLEND_DEFAULT))
    return lamp_power(L["name"])


def power_from_lumens(lm, cct, cone=None, blend=SPOT_BLEND_DEFAULT):
    """Power of a light object (Blender W) for a lamp given by its luminous flux and colour temperature, with the same conversion as
    lamp_power (white balance 4000 K): lm / (683 x Y(CCT_RGB[cct])). For rooms whose lamps are not in LAMPS (the home's kit fittings).
    SPOT lights: pass the cone (degrees, full angle, the light's "spot") and its "blend" (default the worker's 0.4); the lumens are
    then the flux that leaves through the cone: power x 1 / spot_flux_fraction(cone, blend). Without cone a spot gets point-light
    power and delivers only 5–12% of its lumens."""
    p = float(lm) / (LM_PER_W * _Y(CCT_RGB[int(cct)]))
    if cone is not None:
        p /= spot_flux_fraction(cone, blend)
    return p


def lamp_emit(name):
    """Material emission strength the visible glowing part should have: a uniform diffuse surface L = Φ / (π A), strength =
    L / 683 / Y(lamp colour)."""
    d = LAMPS[_LAMP_ALIAS.get(name, name)]
    return lamp_lumens(name) / (3.14159 * d["area"]) / LM_PER_W / _Y(lamp_color(name))


NIGHT_GLOW = 0.25    # emission strength of the night light's opal cover (target 0.2-0.3, 5-10 lm, 2200-2700 K)
# lamps whose lumen-rule glow is above GLOW_MAX: the two x0.8 lumen cuts scale their (capped) glow too: 1.0 x 0.8 x 0.8
GLOW_CAP = dict(bed_head_light=0.64, lamp_bedside=0.64)
GLOW_MAX = 1.0       # emission strength cap of the look-only glows (about 700 cd/m² at 4000 K)
# Local lamps' shades (otherwise the S06 floor lamp and changing sconce shades read blown-out white on s06_night):
# every room's table / floor / wall lamp shade glows at most SHADE_GLOW_MAX, below GLOW_MAX, as the S03 pendant (cap 0.35). Measured
# at the metered night exposure (AgX): S04's opal sconces at 0.467 and S06's shades at 0.24-0.28 had no pixel >= 240, S03's side lamp
# at 0.554 had up to 3.8 % >= 240 (home_kitchen_to_living); the lamps keep their lumens (light objects), only the look-only glow is held
SHADE_GLOW_MAX = 0.4
SHADE_LAMPS = ("lamp_bedside", "floor_lamp")            # S01's local lamps under SHADE_GLOW_MAX (bed_head_light is a strip, not a shade)

# Kit downlight (asset "downlight"): a deep anti-glare fitting, the LED lens (42.8 mm across)
# sits 45 mm up a satin-black metal cone whose mouth (67.6 mm) is the opening of the trim ring. One rule for every room's
# downlights (in place of per-room glow constants):
#   - the lit lens glows by the glow rule, following its lumens: L = lm / (pi A_lens), strength = L / 683 / Y(colour). An ambient
#     fixture's lens is not held at GLOW_MAX: the renderer has no bloom, so a lens past the clip point reads as a small white disc,
#     as in a photograph, and it lights nothing (look only);
#   - look_only=True, not "camera": the glossy metal cone mirrors the lens, so from the side (beyond ~35 deg off the vertical, where
#     the lens itself is hidden) a lit downlight shows a bright cone and an unlit one a dark cone. The light object (a spot just under
#     the lens) does all the lighting, so lux are unchanged.
DOWNLIGHT_LENS_D = 0.0428


def lens_emit(lm, cct, d=DOWNLIGHT_LENS_D):
    """Emission strength of a lit downlight lens (a disc of diameter d emitting lm lumens): lm / (pi * area) / 683 / Y(CCT)."""
    area = math.pi * (float(d) / 2.0) ** 2
    return float(lm) / (math.pi * area) / LM_PER_W / _Y(CCT_RGB[int(cct)])


def downlight_lens(body, lm, cct, obj="lens*", d=DOWNLIGHT_LENS_D):
    """Look target for a kit downlight's lens: add it to the lamp's target list next to its light, e.g.
    {"ceiling_w": [dict(light="ceiling_w"), presets.downlight_lens("downlight_w_trim", 1500, 4000)]}. Pass the lumens the light
    is given (after any room factor) and its CCT; the switch scales it with the light."""
    k = min(CCT_RGB, key=lambda c: abs(c - int(cct)))
    return dict(body=body, object=obj, look_only=True, emit=round(lens_emit(lm, k, d), 2), color=tuple(CCT_RGB[k]))


def _lamp_targets():
    t = copy.deepcopy(S01_TARGETS)
    for name, specs in t.items():
        for sp in specs:
            if sp.get("glow") == "lens":                 # a kit downlight's lens: lens_emit, not capped (see downlight_lens)
                cct = LAMPS[_LAMP_ALIAS.get(name, name)]["cct"]
                sp.update(emit=round(lens_emit(lamp_lumens(name), min(CCT_RGB, key=lambda c: abs(c - int(cct)))), 2), color=lamp_color(name))
                del sp["glow"]
            elif sp.get("look_only"):
                # glow rule: a shade's or diffuser's glow follows its lamp's lumens but its luminance
                # stays at or below ~700 cd/m² (strength 1.0), so no shade or dome is blown out; the light objects do the lighting
                cap = SHADE_GLOW_MAX if _LAMP_ALIAS.get(name, name) in SHADE_LAMPS else GLOW_MAX       # local lamp shades
                sp["emit"] = round(min(GLOW_MAX, cap, GLOW_CAP.get(_LAMP_ALIAS.get(name, name), GLOW_MAX), lamp_emit(name)), 3)
                sp["color"] = lamp_color(name)
    # the night light has no light object: its small opal cover is the light source (8 lm from a 48 cm² cover), controlled by the
    # glow target in the description; only strength and colour are given here
    # a real night light, a soft warm low glow: its cover is not lit by the lumen rule (lamp_emit gave 1.34, near white
    # on the face) but held at NIGHT_GLOW (about 100 cd/m² amber), dimmer than every other lamp's glow; S04/S05/S06 copy these values
    t["night_light_glow"] = [dict(body="night_light_light", object="dome", emit=NIGHT_GLOW, color=lamp_color("night_light"))]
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
    # daytime: the physical sun and sky of the site (daylight, applied by the renderer client to every look with a sun), every
    # lamp on (the home keeps its lights on by day).
    look["sun"] = dict(dir=sun_dir(), strength=1.0, color=DAYLIGHT["sun_color"], angle=DAYLIGHT["sun_angle"])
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
# Day: lit by the physical daylight (daylight) and the calibrated lamps, so the base exposure is a camera setting: e = 9.94 −
# EV100, here EV100 10.0 (a daylit room: 18 % grey at about 1,000 lx, the window side of a room under a clear sky); auto exposure
# moves from it (robot cameras 2.6 stops up / 1.5 down, the other cameras REVIEW_AE). sun / sky / backdrop are kept for the rooms
# that read them; daylight replaces them by the sky model's values.
DAY = dict(sun=1.0, sky=0.0, exposure=-0.06, backdrop=1.0, ae=dict(up=2.6, down=1.5))
# Auto exposure of virtual room and home viewpoints: down to 6 stops below the base (a
# sunlit exterior meters at EV100 about 15, the "sunny 16" rule: e about -5) and up to 4 renders per image, so a view that opens
# far off (a garden after an interior) still converges; clip: with the median in range, at most 1 % of the image at white (a bright
# window or balcony door in view: half a stop down per render). The robot's own cameras keep the lighting's limits (ae above) and
# one correction render. AgentView applies them per camera.
REVIEW_AE = dict(up=2.6, down=6.0, renders=4, clip=0.01)
# Virtual perspective review views render at this absolute exposure, one per time of day,
# so day and night stay comparable: auto exposure renormalised every image to the same median and made a night room read as bright
# as the day. Owner-chosen by eye on six S01 / S04 review views: day +0.5 EV over the first fixed setting (the median AE result
# under the 15 / 7.5 klx daylight, 1.205); day-night gap 60 % of the first setting's gap (median mean luma 136 by day, 126 after
# dark with every lamp on). Only indoor cameras (a ceiling or soffit within ROOF_M straight above) use it; plans (meter), cameras
# under the open sky and the robot's own cameras keep auto exposure.
REVIEW_EXPOSURE = {"day": 2.205, "after_dark": 2.75}
ROOF_M = 4.0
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
_ALL_OFF = {"emission:ceiling_main": 0.0, "emission:ceiling_bed": 0.0, "emission:ceiling_armchair": 0.0, "emission:ceiling_entry": 0.0, "emission:ceiling_entry2": 0.0, "emission:bed_head_light": 0.0, "emission:bath_light": 0.0,
            "emission:lamp_bedside_bulb": 0.0, "emission:floor_lamp_bulb": 0.0, "emission:night_light_glow": 0.0, "image:tv_screen": "off"}
# Default lamp states (used without a behaviour-layer state; tasks set their own initial state). Late night: only the night light
# and the devices' indicator lights (indicators are always on and not in this table)
DEFAULT_ON = dict(
    day=dict(_ALL_OFF, **{"emission:ceiling_main": 1.0, "emission:ceiling_bed": 1.0, "emission:ceiling_armchair": 1.0, "emission:ceiling_entry": 1.0, "emission:ceiling_entry2": 1.0, "image:tv_screen": "tv_weather"}),
    evening=dict(_ALL_OFF, **{"emission:ceiling_main": 1.0, "emission:ceiling_bed": 1.0, "emission:ceiling_armchair": 1.0, "emission:ceiling_entry": 1.0, "emission:ceiling_entry2": 1.0, "emission:lamp_bedside_bulb": 1.0,
                              "emission:floor_lamp_bulb": 1.0, "image:tv_screen": "tv_weather"}),
    late_night=dict(_ALL_OFF, **{"emission:night_light_glow": 1.0}),
)
# lamp states at night (visual states; use as s01_look(..., time="night", state=NIGHT_CASES["tv_only"]))
NIGHT_CASES = dict(
    all_on={"emission:ceiling_main": 1.0, "emission:ceiling_bed": 1.0, "emission:ceiling_armchair": 1.0, "emission:ceiling_entry": 1.0, "emission:ceiling_entry2": 1.0, "emission:bed_head_light": 1.0, "emission:bath_light": 1.0,
            "emission:lamp_bedside_bulb": 1.0, "emission:floor_lamp_bulb": 1.0, "emission:night_light_glow": 1.0, "image:tv_screen": "tv_weather"},
    bed_head_light=dict(_ALL_OFF, **{"emission:bed_head_light": 1.0}),
    bedside_lamp=dict(_ALL_OFF, **{"emission:lamp_bedside_bulb": 1.0}),
    tv_only=dict(_ALL_OFF, **{"image:tv_screen": "tv_weather"}),
    all_off=dict(_ALL_OFF, **{"emission:night_light_glow": 1.0}),          # only the night light and the garden lamps outside
)

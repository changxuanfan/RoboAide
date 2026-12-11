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
# The robot's view: default P2 = 854x480, 6 samples, OIDN HIGH / ACCURATE with albedo and normal guides, JPEG q85
# (chosen from compared quality tiers). res is the image size AgentView renders when the caller gives none.
# texture_limit, bounces and clamp are the same in every agent preset: changing them between requests rebuilds Cycles' whole
# session (about 40 s), changing only samples / size / JPEG quality does not.
AGENT_P2 = dict(
    res=(854, 480), samples=6, adaptive=0, min_samples=0,
    denoise=True, denoise_quality="HIGH", prefilter="ACCURATE", denoise_passes="RGB_ALBEDO_NORMAL", denoise_gpu=True, denoise_mix=1.0,
    max_bounces=6, diffuse_bounces=3, glossy_bounces=3, transmission_bounces=6, transparent_bounces=12,
    clamp_indirect=4.0, texture_limit="1024", file_format="JPEG", jpeg_quality=85,
    viewport_off=True,      # the scene's content is evaluated by the render depsgraph only (-0.6 to -0.9 s per view in the whole home)
    # auto exposure like a camera: visible with the lights off and at night (each camera remembers its last compensation)
    auto_exposure=dict(target=0.48, lo=0.34, hi=0.64, up=2.6, down=1.5),
)
AGENT = AGENT_P2                            # the default robot view
AGENT_MID = dict(AGENT, res=(960, 540), samples=8, jpeg_quality=92)
AGENT_HIGH = dict(AGENT, res=(960, 540), samples=16, jpeg_quality=95)
AGENT_LOWRES = dict(AGENT, res=(320, 180))  # 320x180 for comparison: the same settings at a lower resolution (alternating between the two does not trigger a scene resync)
# debugging, checking placement: the agent settings saved as PNG (32 samples + adaptive 0.1 + 2 diffuse bounces were slower and
# less accurate)
PREVIEW = dict(AGENT, file_format="PNG", auto_exposure=None)
PRESETS = dict(preview=PREVIEW, standard=STANDARD, beauty=BEAUTY, agent=AGENT, agent_p2=AGENT_P2, agent_mid=AGENT_MID,
               agent_high=AGENT_HIGH, agent_lowres=AGENT_LOWRES)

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


# Home-wide daytime sun: a morning sun from the north-east, azimuth 55° (from +y towards
# +x), elevation 25°; dir is the direction the light travels. It reaches the S03 foyer and living room and the S06 east window
# (the old south sun reached only the south windows). Every look's sun takes this direction (home_sun, applied by the renderer
# client), so single-room reviews agree with the home; rooms keep their own sun strength and colour.
SUN_DIR = (-0.742, -0.520, -0.423)


def home_sun(look):
    """look with its sun (if any) pointing along SUN_DIR; returns the same look when there is nothing to change."""
    if not look or not isinstance(look.get("sun"), dict) or tuple(look["sun"].get("dir", ())) == SUN_DIR:
        return look
    look = dict(look)
    look["sun"] = dict(look["sun"], dir=SUN_DIR)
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
    # bright daytime: the home-wide morning sun (SUN_DIR, north-east, elevation 25°), skylight fill, ceiling lamps on (care homes
    # often keep the lights on by day).
    # The values were tuned by eye and with an exposure check.
    look["sun"] = dict(dir=SUN_DIR, strength=DAY["sun"], color=(1.0, 0.90, 0.76), angle=1.2)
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

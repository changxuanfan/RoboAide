"""Assemble the scene and its people into one MuJoCo model."""
import mujoco

from roboaide import paths

# Reserved body user data pair: explicit free-root speed threshold in m/s.
SLEEP_TAG = 0x5241534C  # "RASL"

# Global physics settings, with the reason for each value and what happens with others (docs/physics.md has the measurements).
PHYSICS = dict(
    ccd_tolerance=1e-9,        # Limit spurious wheel torques on large flat box supports.
    timestep=0.001,            # against a 0.25 ms reference, 2 ms errs 2-13x more at impacts (drops from 1 m, onto cloth, a person sitting down hard),
                               # beyond what contact parameters can fix; 1 ms costs twice the CPU per simulated second. At 0.004 spring
                               # parts under 1 g and stiff position actuators diverge. docs/physics.md has the table.
    integrator="discrete",    # discrete: flex elasticity can only be computed under it; contacts and limits are implicit.
                               # Compared with the alternatives: contact calibration and the seven S01 regressions all pass, creep is smaller,
                               # limit overshoot slightly larger (a drawer flung to its stop 0.5 -> 1.5 mm). Euler diverges on stiff position actuators
    speculative=True,          # predicted contacts within the step reduce tunneling risk, though soft contact can still cross a thin panel. The room steps
                               # about 18% slower; flex, height fields and SDFs are not covered
    cone="elliptic",           # elliptic friction cone: slip-angle error 0.04°; the pyramidal cone is anisotropic, error up to 1.5°, grasps slip
    impratio=30,               # friction constraints 30 times stiffer than normal: the creep of loaded objects at rest is inversely proportional
                               # to it; at 100 grasp tests start to show spurious sideways sliding
    noslip_iterations=0,       # off. 3 iterations push creep below 0.0002 mm/s, but the whole scene is 35–45% slower; when needed, set
                               # model.opt.noslip_iterations = 3 after build
    noslip_tolerance=1e-6,
    solver="Newton",           # for the same result CG is 3 times slower, PGS 7 times
    iterations=100,            # upper bound; Newton converges in 2–5 iterations, results do not change beyond 10
    tolerance=1e-15,           # Newton stops early on a relative tolerance and the cost of the whole room is dominated by heavy objects, so the
                               # constraints of a fingertip of a few grams can stay unsolved unnoticed: with 1e-8, lying flat, the fingertip
                               # contact force on the mattress jumped from step to step (static about 2.5 N, peak 2111 N, total up to 6.7 times
                               # body weight). With 1e-12 the peak is 116 N, 1e-14 12.8 N, 1e-15 4.7 N with the total within ±2% of body
                               # weight every step; raising only the iteration limit does not help. Speed: 2% slower with sleep off, unchanged
                               # with sleep on; 0 (never stop early) is 38% slower
    solmix="series",           # how two touching geoms combine solref / solimp (MuJoCo 4.1 option; per-geom solmix weights are gone):
                               # stiffnesses in series, so the softer side dominates as two real elastic bodies do (a cushion on a
                               # table: 0.02 and 0.004 s give 0.014 s); "average" would make a hard table half as soft as a cushion
    fricmix="max",             # friction of a pair = the larger coefficient (the MuJoCo default, written out): materials.py gives each
                               # material's coefficient on a hard smooth surface, and against a table of 57 real material pairs "max"
                               # is in range for 56 (geometric 41, min 34); glides keep priority 1 for their own low value
    solref="0.004 1.5",        # default contact: time constant 4 ms (hard materials; the two-step lower bound at 2 ms, kept at 1 ms: four steps), damping ratio 1.5
                               # (overdamped, no bounce on landing, no long rattling). Soft materials get their own in CONTACT of
                               # roboaide/physics/materials.py. Compared with 5 ms, falls sink about 12% less (1.0 m/s
                               # into a board: 12.0 mm instead of 13.9 mm), so thin boards are less often passed through; the grip pads
                               # are softened to match (hands.PAD_SOLREF)
    solimp="0.99 0.999 0.001 0.5 2",   # impedance 0.99: the constraint lets through only 1% of the applied force (another source of creep);
                                       # grasp tests become unstable at 0.995
    sleep=False,               # sleep off by default: settling and acceptance must see the real drift and overlaps. Real runs switch it on
                               # with setup() in roboaide/physics/speed.py (2.4 times faster or more)
    sleep_tolerance=1e-3,      # MuJoCo default; at 1e-4 slowly creeping things never fall asleep and the speed drops 13%. A tree
                               # sleeps after mjMINAWAKE = 10 consecutive steps below it (an engine constant): a 10 ms rest window
                               # at 1 ms (20 ms at the former 2 ms; a 0.3 kg box fell asleep after 0.288 s instead of 0.300 s)
)
OPTION = ('<option ccd_tolerance="{ccd_tolerance}" timestep="{timestep}" integrator="{integrator}" cone="{cone}" impratio="{impratio}" noslip_iterations="{noslip_iterations}" '
          'noslip_tolerance="{noslip_tolerance}" solmix="{solmix}" fricmix="{fricmix}" solver="{solver}" iterations="{iterations}" tolerance="{tolerance}" sleep_tolerance="{sleep_tolerance}">'
          '<flag multiccd="enable" sleep="{sleep_flag}" speculative="{speculative_flag}"{flags}/></option>')


def head(physics=None, flags=""):
    """The model from <mujoco> up to and including <default>. Uses PHYSICS when physics is not given."""
    p = dict(PHYSICS, **(physics or {}))
    p["sleep_flag"] = "enable" if p.get("sleep") else "disable"
    p["speculative_flag"] = "enable" if p.get("speculative") else "disable"
    return ("<mujoco>\n" + OPTION.format(flags=flags, **p) + """
<visual><global offwidth="1920" offheight="1080"/><quality shadowsize="4096"/>
<headlight ambient="0.35 0.35 0.35" diffuse="0.35 0.35 0.35" specular="0 0 0"/></visual>
<default><geom solref="%s" solimp="%s"/><equality solref="%s"/><default class="humancap"><geom contype="0" conaffinity="0" group="3" rgba="1 0.3 0.3 0.4"/></default></default>
""" % (p["solref"], p["solimp"], f'{2 * float(p["timestep"]):g} 1'))



def __getattr__(name):
    """model.HEAD: head() built from PHYSICS when it is read, so a change of PHYSICS (a timestep A/B in one process) applies to every
    model compiled afterwards. A string made once at import would keep the values of that moment."""
    if name == "HEAD":
        return head()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

# The engine options a robot or rig compiled on its own copies from the room (copy_options), so a standalone compile behaves as the
# room does; attached to a scene the scene's options apply anyway.
OPTION_FIELDS = ("ccd_tolerance", "timestep", "integrator", "cone", "impratio", "noslip_iterations", "noslip_tolerance", "solver", "iterations", "tolerance",
                 "sleep_tolerance", "solmix", "fricmix", "enableflags", "disableflags")


def copy_options(spec, physics=None):
    """Copy every engine option of head(physics) onto an MjSpec (a vendor model keeps its own <option> otherwise: RB-Y1 ships
    implicitfast, impratio 10, noslip 3). Returns the spec."""
    ref = mujoco.MjSpec.from_string(head(physics) + "<worldbody/></mujoco>")
    for k in OPTION_FIELDS:
        setattr(spec.option, k, getattr(ref.option, k))
    return spec


def scene_spec(scene, humans=()):
    """The MjSpec of a scene: scene = {'assets', 'world', optional 'equality', 'actuator', 'contact', 'memory'} plus the residents' bodies, skins,
    tendons and equalities; big static bodies are split (sim_speed.split_static). The one place where a scene becomes a model: build() below
    and the robot route (robots.attach) both start from it."""
    # the resident's couplings, tendon limits and passive resistance are not in the body tree: Human.extra_xml() gives them
    extra = [h.extra_xml() if hasattr(h, "extra_xml") else {} for h in humans]
    tendon = "".join(e.get("tendon", "") for e in extra)
    xml = (head() + "<asset>" + scene["assets"] + "</asset><worldbody>" + scene["world"]
           + "".join(h.body_xml() for h in humans) + "</worldbody><deformable>"
           + "".join(h.skin_xml() for h in humans) + "</deformable>" + (f"<tendon>{tendon}</tendon>" if tendon else "")
           + "<equality>" + scene.get("equality", "") + "".join(e.get("equality", "") for e in extra) + "</equality><actuator>"
           + scene.get("actuator", "") + "</actuator><contact>" + scene.get("contact", "") + "</contact></mujoco>")
    # when the estimated memory of a small scene (only the bed and resident) is too small for the flex mattress contacts, the scene
    # gives it (e.g. "600M")
    if scene.get("memory"):
        i = xml.index(">", xml.index("<mujoco")) + 1
        xml = xml[:i] + f'<size memory="{scene["memory"]}"/>' + xml[i:]
    try:
        spec = mujoco.MjSpec.from_string(xml)
    except ValueError as e:                        # keep the XML that did not parse: seen twice ("unknown error in attribute 'quat'") and not reproduced
        import os
        import re
        import tempfile
        d = os.path.join(paths.ROOT, "out", "failed_builds")
        try:
            os.makedirs(d, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=d, mode="w", encoding="utf-8", suffix=".xml", delete=False) as f:
                f.write(xml)
        except OSError as error:                  # a read-only checkout must still report the parse error
            raise ValueError(f"{e}; could not save the XML: {error}") from e
        bad = re.findall(r'<[^<>]*(?:nan|inf)[^<>]*>', xml)[:3]
        raise ValueError(f"{e}; the XML is kept at {f.name}" + (f"; elements with nan/inf: {bad}" if bad else "")) from e
    from . import table_rules as table_rules
    if scene.get("physics_rules"):                 # a room's own rule switches (room_state.json "physics_rules"), on its own elements
        with table_rules.scoped(scene["physics_rules"]):
            table_rules.apply_spec(spec, names=scene.get("physics_rules_names"))
    elif table_rules.any_on():                           # process-wide switches (off by default; off = untouched spec)
        table_rules.apply_spec(spec)
    from . import speed
    speed.split_static(spec)                   # big static bodies into <= 32-geom pieces (physics unchanged)
    if speed.SPLIT_WORLD:                      # the world body's look skins and collision into small static bodies (unchanged too)
        speed.split_world(spec)
    return spec


def build(scene, humans=()):
    """scene: {'assets','world'}. Returns (model, data)."""
    spec = scene_spec(scene, humans)
    from roboaide.physics import (
        drag,  # air drag: fillers for geomless massive bodies (no-op without fluid proxies)
    )
    drag.prepare_spec(spec)
    model = compile_scene(spec)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    for h in humans:
        h.bind(model, data)
    return model, data


def compile_scene(spec):
    """Compile a scene's spec (after drag.prepare_spec): the compiled model with the constraints' light-part floor
    (materials.constraint_floor). Every scene compile goes through here: build(), the robot routes and the home."""
    from roboaide.physics import materials
    model = spec.compile()
    materials.constraint_floor(model)
    follower_limits(model)
    return model


FOLLOWER_MARGIN = 1e-3       # rad or m past the coupled value at the driver's end, so the follower's stop never fights the coupling
FOLLOWER_TOL = 1e-4          # a coupled value this close to the stop is the stop itself (fitted couplings end on it to a few um)


def follower_limits(model):
    """Joint couplings (equality joint1 = poly(joint2)) whose follower's stop lies inside the travel the coupling gives it: the
    follower's range is widened, in place, to the coupled value at the driver's ends plus FOLLOWER_MARGIN. Otherwise, at the
    driver's far end, the follower's limit and the coupling act against each other (a kitchen scale's pointer 0.22 rad past its
    stop, an umbrella's runner 6 mm past its end). Returns {follower joint name: (old range, new range)}."""
    import numpy as np
    m, out = model, {}
    for e in range(m.neq):
        if m.eq_type[e] != mujoco.mjtEq.mjEQ_JOINT or m.eq_obj2id[e] < 0:
            continue
        f, drv = int(m.eq_obj1id[e]), int(m.eq_obj2id[e])
        if not (m.jnt_limited[f] and m.jnt_limited[drv]):
            continue
        p = m.eq_data[e, :5]
        x0, y0 = m.qpos0[m.jnt_qposadr[drv]], m.qpos0[m.jnt_qposadr[f]]
        ys = [y0 + sum(p[k] * (x - x0) ** k for k in range(5)) for x in np.linspace(*m.jnt_range[drv], 65)]
        lo, hi = m.jnt_range[f]
        new = (min(ys) - FOLLOWER_MARGIN if min(ys) < lo - FOLLOWER_TOL else lo, max(ys) + FOLLOWER_MARGIN if max(ys) > hi + FOLLOWER_TOL else hi)
        if new != (lo, hi):
            out[m.joint(f).name] = ((float(lo), float(hi)), (float(new[0]), float(new[1])))
            m.jnt_range[f] = new
    return out


_FREE = {}


def set_joint(model, data, name, value):
    data.qpos[model.jnt_qposadr[model.joint(name).id]] = value

"""S06 crib mobile: the published asset `crib_mobile` (built by the S06 asset builder crib_mobile, felt figures generated), same joints.

A clamp base on the crib's fixed (rear) top rail, a 0.45 m upright and a 0.35 m arm reaching over the mattress, and a hanger
(`<p>_hanger`, hinge about z) with five hanging felt figures (the asset's figures are generated objects; here plain shapes without
collision). The clamp is a screw knob (`<p>_knob`, 0 = tight, up to 360 deg loose); the clamp's grip is a weld constraint
`<p>_clamp` between the crib and the mobile. `S06Mobile` holds the weld while the knob is tight and the base sits on its seat, drops
it when the knob is loosened (the mobile can then be lifted off), and welds again (capturing the pose of that moment) when the base is
put back on the seat and tightened. A press of the button (`<p>_button`) starts or stops the slow turn of the hanger (0.6 rad/s,
about 6 turns a minute) with its tune; it stops on its own after `run_s` (15 min, design value).
"""
import math

from roboaide.behaviors.core import Behavior, In, Obs, Out, register, stable_gain

from .common import published_parts

UP, ARM = 0.45, 0.35


ASSET = "crib_mobile"
# The five needle-felted figures whose looks hang on the mobile's hanger; each is also a published object of its own (with collision
# and mass) for the times one is handled alone (a figure off the mobile).
FIGURES = ("felt_fox", "felt_sheep", "felt_whale", "felt_bird", "felt_bear")


parts = published_parts(ASSET, "mobile", "pos is the clamp seat on top of the rail (the asset origin); the arm reaches along local -y "
                                         "(over the mattress). Root body <p>_base.")


def xml(p="mobile", pos=(0, 0, 0), yaw=0.0):
    return parts(p, pos, yaw)[0]


def equality(p="mobile", seat_body="crib_frame"):
    """The clamp's grip: crib (or the seat body) first, the mobile second (the attach rule: body1 = seat side)."""
    return f'<weld name="{p}_clamp" body1="{seat_body}" body2="{p}_base" active="true" solref="0.005 1"/>'


def set_state(model, data, p="mobile", running=False):
    """Opening state: the button released at its rest (the settle runs without behaviours, so the button sinks onto its pressed limit
    under gravity and a World started there counts a press at once) and the hanger still; running=True is left to a press."""
    import mujoco
    for jn in (f"{p}_button", f"{p}_hanger"):
        j = model.joint(jn)
        data.qpos[j.qposadr[0]] = model.qpos0[j.qposadr[0]]
        data.qvel[j.dofadr[0]] = 0.0
    mujoco.mj_forward(model, data)


def bindings(p="mobile", seat_body="crib_frame", seat_pos=(0, 0, 0), seat_yaw=0.0):
    """seat_pos/seat_yaw: where the clamp sits, in the seat body's frame."""
    a = math.radians(seat_yaw) / 2
    specs = [dict(name=f"{p}_button", type="SpringReturnButton", bind=dict(joint=f"{p}_button", spring=f"{p}_button", damping=f"{p}_button"),
                  params=dict(force=3.0)),
             dict(name=p, type="S06Mobile", bind=dict(knob=f"{p}_knob", base=f"{p}_base", seat=f"{p}_seat", press=f"{p}_button.press_count",
                                                      hanger_vel=f"{p}_hanger", motor=f"{p}_hanger", weld=f"{p}_clamp", capture=f"{p}_clamp"))]
    return specs, {f"{p}_seat": dict(body=seat_body, pos=tuple(seat_pos), quat=(math.cos(a), 0, 0, math.sin(a)))}


@register
class S06Mobile(Behavior):
    """Clamp (weld held while the knob is tight and the base on its seat), removal, and the timed motor of the hanger."""
    every_s = 0.004
    feedback = ("motor",)
    contract = "Knob hinge (0 tight), the mobile body and a seat frame on the crib rail, a weld <p>_clamp (crib first), a button press counter, the hanger hinge."
    inputs = dict(knob=In("joint_pos", "clamp knob"), base=In("body_pose", "the mobile"), seat=In("frame_pose", "clamp seat on the rail"),
                  press=In("observable", "button press counter"), hanger_vel=In("joint_vel", "hanger hinge"), t=In("time"))
    outputs = dict(weld=Out("equality_active", "clamp weld"), capture=Out("equality_capture", "clamp weld, re-locked at the pose of re-clamping"),
                   motor=Out("joint_force", "hanger motor torque"))
    params = dict(tight_deg=(20.0, "°", "knob within this of 0 is tight"), seat_tol=(0.015, "m", "base within this of the seat can clamp"),
                  removed_m=(0.05, "m", "base this far from the seat counts as removed"), speed=(0.6, "rad/s", "hanger speed"),
                  torque_max=(0.01, "N·m", "motor torque limit"), run_s=(900.0, "s", "auto stop"))
    observables = dict(knob_tight=Obs("bool", "", "clamp knob tight"), clamped=Obs("bool", "", "clamped on the rail (weld active)"),
                       on_crib=Obs("bool", "", "base within seat_tol of its seat"), removed=Obs("bool", "", "base at least removed_m from its seat"),
                       running=Obs("bool", "", "hanger motor and tune on"), run_left_s=Obs("float", "s", "time left before the auto stop"))

    def setup(self, info):
        self.s.update(knob_tight=True, clamped=True, on_crib=True, removed=False, running=False, run_left_s=0.0, _press=0, _t0=0.0)
        self.rel = None

    def step(self, inp, dt):
        s, p = self.s, self.p
        (bp, _bR), (sp, _sR) = inp["base"], inp["seat"]
        d = float(((bp - sp) ** 2).sum() ** 0.5)
        tight = abs(math.degrees(inp["knob"])) <= p["tight_deg"]
        on = d <= p["seat_tol"]
        out = {}
        if s["clamped"] and not tight:
            s["clamped"] = False
            out["weld"] = False
        elif not s["clamped"] and tight and on:
            s["clamped"] = True
            out.update(capture=True, weld=True)
        press = int(inp["press"])
        if press > s["_press"]:
            s["running"] = not s["running"]
            s["_t0"] = inp["t"]
        s["_press"] = press
        if s["running"] and inp["t"] - s["_t0"] >= p["run_s"]:
            s["running"] = False
        s["run_left_s"] = max(p["run_s"] - (inp["t"] - s["_t0"]), 0.0) if s["running"] else 0.0
        w = inp["hanger_vel"]
        g = stable_gain(0.05, inp.get("motor.m_eff"), dt)          # speed-loop gain, within what the hanger's inertia allows at this rate,
        ff = inp.get("motor.damping", 0.0) * p["speed"]           # plus the torque that holds the set speed against the joint's own drag
        tau = max(-p["torque_max"], min(p["torque_max"], ff + g * (p["speed"] - w))) if s["running"] else 0.0
        out["motor"] = tau
        s.update(knob_tight=bool(tight), on_crib=bool(on), removed=bool(d >= p["removed_m"]))
        return out

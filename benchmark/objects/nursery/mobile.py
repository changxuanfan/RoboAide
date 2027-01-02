"""S06 crib mobile with a removable clamp and one motor-driven hanger.

The ring, cords and five felt figures share the hanger's rigid contact geometry
and distributed inertia. They do not swing independently. Tightening the knob
at the rail engages the clamp weld. A button toggles the tune and a 0.6 rad/s
speed target; playback stops automatically after 15 minutes by default.
"""

import hashlib
import json
import math
from pathlib import Path

from robocare import paths
from robocare.behaviors.core import Behavior, In, Obs, Out, register, stable_gain

from .common import published

UP, ARM = 0.45, 0.35
ASSET = "crib_mobile"
# Separate objects supply the individual figures' reference masses, not five extra bodies.
FIGURES = ("felt_fox", "felt_sheep", "felt_whale", "felt_bird", "felt_bear")
# Woodland edition. Contact rules pin the physics files. Visual revisions
# are identified by the asset manifest used by this checkout.
_CONTACT_FILES = {
    "object.json": "594de4e0db42c65bff449a4531d0e94e4d10453edc53164f4bd4c6c51af9c2ec",
    "collision.npz": "d5a53f4a347c1bda86fddf4edddb1c72088aa55df5a1ef3fa40d98251fdc67a5",
}


def _check_contact_files(folder, files, row):
    """Reject the old hub-only pack or stale self-contact rules before emitting any geometry."""
    from robocare.physics import selfcollide

    mesh = files.get(f"objects/{ASSET}/mesh.glb", {}).get("sha256")
    for name, expected in {**_CONTACT_FILES, "mesh.glb": mesh}.items():
        entry = files.get(f"objects/{ASSET}/{name}", {})
        if (
            not expected
            or entry.get("sha256") != expected
            or hashlib.sha256((folder / name).read_bytes()).hexdigest() != expected
        ):
            raise RuntimeError(
                f"Unmatched crib mobile {name}; install the asset pack that matches this checkout (docs/crib-mobile.md)"
            )
    meta = json.loads((folder / "object.json").read_bytes())
    if (
        row.get("signature") != selfcollide.signature(meta)
        or row.get("n_geoms") != len(selfcollide.geom_names(meta))
        or row.get("pairs") != [["base_c6", "button_body_c0", "collide"]]
        or row.get("exclude_bodies") != []
    ):
        raise RuntimeError("Unmatched crib mobile self-contact rules")


def parts(p="mobile", pos=(0, 0, 0), yaw=0.0, fixed=False):
    """Place the clamp seat at pos, with the arm along local -y and root body <p>_base."""
    from robocare.physics import selfcollide

    manifest = paths.read_pack_manifest(paths.ASSETS, paths.pack_release(), strict=True)
    row = selfcollide.table()["assets"].get(ASSET, {})
    _check_contact_files(Path(paths.OBJECTS) / ASSET, manifest["files"], row)
    return published(ASSET, p, pos, yaw, fixed)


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
    specs = [
        dict(
            name=f"{p}_button",
            type="SpringReturnButton",
            bind=dict(joint=f"{p}_button", spring=f"{p}_button", damping=f"{p}_button"),
            params=dict(force=3.0),
        ),
        dict(
            name=p,
            type="S06Mobile",
            bind=dict(
                knob=f"{p}_knob",
                base=f"{p}_base",
                seat=f"{p}_seat",
                press=f"{p}_button.press_count",
                indicator=f"{p}_led",
                hanger_vel=f"{p}_hanger",
                motor=f"{p}_hanger",
                weld=f"{p}_clamp",
                capture=f"{p}_clamp",
            ),
        ),
    ]
    return specs, {f"{p}_seat": dict(body=seat_body, pos=tuple(seat_pos), quat=(math.cos(a), 0, 0, math.sin(a)))}


@register
class S06Mobile(Behavior):
    """Clamp (weld held while the knob is tight and the base on its seat), removal, and the timed motor of the hanger."""

    fields = ("sound",)
    every_s = 0.004
    feedback = ("motor",)
    contract = "Knob hinge (0 tight), the mobile body and a seat frame on the crib rail, a weld <p>_clamp (crib first), a button press counter, the hanger hinge."
    inputs = dict(
        knob=In("joint_pos", "clamp knob"),
        base=In("body_pose", "the mobile"),
        seat=In("frame_pose", "clamp seat on the rail"),
        press=In("observable", "button press counter"),
        hanger_vel=In("joint_vel", "hanger hinge"),
        t=In("time"),
    )
    outputs = dict(
        weld=Out("equality_active", "clamp weld"),
        capture=Out("equality_capture", "clamp weld, re-locked at the pose of re-clamping"),
        motor=Out("joint_force", "hanger motor torque"),
        indicator=Out("emission", "status light on the arm while playing", required=False),
    )
    params = dict(
        tight_deg=(20.0, "°", "knob within this of 0 is tight"),
        seat_tol=(0.015, "m", "base within this of the seat can clamp"),
        removed_m=(0.05, "m", "base this far from the seat counts as removed"),
        speed=(0.6, "rad/s", "hanger speed"),
        torque_max=(0.01, "N·m", "motor torque limit"),
        run_s=(900.0, "s", "auto stop"),
        tune_db=(40.0, "dB(A)", "music box at one metre, 10 dB below the nursery white-noise machine"),
    )
    observables = dict(
        knob_tight=Obs("bool", "", "clamp knob tight"),
        clamped=Obs("bool", "", "clamped on the rail (weld active)"),
        on_crib=Obs("bool", "", "base within seat_tol of its seat"),
        removed=Obs("bool", "", "base at least removed_m from its seat"),
        running=Obs("bool", "", "hanger motor and tune on"),
        run_left_s=Obs("float", "s", "time left before the auto stop"),
    )

    def setup(self, info):
        self.s.update(
            knob_tight=True, clamped=True, on_crib=True, removed=False, running=False, run_left_s=0.0, _press=0, _t0=0.0
        )
        self.rel = None
        self.s["_next_phrase"] = 0.0
        return dict(indicator=0.0)

    def step(self, inp, dt):
        s, p = self.s, self.p
        (bp, bR), (sp, _sR) = inp["base"], inp["seat"]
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
        was_running = s["running"]
        press = int(inp["press"])
        if press > s["_press"]:
            s["running"] = not s["running"]
            s["_t0"] = inp["t"]
        s["_press"] = press
        if s["running"] and inp["t"] - s["_t0"] >= p["run_s"]:
            s["running"] = False
        s["run_left_s"] = max(p["run_s"] - (inp["t"] - s["_t0"]), 0.0) if s["running"] else 0.0
        if was_running != s["running"]:
            out["indicator"] = [0.65, 0.09, 0.92, 0.54] if s["running"] else 0.0
            s["_next_phrase"] = inp["t"]
        # One event per phrase, matching the cadence of other nursery audio.
        if s["running"] and inp["t"] >= s["_next_phrase"]:
            self.f["sound"].emit(
                self.name, "music_box", position=bp + bR @ (0.0, 0.0, 0.434), time=inp["t"], loudness_db=p["tune_db"]
            )
            s["_next_phrase"] += 5.0
        w = inp["hanger_vel"]
        g = stable_gain(
            0.05, inp.get("motor.m_eff"), dt
        )  # speed-loop gain, within what the hanger's inertia allows at this rate,
        ff = (
            inp.get("motor.damping", 0.0) * p["speed"]
        )  # plus the torque that holds the set speed against the joint's own drag
        tau = max(-p["torque_max"], min(p["torque_max"], ff + g * (p["speed"] - w))) if s["running"] else 0.0
        out["motor"] = tau
        s.update(knob_tight=bool(tight), on_crib=bool(on), removed=bool(d >= p["removed_m"]))
        return out

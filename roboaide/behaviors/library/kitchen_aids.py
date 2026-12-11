"""Air-pump thermos (airpot), lever rice bin, spring dial kitchen scale, adjustable quad cane.

What is real physics and what is computed:
    GrainCounter  real: how the grains move. Computed: only how many are in each region and how many each stroke delivered.
    DialScale     real: the pointer and dial angles (spring, rack, real contact forces on the pan). Computed: angle -> grams and the
                  history of steady readings.
The air pump (AirPump), the level float (FollowValue), the lid latch (Latch), the lock (BistableRocker) and the cane's pin
(PinLatch) are existing types of roboaide.behaviors.devices; the binding helpers below combine them.

Ported from an earlier prototype (not in this repository), logic unchanged.
"""
import math

import numpy as np

from roboaide.behaviors.core import Behavior, BindingError, In, Obs, Out, _frac, register, travel


@register
class GrainCounter(Behavior):
    """Counts grains: each region is a box on a frame (`half` gives its three half lengths); counts how many of a set of small
    bodies are inside each. With a lever bound it also splits by stroke: one press (past press_frac, back below release_frac, then
    settle_s for the grains to land) adds the outlet region's increase to per_stroke. Reads poses and counts, nothing else: how
    the grains move is physics."""
    every = 25
    contract = ("Grains are free bodies; every region has a frame (origin at the region's centre) and its three half lengths under "
                "the same name in `half`. Regions may ride on moving bodies (metering chamber, catch box).")
    inputs = dict(grains=In("body_pose", "the grains to count (body names)", many=True), regions=In("frame_pose", "{region: frame}", many=True),
                  lever=In("joint_pos", "lever joint", required=False), t=In("time"))
    outputs = dict(counter=Out("text", "the dose counter wheel"))
    params = dict(half=({}, "m", "{region: [hx, hy, hz]} half lengths of the region box (in its frame)"),
                  outlet=("drawer", "", "region the doses fall into"), press_frac=(0.9, "", "lever travel above this is pressed home"),
                  release_frac=(0.1, "", "below this is released"), settle_s=(0.8, "s", "wait this long after release before counting the stroke"),
                  stuck_s=(3.0, "s", "lever held half way longer than this counts as stuck"))
    observables = dict(counts=Obs("dict", "grains", "{region: count}"), outside=Obs("int", "grains", "grains in no region (spilt or falling)"),
                       total=Obs("int", "grains", "number of grains"), strokes=Obs("int", "", "strokes pressed home"),
                       per_stroke=Obs("list", "grains", "outlet increase per stroke"), last_stroke=Obs("int", "grains", "the last stroke's dose, -1 before"),
                       partial_strokes=Obs("int", "", "strokes released before pressed home"), lever_frac=Obs("float", "", "lever travel now"),
                       stuck=Obs("bool", "", "lever stuck half way"), counter_text=Obs("str", "", "three digits on the counter wheel"))

    def setup(self, info):
        p = self.p
        if not isinstance(info.get("regions"), dict) or not info["regions"]:
            raise BindingError(f"behaviour {self.name} (GrainCounter): regions must be {{region: frame}}")
        miss = [k for k in info["regions"] if k not in p["half"]]
        if miss:
            raise BindingError(f"behaviour {self.name} (GrainCounter): parameter half lacks the half lengths of {miss}")
        self.names = list(info["regions"])
        self.H = np.array([p["half"][k] for k in self.names], float)
        self.lv = travel(info["lever"], "auto", self.name) if "lever" in info else None
        self.s.update(counts={k: 0 for k in self.names}, outside=0, total=len(info["grains"]), strokes=0, per_stroke=[], last_stroke=-1,
                      partial_strokes=0, lever_frac=0.0, stuck=False, counter_text="000", _phase="idle", _base=0, _t=0.0, _full=False, _mid=0.0)

    def step(self, inp, dt):
        s, p = self.s, self.p
        P = np.array([g[0] for g in inp["grains"]])
        free = np.ones(len(P), bool)
        for k, h in zip(self.names, self.H):
            o, R = inp["regions"][k]
            L = np.abs((P - o) @ R)
            inside = np.all(L <= h, axis=1) & free
            free &= ~inside
            s["counts"][k] = int(inside.sum())
        s["outside"] = int(free.sum())
        if self.lv is None:
            return None
        f = _frac(inp["lever"], self.lv[0], self.lv[1])
        s["lever_frac"] = f
        out = s["counts"].get(p["outlet"], 0)
        ph = s["_phase"]
        if ph == "idle" and f > p["release_frac"]:
            s.update(_phase="stroke", _base=out, _full=False, _mid=0.0)
        elif ph == "stroke":
            if f > p["press_frac"] and not s["_full"]:
                s["_full"] = True
                s["strokes"] += 1
                s["counter_text"] = f"{s['strokes'] % 1000:03d}"
            s["_mid"] = s["_mid"] + dt if p["release_frac"] < f < p["press_frac"] else 0.0
            s["stuck"] = s["_mid"] > p["stuck_s"]
            if f < p["release_frac"]:
                s.update(_phase="settle", _t=inp["t"], stuck=False)
        elif ph == "settle":
            if f > p["release_frac"] or inp["t"] - s["_t"] >= p["settle_s"]:
                if s["_full"]:
                    s["per_stroke"].append(out - s["_base"])
                    s["last_stroke"] = out - s["_base"]
                else:
                    s["partial_strokes"] += 1
                s["_phase"] = "idle"
        return dict(counter=s["counter_text"])


@register
class DialScale(Behavior):
    """Reading of a spring dial scale: pointer angle minus dial angle, full_scale_g per turn. How the pointer turns is physics
    (spring, rack, the real forces on the pan); this converts and keeps a history: a reading that stays within stable_eps_g for
    stable_s is a steady reading, recorded in history when it differs from the previous steady reading by more than stable_eps_g."""
    every = 5
    contract = "Pointer joint (hinge, zero at qpos0, positive = larger reading); optional dial joint (turned to tare; same axis and sense)."
    inputs = dict(pointer=In("joint_pos", "pointer joint"), dial=In("joint_pos", "turnable dial joint", required=False), t=In("time"))
    outputs = dict(needle=Out("value", "pointer angle relative to the dial (deg)"))
    params = dict(full_scale_g=(2000.0, "g", "grams per pointer turn"), stable_eps_g=(2.0, "g", "changes within this count as still"),
                  stable_s=(0.5, "s", "still for this long is steady"), tare_eps_g=(3.0, "g", "dial turned more than this counts as tared"))
    observables = dict(grams=Obs("float", "g", "reading on the dial (pointer relative to dial)"), gross_g=Obs("float", "g", "total load on the pan (pointer relative to housing)"),
                       zero_offset_g=Obs("float", "g", "how far the dial was turned (tare)"), tared=Obs("bool", "", "dial off zero (tared)"),
                       stable=Obs("bool", "", "reading steady"), stable_g=Obs("float", "g", "last steady reading"), peak_g=Obs("float", "g", "largest reading"),
                       overload=Obs("bool", "", "over full scale"), history=Obs("list", "", "steady reading changes: [time s, reading g, tare g], last 100"))

    def setup(self, info):
        self.p0 = info["pointer"]["qpos0"]
        self.d0 = info["dial"]["qpos0"] if "dial" in info else 0.0
        self.k = self.p["full_scale_g"] / (2 * math.pi)
        self.s.update(grams=0.0, gross_g=0.0, zero_offset_g=0.0, tared=False, stable=True, stable_g=0.0, peak_g=0.0, overload=False, history=[],
                      _ref=0.0, _since=0.0)

    def step(self, inp, dt):
        s, p = self.s, self.p
        gross = (inp["pointer"] - self.p0) * self.k
        off = (inp["dial"] - self.d0) * self.k if "dial" in inp else 0.0
        g = gross - off
        s.update(grams=g, gross_g=gross, zero_offset_g=off, tared=abs(off) > p["tare_eps_g"], overload=gross > p["full_scale_g"], peak_g=max(s["peak_g"], g))
        if abs(g - s["_ref"]) > p["stable_eps_g"]:
            s["_ref"], s["_since"], s["stable"] = g, 0.0, False
        else:
            s["_since"] += dt
            if s["_since"] >= p["stable_s"] and not s["stable"]:
                s["stable"] = True
                if abs(g - s["stable_g"]) > p["stable_eps_g"]:
                    s["history"].append([round(inp["t"], 2), round(g, 1), round(off, 1)])
                    del s["history"][:-100]
                s["stable_g"] = g
        return dict(needle=round(math.degrees(inp["pointer"] - (inp["dial"] if "dial" in inp else 0.0)), 1))


# ---------------------------------------------------------------- binding helpers (P: the instance prefix; defaults are the published names)
def bindings_airpot(P="airpot_pump", stopper="stopper_airpot", volume_l=2.4, temp_c=92.0, name="airpot"):
    """Air-pump thermos. Frames to register (object.json frames): '<P>_opening', '<P>_outlet', '<P>_neck_seat', '<stopper>_seat'."""
    return [dict(name=name, type="LiquidContainer", bind=dict(opening=f"{P}_opening", lid=f"{P}_lid"),
                 params=dict(capacity_l=3.0, radius=0.070, height=0.200, volume_l=volume_l, temp_c=temp_c, c_dry=600.0, loss_w_per_k=0.8,
                             closed_loss_w_per_k=0.06, q_max=0.15)),
            dict(name=f"{name}_lock", type="BistableRocker", bind=dict(joint=f"{P}_lock", spring=f"{P}_lock", damping=f"{P}_lock"),
                 params=dict(torque=0.06, on_side="hi", initial="auto")),
            dict(name=f"{name}_latch", type="Latch", bind=dict(door=f"{P}_lid", handles=[f"{P}_lid_release"], door_range=f"{P}_lid"),
                 params=dict(release_angle=0.0025, tol=0.03, play=0.004, open_tol=0.15)),
            dict(name=f"{name}_pump", type="AirPump", bind=dict(pump=f"{P}_pump", outlet=f"{P}_outlet", lid=f"{P}_lid", lock=f"{P}_lock", stream=f"{P}_stream",
                                                               steam=f"{P}_steam", **(dict(stopper=f"{stopper}_seat", seat=f"{P}_neck_seat") if stopper else {})),
                 params=dict(source=name, dose_l=0.070)),
            dict(name=f"{name}_float", type="FollowValue", bind=dict(value=f"{name}.fill_frac", joint=f"{P}_level_float", spring=f"{P}_level_float"),
                 params=dict(stiffness=200.0))]


def bindings_rice_bin(grains, P="rice_bin_lever", drawer="grain_catch_box", half=None, name="rice_bin", extra_regions=None, extra_half=None):
    """Lever rice bin. grains: grain body names ('<prefix>_grain'); half: the regions of the two objects' object.json (hopper,
    chamber; the catch box's inside). extra_regions / extra_half add more places to count (a pouch, a rice-cooker pot, a scale bowl)."""
    regions = dict(hopper=f"{P}_hopper", chamber=f"{P}_chamber", drawer=f"{drawer}_inside", **(extra_regions or {}))
    return [dict(name=name, type="GrainCounter", bind=dict(grains=list(grains), regions=regions, lever=f"{P}_lever", counter=f"{P}_counter"),
                 params=dict(half=dict(half or {}, **(extra_half or {})), outlet="drawer"))]


def bindings_kitchen_scale(P="kitchen_scale_dial", name="kitchen_scale"):
    return [dict(name=name, type="DialScale", bind=dict(pointer=f"{P}_pointer", dial=f"{P}_dial", needle=f"{P}_needle"), params=dict(full_scale_g=2000.0))]


def bindings_quad_cane(P="walking_cane_quad", name="quad_cane"):
    return [dict(name=name, type="PinLatch", bind=dict(slide=f"{P}_telescope", pin=f"{P}_pin", collar=f"{P}_collar", slide_friction=f"{P}_telescope", body=f"{P}_lower"),
                 params=dict(pitch=0.0254, n_holes=10, grip_height0=0.7165))]

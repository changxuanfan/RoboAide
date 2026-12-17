"""Air-pump thermos (airpot), spring dial kitchen scale, adjustable quad cane.

What is real physics and what is computed:
    DialScale     real: the pointer and dial angles (spring, rack, real contact forces on the pan). Computed: angle -> grams and the
                  history of steady readings.
The air pump (AirPump), the level float (FollowValue), the lid latch (Latch), the lock (BistableRocker) and the cane's pin
(PinLatch) are existing types of roboaide.behaviors.devices; the binding helpers below combine them.

Ported from an earlier implementation, logic unchanged.
"""
import math

from roboaide.behaviors.core import Behavior, In, Obs, Out, register


@register
class DialScale(Behavior):
    """Reading of a spring dial scale: pointer angle minus dial angle, full_scale_g per turn. How the pointer turns is physics
    (spring, rack, the real forces on the pan); this converts and keeps a history: a reading that stays within stable_eps_g for
    stable_s is a steady reading, recorded in history when it differs from the previous steady reading by more than stable_eps_g."""
    every_s = 0.01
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
                 params=dict(torque=0.06, on_side="hi", initial="auto", role="lever")),
            dict(name=f"{name}_latch", type="Latch", bind=dict(door=f"{P}_lid", handles=[f"{P}_lid_release"], door_range=f"{P}_lid"),
                 params=dict(release_angle=0.0025, tol=0.03, play=0.004, open_tol=0.15)),
            dict(name=f"{name}_pump", type="AirPump", bind=dict(pump=f"{P}_pump", outlet=f"{P}_outlet", lid=f"{P}_lid", lock=f"{P}_lock", stream=f"{P}_stream",
                                                               steam=f"{P}_steam", **(dict(stopper=f"{stopper}_seat", seat=f"{P}_neck_seat") if stopper else {})),
                 params=dict(source=name, dose_l=0.070, jet_radius=0.0042)),  # inner opening of airpot_pump nozzle
            dict(name=f"{name}_float", type="FollowValue", bind=dict(value=f"{name}.fill_frac", joint=f"{P}_level_float", spring=f"{P}_level_float"),
                 params=dict(stiffness=200.0))]


def bindings_kitchen_scale(P="kitchen_scale_dial", name="kitchen_scale"):
    return [dict(name=name, type="DialScale", bind=dict(pointer=f"{P}_pointer", dial=f"{P}_dial", needle=f"{P}_needle"), params=dict(full_scale_g=2000.0))]


def bindings_quad_cane(P="walking_cane_quad", name="quad_cane"):
    return [dict(name=name, type="PinLatch", bind=dict(slide=f"{P}_telescope", pin=f"{P}_pin", collar=f"{P}_collar", slide_friction=f"{P}_telescope", body=f"{P}_lower"),
                 params=dict(pitch=0.0254, n_holes=10, grip_height0=0.7165))]

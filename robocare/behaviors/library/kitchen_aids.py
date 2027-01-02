"""Air-pump thermos (airpot), spring dial kitchen scale, adjustable quad cane.

What is real physics and what is computed:
    DialScale     real: the pointer and dial angles (spring, rack, real contact forces on the pan). Computed: angle -> grams.
The air pump (AirPump), the level float (FollowValue), the lid latch (Latch), the lock (BistableRocker) and the cane's pin
(PinLatch) are existing types of robocare.behaviors.devices; the binding helpers below combine them.

Ported from an earlier implementation, logic unchanged.
"""

import math

from robocare.behaviors.core import Behavior, In, Obs, Out, register


@register
class DialScale(Behavior):
    """Physical spring and rack drive the pointer. Report the reading relative to the tare dial."""

    watch = ("pointer", "dial")
    every_s = 0.01
    contract = "Pointer joint (hinge, zero at qpos0, positive = larger reading); optional dial joint (turned to tare; same axis and sense)."
    inputs = dict(pointer=In("joint_pos", "pointer joint"), dial=In("joint_pos", "turnable dial joint", required=False))
    outputs = dict(needle=Out("value", "pointer angle relative to the dial (deg)"))
    params = dict(
        full_scale_g=(2000.0, "g", "grams per pointer turn"), tare_eps_g=(3.0, "g", "dial offset considered tared")
    )
    observables = dict(
        grams=Obs("float", "g", "reading relative to dial"),
        gross_g=Obs("float", "g", "total pan load"),
        zero_offset_g=Obs("float", "g", "dial offset"),
        tared=Obs("bool", "", "dial off zero"),
        overload=Obs("bool", "", "over full scale"),
    )

    def setup(self, info):
        self.p0 = info["pointer"]["qpos0"]
        self.d0 = info["dial"]["qpos0"] if "dial" in info else 0.0
        self.k = self.p["full_scale_g"] / (2 * math.pi)
        self.s.update(grams=0.0, gross_g=0.0, zero_offset_g=0.0, tared=False, overload=False)

    def step(self, inp, dt):
        gross = (inp["pointer"] - self.p0) * self.k
        off = (inp["dial"] - self.d0) * self.k if "dial" in inp else 0.0
        self.s.update(
            grams=gross - off,
            gross_g=gross,
            zero_offset_g=off,
            tared=abs(off) > self.p["tare_eps_g"],
            overload=gross > self.p["full_scale_g"],
        )
        return dict(needle=round(math.degrees(inp["pointer"] - (inp["dial"] if "dial" in inp else 0.0)), 1))


# ---------------------------------------------------------------- binding helpers (P: the instance prefix; defaults are the published names)
def bindings_airpot(P="airpot_pump", stopper="stopper_airpot", volume_l=2.4, temp_c=92.0, name="airpot"):
    """Air-pump thermos. Frames to register (object.json frames): '<P>_opening', '<P>_outlet', '<P>_neck_seat', '<stopper>_seat'."""
    return [
        dict(
            name=name,
            type="LiquidContainer",
            bind=dict(opening=f"{P}_opening", lid=f"{P}_lid"),
            params=dict(
                capacity_l=3.0,
                radius=0.070,
                height=0.200,
                volume_l=volume_l,
                temp_c=temp_c,
                c_dry=600.0,
                loss_w_per_k=0.8,
                closed_loss_w_per_k=0.06,
                q_max=0.15,
            ),
        ),
        dict(
            name=f"{name}_lock",
            type="BistableRocker",
            bind=dict(joint=f"{P}_lock", spring=f"{P}_lock", damping=f"{P}_lock"),
            params=dict(torque=0.06, on_side="hi", initial="auto", role="lever"),
        ),
        dict(
            name=f"{name}_latch",
            type="Latch",
            bind=dict(door=f"{P}_lid", handles=[f"{P}_lid_release"], door_range=f"{P}_lid"),
            params=dict(release_angle=0.0025, tol=0.03, play=0.004, open_tol=0.15),
        ),
        dict(
            name=f"{name}_pump",
            type="AirPump",
            bind=dict(
                pump=f"{P}_pump",
                outlet=f"{P}_outlet",
                lid=f"{P}_lid",
                lock=f"{P}_lock",
                stream=f"{P}_stream",
                steam=f"{P}_steam",
                **(dict(stopper=f"{stopper}_seat", seat=f"{P}_neck_seat") if stopper else {}),
            ),
            params=dict(source=name, dose_l=0.070, jet_radius=0.0042),
        ),  # inner opening of airpot_pump nozzle
        dict(
            name=f"{name}_float",
            type="FollowValue",
            bind=dict(value=f"{name}.fill_frac", joint=f"{P}_level_float", spring=f"{P}_level_float"),
            params=dict(stiffness=200.0),
        ),
    ]


def bindings_kitchen_scale(P="kitchen_scale_dial", name="kitchen_scale"):
    return [
        dict(
            name=name,
            type="DialScale",
            bind=dict(pointer=f"{P}_pointer", dial=f"{P}_dial", needle=f"{P}_needle"),
            params=dict(full_scale_g=2000.0),
        )
    ]


def bindings_quad_cane(P="walking_cane_quad", name="quad_cane"):
    return [
        dict(
            name=name,
            type="PinLatch",
            bind=dict(
                slide=f"{P}_telescope",
                pin=f"{P}_pin",
                collar=f"{P}_collar",
                slide_friction=f"{P}_telescope",
                body=f"{P}_lower",
            ),
            params=dict(pitch=0.0254, n_holes=10, grip_height0=0.7165),
        )
    ]

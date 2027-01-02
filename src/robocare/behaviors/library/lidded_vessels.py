"""Lidded vessels (aluminium kettle; enamel ware and tins reuse other rooms' objects).

One new type, SpoutVessel (a water vessel with a spout). Everything else reuses existing types: LiquidContainer (water in mugs),
SeatedLid (whether a lid is on; observes only). The press fit of tin lids, lids sliding off and the bail turning are real physics.
"""

from robocare.behaviors.core import In, Out, _lid, register
from robocare.behaviors.devices import LiquidContainer, SpoutPour, below_plane, surface_z  # noqa: F401  (re-exported)


@register
class SpoutVessel(SpoutPour, LiquidContainer):
    """A water vessel with a spout (kettle, teapot, watering can): LiquidContainer plus the way out through the spout (SpoutPour).
    With the lid on the rim pours nothing but the spout still does; tipped fast without a lid, the surface passes the rim and the
    liquid field pours the excess over it."""

    contract = (
        LiquidContainer.contract
        + " Also a frame `spout` (the spout's lower lip, where water leaves) and preferably `root` "
        "(the inlet at the spout root in the body wall). radius / height are the body's equivalent cylinder; its top is the opening."
    )
    inputs = dict(
        LiquidContainer.inputs,
        spout=In("frame_pose", "frame at the spout's lower lip (spout_tip)"),
        root=SpoutPour.SPOUT_INPUTS["root"],
    )
    outputs = dict(LiquidContainer.outputs, stream=Out("visible", "the stream from the spout"))
    params = dict(LiquidContainer.params, **SpoutPour.SPOUT_PARAMS)
    observables = dict(LiquidContainer.observables, **SpoutPour.SPOUT_OBS)

    def setup(self, info):
        out = super().setup(info)
        self._spout_setup()
        return out

    def step(self, inp, dt):
        out = super().step(inp, dt)
        self._spout_step(inp, dt, out)
        return out


KETTLE = dict(capacity_l=3.1, radius=0.09, height=0.123)  # the asset's spec: capacity, liquid radius, liquid height


def bindings_kettle(
    P="kettle_aluminium", L="kettle_lid_aluminium", name="kettle", volume_l=1.5, temp_c=22.0, kind="water"
):
    """Aluminium kettle: <name>_lid (SeatedLid) and <name> (SpoutVessel). Frames to register: '<P>_opening', '<P>_seat',
    '<P>_spout_tip', '<P>_spout_root', '<L>_lid'. L=None: no lid (always open). The scene's fields need liquid and heat. For another
    kind than water, fill with world.command(name, 'fill', ...) after the scene is built."""
    b = [] if L is None else [_lid(f"{name}_lid", P, L, 0.006, 12.0)]
    bind = dict(
        opening=f"{P}_opening", spout=f"{P}_spout_tip", root=f"{P}_spout_root", level=f"{P}_water", stream=f"{P}_stream"
    )
    if L is not None:
        bind["closed"] = f"{name}_lid.seated"
    b.append(
        dict(
            name=name,
            type="SpoutVessel",
            bind=bind,
            params=dict(
                capacity_l=KETTLE["capacity_l"],
                radius=KETTLE["radius"],
                height=KETTLE["height"],
                volume_l=volume_l,
                temp_c=temp_c,
                c_dry=390.0,
                loss_w_per_k=1.6,
                closed_loss_w_per_k=1.1,
                q_max=0.30,
                spout_bore=0.009,
                spout_q_max=0.10,
            ),
        )
    )
    return b


def bindings_tin(P, L, name):
    """A tin: one SeatedLid (<name>_lid). seated = the lid pressed home (bumps under the bead, less than 2.5 mm off the seat); a lid
    only resting on the mouth (about 12 mm high) or pried loose (more than 4 mm) does not count."""
    return [_lid(f"{name}_lid", P, L, 0.0025, 4.0, off=0.004)]

"""Liquid in the living-room tea set. The two cups and the pot start empty."""

from robocare.behaviors.core import Obs, Out, register
from robocare.behaviors.devices import NeckedFlask, SpoutPour
from robocare.behaviors.library.lidded_vessels import SpoutVessel
from robocare.names import has
from robocare.physics.asset import description


@register
class CeladonTeapot(SpoutPour, NeckedFlask):
    """A free lid covers the narrow mouth but leaves the side spout open.

    NeckedFlask catches and spills through the mouth. SpoutPour computes a
    second discharge from the remaining liquid, using the body below the neck.
    Both routes preserve contents. The spout jet uses the clear liquid shader.
    """

    contract = NeckedFlask.contract + " The spout tip and inlet are on the same body as the mouth."
    inputs = SpoutVessel.inputs
    outputs = dict(NeckedFlask.outputs, stream=Out("visible", "stream leaving the spout"))
    params = dict(NeckedFlask.params, **SpoutPour.SPOUT_PARAMS)
    observables = dict(
        NeckedFlask.observables,
        **SpoutPour.SPOUT_OBS,
        pour_start_deg=Obs("float", "°", "tilt for spilling over the open rim, independent of the spout"),
    )

    def setup(self, info):
        super().setup(info)
        self._spout_setup()
        self.s["_jet"] = None

    def _sync_jet(self):
        jets = self.f["liquid"].__dict__.setdefault("jets", {})
        if self.s["_jet"] is None:
            jets.pop(self.name, None)
        else:
            jets[self.name] = self.s["_jet"]

    def restore_state(self, st):
        super().restore_state(st)
        self._sync_jet()

    def step(self, inp, dt):
        out = super().step(inp, dt)
        top, R = inp["opening"]
        cavity = top - self.p["neck_height"] * R[:, 2]
        before = self.s["spout_out_l"]
        self._spout_step(dict(inp, opening=(cavity, R)), dt, out)
        if self.s["spout_pouring"]:
            self._mix()
            self.s["too_hot"] = self.s["volume_l"] > 1e-4 and self.s["temp_c"] > self.p["hot_c"]
            self.s["_jet"] = dict(
                top=inp["spout"][0].tolist(),
                into=self.s["spout_into"],
                rate_lps=(self.s["spout_out_l"] - before) / dt,
                radius=self.p["spout_bore"],
            )
            self._sync_jet()
        elif self.s["_jet"] is not None:
            self.s["_jet"] = None
            self._sync_jet()
        return out


def tea_set(model):
    """Bind the two independent cups, and the pot if present."""
    rows, frames = [], {}
    if has(model, "body", "teapot_body"):
        asset = description("teapot_celadon")
        liquid = asset["liquid"]
        for key in ("mouth", "spout_tip"):
            frames["teapot_" + key] = dict(body="teapot_body", pos=asset["frames"][key]["pos"])
        # The artwork opens into the lower bowl around x=57 mm at z=30 mm.
        # Include this inlet so a little tea cannot escape through a dry spout.
        frames["teapot_inlet"] = dict(body="teapot_body", pos=[0.057, 0.0, 0.030])
        bind = dict(
            opening="teapot_mouth",
            spout="teapot_spout_tip",
            root="teapot_inlet",
            level="teapot.level",
            stream="teapot_stream",
        )
        if has(model, "body", "teapot_lid"):
            frames["teapot_seat"] = dict(body="teapot_lid", pos=asset["frames"]["lid_seat"]["pos"])
            rows.append(dict(name="teapot_cover", type="SeatedLid", bind=dict(lid="teapot_seat", seat="teapot_mouth")))
            bind["closed"] = "teapot_cover.seated"
        # Porcelain body, 0.5 kg at ~800 J/(kg K). Approximate the spout
        # opening by a 10 mm bore within its 16 mm outside diameter.
        rows.append(
            dict(
                name="teapot",
                type="CeladonTeapot",
                bind=bind,
                params=dict(
                    capacity_l=liquid["capacity_l"],
                    radius=liquid["radius"],
                    height=liquid["height"],
                    mouth_radius=liquid["mouth_r"],
                    neck_height=liquid["seam_z"] - liquid["fill_z"],
                    c_dry=400.0,
                    closed_loss_w_per_k=0.3,
                    q_max=0.25,
                    spout_bore=0.005,
                ),
            )
        )
    # Cylinders approximate the tapered cups. A uses its authored cavity.
    # B's handle shifts its bounding-box centre 13 mm from the rim centre.
    if has(model, "body", "ct_cup_a_body"):
        a = description("teacup_old_2")
        hollow = a["hollow"]["body"]
        frames["ct_cup_a_mouth"] = dict(body="ct_cup_a_body", pos=[0.0, 0.0, a["bounds"][1][2]])
        rows.append(
            dict(
                name="ct_cup_a",
                type="LiquidContainer",
                bind=dict(opening="ct_cup_a_mouth", level="ct_cup_a.level"),
                params=dict(radius=hollow["cavity_radius"], height=hollow["cavity_depth"], capacity_l=0.30),
            )
        )
    if has(model, "body", "ct_cup_b_body"):
        frames["ct_cup_b_mouth"] = dict(body="ct_cup_b_body", pos=[0.0, -0.01302, 0.06735])
        rows.append(
            dict(
                name="ct_cup_b",
                type="LiquidContainer",
                bind=dict(opening="ct_cup_b_mouth", level="ct_cup_b.level"),
                params=dict(radius=0.037, height=0.053, capacity_l=0.22),
            )
        )
    return rows, frames

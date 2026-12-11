"""Lidded vessels (aluminium kettle; enamel ware and tins reuse other rooms' objects).

One new type, SpoutVessel (a water vessel with a spout). Everything else reuses existing types: LiquidContainer (water in mugs),
SeatedLid (whether a lid is on; observes only). The press fit of tin lids, lids sliding off and the bail turning are real physics.
"""
import math

import numpy as np

from roboaide.behaviors.core import G, In, Obs, Out, _lid, register
from roboaide.behaviors.devices import LiquidContainer


def below_plane(r, h, top, axis, z, n=32):
    """Volume (m3) below the horizontal plane at height z inside a straight cylinder of radius r and height h (mouth centre `top`,
    axis pointing out of the mouth, world frame). Cut into n slices along the axis; each is a circle cut by the plane into a
    segment of area r^2 (pi - acos(d/r)) + d sqrt(r^2 - d^2), d the signed distance from the centre to the cut."""
    az = float(axis[2])
    b0 = float(top[2]) - h * az                # height of the bottom centre
    s = math.sqrt(max(1.0 - az * az, 0.0))     # sine of the axis' angle to the vertical
    if s < 1e-4:                               # upright or upside down: the surface is parallel to the bottom
        lo = min(b0, float(top[2]))
        return math.pi * r * r * min(max(z - lo, 0.0), h)
    t = (np.arange(n) + 0.5) * (h / n)
    d = np.clip((z - (b0 + t * az)) / s, -r, r)
    return float(np.sum(r * r * (math.pi - np.arccos(d / r)) + d * np.sqrt(r * r - d * d)) * (h / n))


def surface_z(r, h, top, axis, vol, n=32, iters=20):
    """World height of the water surface when the cylinder holds vol (m3). Bisection."""
    az = float(axis[2])
    b0 = float(top[2]) - h * az
    s = math.sqrt(max(1.0 - az * az, 0.0))
    lo, hi = min(b0, float(top[2])) - r * s, max(b0, float(top[2])) + r * s
    for _ in range(iters):
        mid = (lo + hi) / 2
        if below_plane(r, h, top, axis, mid, n) < vol:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


@register
class SpoutVessel(LiquidContainer):
    """A water vessel with a spout (kettle, teapot, watering can): LiquidContainer plus a way out through the spout.
    Spout and body are communicating vessels: when the water surface (the horizontal plane of the equivalent cylinder in its
    current pose) is above both the spout's lower lip and the inlet at the spout root, water leaves over the lip at
    min(the amount that brings the surface down to the lip, Cd A sqrt(2 g head), spout_q_max). It carries the vessel's contents and
    temperature and the liquid field takes it on (into the container below, or a spill). With the lid on the rim pours nothing
    (LiquidContainer's closed) but the spout still does; tipped fast without a lid, the surface passes the rim and the liquid field
    pours the excess over it. Tipped the other way (spout up) the spout pours nothing. Filled above the lip while upright, the excess
    runs out of the spout too."""
    contract = (LiquidContainer.contract + " Also a frame `spout` (the spout's lower lip, where water leaves) and preferably `root` "
                "(the inlet at the spout root in the body wall). radius / height are the body's equivalent cylinder; its top is the opening.")
    inputs = dict(LiquidContainer.inputs, spout=In("frame_pose", "frame at the spout's lower lip (spout_tip)"),
                  root=In("frame_pose", "frame at the spout-root inlet (spout_root)", required=False))
    outputs = dict(LiquidContainer.outputs, stream=Out("visible", "the stream from the spout"))
    params = dict(LiquidContainer.params, spout_bore=(0.009, "m", "spout bore radius"), spout_cd=(0.6, "", "discharge coefficient"),
                  spout_q_max=(0.10, "L/s", "largest spout flow"),
                  spout_start=(0.001, "m", "surface must be this far above the lip to flow (surface tension; no dripping at the boundary)"))
    observables = dict(LiquidContainer.observables, spout_pouring=Obs("bool", "", "the spout is pouring"),
                       spout_out_l=Obs("float", "L", "total poured from the spout"), rim_out_l=Obs("float", "L", "total poured over the rim (no lid, tipped fast)"),
                       head_mm=Obs("float", "mm", "surface above the spout lip (negative: below; 0 when empty)"),
                       spout_into=Obs("str", "", "container the spout's water goes into now (empty when not caught)"))

    def setup(self, info):
        out = super().setup(info)
        self.s.update(spout_pouring=False, spout_out_l=0.0, rim_out_l=0.0, head_mm=0.0, spout_into="")
        self._key, self._zw = None, 0.0
        return out

    def step(self, inp, dt):
        out = super().step(inp, dt)
        s, p, lq = self.s, self.p, self.f["liquid"]
        c = lq.s["c"][self.name]
        top, axis = inp["opening"][0], inp["opening"][1][:, 2]
        tip = inp["spout"][0]
        gate = max(float(tip[2]), float(inp["root"][0][2])) if "root" in inp else float(tip[2])
        pouring, into, head = False, "", 0.0
        V = c["V"]
        if V > 1e-6:
            key = (round(V, 7), round(float(axis[0]), 5), round(float(axis[1]), 5), round(float(axis[2]), 5), round(float(top[2]), 5))
            if key != self._key:                       # same volume and pose: the surface is not computed again
                self._key, self._zw = key, surface_z(p["radius"], p["height"], top, axis, V * 1e-3)
            head = self._zw - gate
            if head > p["spout_start"]:
                keep = below_plane(p["radius"], p["height"], top, axis, gate) * 1e3
                q = min(max(V - keep, 0.0), p["spout_cd"] * math.pi * p["spout_bore"] ** 2 * math.sqrt(2 * G * head) * 1e3 * dt, p["spout_q_max"] * dt)
                if q > 1e-9:
                    T = lq.temp(self.name)
                    got = lq.remove(self.name, q)
                    s["spout_out_l"] += got
                    into = lq.stream([float(tip[0]), float(tip[1]), float(tip[2])], got, T, source=self.name) or ""
                    pouring = True
                    self._key = None
        v = lq.volume(self.name)
        s.update(spout_pouring=pouring, spout_into=into, head_mm=head * 1e3, rim_out_l=c["out_l"], poured_out_l=c["out_l"] + s["spout_out_l"],
                 pouring=bool(c["pouring"] or pouring), volume_l=v, fill_frac=v / p["capacity_l"])
        out["level"] = round(s["fill_frac"], 2)
        out["stream"] = pouring
        return out

    def restore_state(self, st):
        super().restore_state(st)
        self._key = None


KETTLE = dict(capacity_l=3.1, radius=0.09, height=0.123)       # the asset's spec: capacity, liquid radius, liquid height


def bindings_kettle(P="kettle_aluminium", L="kettle_lid_aluminium", name="kettle", volume_l=1.5, temp_c=22.0, kind="water"):
    """Aluminium kettle: <name>_lid (SeatedLid) and <name> (SpoutVessel). Frames to register: '<P>_opening', '<P>_seat',
    '<P>_spout_tip', '<P>_spout_root', '<L>_lid'. L=None: no lid (always open). The scene's fields need liquid and heat. For another
    kind than water, fill with world.command(name, 'fill', ...) after the scene is built."""
    b = [] if L is None else [_lid(f"{name}_lid", P, L, 0.006, 12.0)]
    bind = dict(opening=f"{P}_opening", spout=f"{P}_spout_tip", root=f"{P}_spout_root", level=f"{P}_water", stream=f"{P}_stream")
    if L is not None:
        bind["closed"] = f"{name}_lid.seated"
    b.append(dict(name=name, type="SpoutVessel", bind=bind,
                  params=dict(capacity_l=KETTLE["capacity_l"], radius=KETTLE["radius"], height=KETTLE["height"], volume_l=volume_l, temp_c=temp_c,
                              c_dry=390.0, loss_w_per_k=1.6, closed_loss_w_per_k=1.1, q_max=0.30, spout_bore=0.009, spout_q_max=0.10)))
    return b


def bindings_tin(P, L, name):
    """A tin: one SeatedLid (<name>_lid). seated = the lid pressed home (bumps under the bead, less than 2.5 mm off the seat); a lid
    only resting on the mouth (about 12 mm high) or pried loose (more than 4 mm) does not count."""
    return [_lid(f"{name}_lid", P, L, 0.0025, 4.0, off=0.004)]

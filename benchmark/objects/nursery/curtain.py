"""S06 window curtains: the published assets `curtain_south` / `curtain_east` (pleated linen drapes on a ceiling track) and their
behaviour. A drape is n telescoping rigid panels: panel k slides on panel k-1 (`<p>_<d>_slide<k>`); the scene couples slides 2..n-1
to slide 1 (joint equalities below), so a hand pulling the leading panel spreads them evenly. The S01 `Curtain` behaviour reads slide 1:
0 = gathered (open, the opening default by day), the far end = drawn (closed); it writes the open fraction into the light field."""

import json
import os

from .common import published

ASSET = "curtain_south"
ROOM_FACTOR = 0.0125  # daylight factor of the part of the window one drape covers (S01's value)


def _drapes(asset):
    from robocare import paths

    meta = json.load(open(os.path.join(paths.object_dir(asset), "object.json"), encoding="utf-8"))
    return meta["drapes"]


def parts(p="curtain", pos=(0, 0, 0), yaw=0.0, fixed=True, asset=ASSET, exclude=()):
    """(world fragment, mesh assets, contact): the track is fixed to the ceiling. exclude: bodies the drapes hang in front of and
    must not collide with (the window frame behind them: cloth over a frame, not a contact the drawing hand should fight)."""
    frag, mesh, contact = published(asset, p, pos, yaw, True)
    for d, spec in sorted(_drapes(asset).items()):
        for k in range(spec["panels"]):
            for b in exclude:
                contact += f'<exclude body1="{p}_{d}_panel{k}" body2="{b}"/>'
    return frag, mesh, contact


def equality(p="curtain", asset=ASSET):
    out = ""
    for d, spec in sorted(_drapes(asset).items()):
        for k in range(2, spec["panels"]):
            out += (
                f'<joint name="{p}_{d}_couple{k}" joint1="{p}_{d}_slide{k}" joint2="{p}_{d}_slide1" polycoef="0 1 0 0 0" '
                f'solref="0.01 1" solimp="0.99 0.999 0.001 0.5 2"/>'
            )  # the kit curtain's coupling (stiffer than the earlier 0.02)
    return out


def bindings(p="curtain", asset=ASSET):
    specs = [
        dict(
            name=f"{p}_{d}",
            type="Curtain",
            bind=dict(joint=f"{p}_{d}_slide1"),
            params=dict(zones={"room": ROOM_FACTOR}, closed="hi"),
        )
        for d in sorted(_drapes(asset))
    ]
    return specs, {}

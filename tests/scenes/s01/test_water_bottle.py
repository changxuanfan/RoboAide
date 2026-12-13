"""Bottled water is a water source, as a real bottle is: the asset binds a LiquidContainer at its mouth that is closed while the
threaded cap is engaged, and the water's mass is the liquid field's (the rigid bottle is the empty bottle: full, it weighs what a
0.5 L bottle does). Every room binds each placed capped instance from these rows (benchmark.common.asset_rows)."""
import os

import pytest

from roboaide import paths

NAME = "water_bottle"


@pytest.mark.skipif(not os.path.isdir(os.path.join(paths.OBJECTS, NAME)), reason="asset pack not fetched")
def test_water_bottle_is_a_water_source():
    from roboaide.physics.asset import description
    meta = description(NAME)
    lc = [b for b in meta["bindings"] if b["type"] == "LiquidContainer"]
    assert len(lc) == 1, meta["bindings"]
    lc = lc[0]
    cap = next(b["name"] for b in meta["bindings"] if b["type"] == "ThreadedCap")
    assert lc["bind"]["closed"] == f"{cap}.engaged" and lc["bind"]["opening"] == "{P}opening" and "opening" in meta["frames"]
    p = lc["params"]
    assert 0 < p["volume_l"] <= p["capacity_l"]
    rigid = sum(b["mass"] for k, b in meta["bodies"].items() if k != "cap_free")      # cap_free: the parked stand-in of the cap
    assert 0.02 < rigid < 0.12 and 0.5 < rigid + p["volume_l"] < 0.65, (rigid, p["volume_l"])

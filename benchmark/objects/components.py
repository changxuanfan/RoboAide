"""Bindings and display surfaces belonging to an instance, independent of its host room."""

import re
from itertools import combinations

import robocare.behaviors.library  # noqa: F401
from benchmark.common import device_rows
from benchmark.shared.table_radio import radio_bindings
from robocare.behaviors import devices

from . import appliances, fridge, hardware, microwave, nursery, rice_cooker, tv  # noqa: F401
from .surfaces import definition, display_targets, instruments

_NURSERY = {
    module.ASSET: module
    for module in (
        nursery.warmer,
        nursery.wipes_warmer,
        nursery.glider,
        nursery.humidifier,
        nursery.steriliser,
        nursery.diaper_pail,
    )
}


def components(layout, spec, name, rows, frames, targets):
    from benchmark.common import templates

    asset = layout.used[name]
    prefix = name + "_"
    # A remote that has no receiver still has physical buttons. Pairing belongs
    # to the placement, never to the original room or the shared asset.
    pair = spec.get("pair")
    if pair is not None and (not isinstance(pair, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", pair)):
        raise ValueError(f"Invalid pairing for {name}")
    subs = {"{AC}": pair + "_"} if pair else {}
    local, points = templates(asset.meta, name, subs)
    if not asset.meta.get("bindings"):
        local, extra = templates(definition(asset), name, subs)
        points.update(extra)
    frames.update(points)
    display_targets(targets, asset, name, portable=True)
    for row in local:
        instruments(row)
        if row["type"] == "OnOffAppliance" and asset.name == "exhaust_fan":
            # A disconnected external circuit cannot drive the fan.
            if not spec.get("switch"):
                continue
            row["bind"]["switch"] = [spec["switch"]]
        if row["type"] == "LiquidContainer" and "closed" in spec:
            row["bind"]["closed"] = spec["closed"]
        if row["type"] == "WheelchairState" and "cushion" in spec:
            row["bind"]["cushion"] = spec["cushion"]
        if row["type"] == "RemoteControl" and asset.name == "remote_tv":
            # ":" cannot appear in an instance name. A disconnected handset
            # cannot reach the room's built-in "tv" receiver by accident.
            row["params"]["channel"] = pair or f"unpaired:{name}"
            row["bind"]["buttons"] = {
                key["name"].removeprefix(prefix): key["name"] + ".pressed"
                for key in local
                if key["type"] == "SpringReturnButton"
            }
        if asset.name in ("ac_split_wall", "ac_tower_round", "remote_ac_wall") and "channel" in row.get("params", {}):
            row["params"]["channel"] = "ac:" + row["params"]["channel"]
        if row["type"] in ("S03Television", "Television"):
            # Pair by instance by default. Screen images are stable catalogue IDs.
            row.setdefault("params", {})["channel"] = name
            row["params"]["channels"] = ["tv_" + k.removeprefix(prefix) for k in row["params"]["channels"]]
        if row["type"] in ("Dishwasher", "MicrowaveOven") and "items" in spec:
            row["bind"]["items"] = list(spec["items"])
        if row["type"] == "MicrowaveOven":
            for key in ("metal", "heat_cap"):
                if key in spec:
                    row.setdefault("params", {})[key] = spec[key]
        if asset.name == "remote_ac_wall" and not pair:
            if row["type"] == "Display":
                continue
            if row["type"] == "RemoteControl":
                row["params"]["channel"] = f"unpaired:{name}"
        rows.append(row)
    kind = asset.name
    if kind in ("nasal_cannula", "nasal_cannula_worn") and spec.get("source"):
        source = spec["source"]
        if not re.fullmatch(r"[A-Za-z0-9_-]+", source):
            raise ValueError(f"Invalid cannula source for {name}")
        active = "true" if spec.get("attached", False) else "false"
        layout.equality += (
            asset.meta["equality"].replace("{P}", prefix).replace("{M}", source + "_").replace("{A}", active)
        )
    elif asset.meta.get("dispenser", {}).get("sheet_asset"):
        _sheets(layout, name, asset, rows)
    elif kind in _NURSERY:
        component = _NURSERY[kind]
        if hasattr(component, "equality"):
            layout.equality += component.equality(name)
        extra, points = component.bindings(name, **spec.get("options", {}))
        rows.extend(extra)
        frames.update(points)
    elif kind == "intercom_monitor":
        from .lounge import intercom  # noqa: F401

        controls = {k: prefix + "intercom_key_" + k + ".press_count" for k in ("talk", "unlock", "monitor")}
        controls.update(screen=prefix + "intercom_screen", status_led=prefix + "intercom_status_led")
        if spec.get("latch"):
            controls.update(latch=spec["latch"], latch_spring=spec["latch"])
        if spec.get("bell"):
            controls.update(bell=spec["bell"])
        rows.append(dict(name=name, type="Intercom", bind=controls))
    elif kind == "radio":
        rows.extend(radio_bindings(name))
    elif kind == "fridge_freezer_integrated":
        rows.extend(fridge.drawers(name))
    elif kind == "oven_builtin":
        rows.extend(appliances.oven_rows(name, prefix + "cavity", spec.get("items", ())))
    elif kind == "rice_cooker_cream" and spec.get("pot"):
        rows.extend(rice_cooker.rice_cooker_rows(name, spec["pot"]))
    elif kind == "filter_jug":
        from . import filter_jug

        filter_jug.chambers(name, local, frames)
        carts = spec.get("cartridges", ())
        for cart in carts:
            if not re.fullmatch(r"[A-Za-z0-9_-]+", cart):
                raise ValueError(f"Invalid cartridge for {name}")
            layout.equality += (
                f'<weld name="{cart}_weld" body1="{name}_jug" body2="{cart}_body" solref="0.005 1" active="false"/>'
            )
        rows.extend(filter_jug.bindings(name, carts))
    elif kind == "kitchen_scale_dial":
        rows.append(
            dict(
                name=name,
                type="DialScale",
                bind=dict(pointer=prefix + "pointer", dial=prefix + "dial", needle=prefix + "needle"),
            )
        )
    elif kind == "overbed_table":
        layout.actuator += f'<position name="{prefix}table_lift_hold" joint="{prefix}table_lift" kp="30000" kv="800"/>'
    elif kind == "crib_mobile" and spec.get("mount"):
        mount = spec["mount"]
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", mount):
            raise ValueError(f"Invalid mount for {name}")
        layout.equality += nursery.mobile.equality(name, mount)
        extra, points = nursery.mobile.bindings(name, mount, **spec.get("options", {}))
        rows.extend(extra)
        frames.update(points)
    elif kind == "rice_bin_lever":
        from . import indicators  # noqa: F401

        rows.append(dict(name=name, type="MeterCounter", bind=dict(meter=prefix + "meter", display=prefix + "counter")))


def _sheets(layout, name, asset, rows):
    # Each physical sheet has its own free body, even in a fixed dispenser.
    meta = asset.meta["dispenser"]
    root = name + "_" + meta["root"]
    # Derive the slot from the actual root transform, including pose, yaw
    # and the bounding-box offset. A misplaced weld creates a spurious impulse.
    from xml.etree import ElementTree

    import numpy as np
    from scipy.spatial.transform import Rotation

    body = ElementTree.fromstring("<world>" + layout.world + "</world>").find(f".//body[@name='{root}']")
    quat = np.fromstring(body.get("quat", "1 0 0 0"), sep=" ")
    rot = Rotation.from_quat(quat, scalar_first=True)
    point = np.fromstring(body.get("pos", "0 0 0"), sep=" ") + rot.apply([0.0, 0.0, meta["slot_z"]])
    sheets = []
    for i in range(meta["pool"]):
        part = f"{name}_s{i}"
        layout.put(meta["sheet_asset"], name=part, fixed=False, pose=[*point, *quat])
        sheets.append(part + "_sheet")
    if meta.get("lid"):
        sheets.append(root)
    for a, b in combinations(sheets, 2):
        layout.contact += f'<exclude body1="{a}" body2="{b}"/>'
    layout.equality += devices.dispenser_equality(asset.name, name)
    rows.extend(device_rows(devices.bindings_dispenser(asset.name, name, name)))

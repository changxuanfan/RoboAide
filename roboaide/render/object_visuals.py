"""Resolve object-local visual declarations for portable devices."""

import json

from roboaide import paths


def read_metadata(file):
    """Load render declarations and body parentage without retaining collision data."""
    try:
        with open(file, "rb") as stream:
            raw = json.load(stream)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid object metadata in {file}: {exc}") from exc
    # Only display targets carry portable filenames. Visiting every vertex,
    # constraint and collision shape is costly for a whole apartment.
    config = {key: raw[key] for key in ("kit", "states", "light_rows") if key in raw}
    config["bodies"] = {name: {"parent": body.get("parent")} for name, body in raw.get("bodies", {}).items()}
    config["targets"] = paths.local(raw.get("targets") or {})
    return config


def _prefix(asset):
    body, part = asset["body"], asset.get("part", "")
    return body.removesuffix(part) if part and body.endswith(part) else body + "_"


def target_body(metadata, target, fallback=None):
    """A target with no explicit body belongs to the first root."""
    if "body" in target:
        return target["body"]
    return next((k for k, b in metadata.get("bodies", {}).items() if not b.get("parent")), fallback)


def local_targets(asset, metadata):
    """Yield the renderer declarations for this instance and physical body."""
    part = asset.get("part", "")
    for name, target in (metadata.get("targets") or {}).items():
        if target_body(metadata, target, part) == part:
            row = {k: v for k, v in target.items() if k not in ("note", "body", "kind")}
            row.update(body=asset["body"], kind_hint=target.get("kind"))
            yield _prefix(asset) + name, row


def _shares_surface(channels, a, b):
    def slots(key):
        return {s[0] for link in channels.get(key, ()) for s in link.get("surfaces", ())}

    return not slots(a).isdisjoint(slots(b))


def object_lights(asset, metadata, info=None):
    """Resolve rated fixture lights on this body, in body-local metres.

    A switch drives the same channel as the visible lens or shade. No lamp is
    inferred from a glowing surface alone. In particular, a decorative LED
    without a photometric rating does not add an area light to the room.
    """
    rows = metadata.get("light_rows") or (metadata.get("kit") or {}).get("light_rows")
    if not rows:
        return []

    from . import presets

    body, part = asset["body"], asset["part"]
    prefix = _prefix(asset)
    lights = []
    for i, row in enumerate(rows):
        target = row["target"]
        surface = metadata["targets"][target]
        if target_body(metadata, surface) != part:
            continue
        if surface["kind"] != "emission":
            raise ValueError(f"Expected an emission target for {body}/{target}")
        kelvin = int(row["kelvin"])
        cct = min(presets.CCT_RGB, key=lambda k: abs(k - kelvin))
        kind = row["kind"].upper()
        if kind not in {"POINT", "SPOT", "AREA"}:
            raise ValueError(f"Unknown local light type {kind!r} for {body}")
        cone = row.get("spot_deg", 70) if kind == "SPOT" else None
        lm = row.get("lm", row.get("lumens"))
        # Some controllers drive bulb and shade together through one glow
        # channel. Only choose it if it controls the rated surface itself.
        channels = (info or {}).get("channels", {})
        channel = prefix + ("glow" if _shares_surface(channels, "glow", target) else target)
        light = dict(
            name=f"{body}_light{i}",
            parent=body,
            channel=channel,
            type=kind,
            pos=row["pos"],
            size=row.get("size", row.get("radius", 0.04)),
            color=row.get("color", list(presets.CCT_RGB[cct])),
            power=presets.power_from_lumens(lm, cct, cone=cone),
        )
        if kind in ("AREA", "SPOT"):
            light["dir"] = row.get("dir", [0, 0, -1])
        if cone is not None:
            light.update(spot=cone, blend=presets.SPOT_BLEND_DEFAULT)
        lights.append(light)
    return lights

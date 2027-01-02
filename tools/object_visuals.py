"""Author and validate body-local device bindings without a room or editor."""

import argparse
import json
import math
import sys
from pathlib import Path

if __name__ == "__main__":
    _root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(_root / "src"), str(_root)]

from robocare import paths
from robocare.render.gltf import Chunk
from robocare.render.lumen_bundle import _relocate
from robocare.render.object_visuals import object_lights, target_body


def _targets(desc):
    for name, target in (desc.get("targets") or {}).items():
        body = target_body(desc, target)
        if body not in desc["bodies"]:
            raise ValueError(f"Unknown body {body!r} for {name}")
        yield body, name, target


def _index(i, size):
    return type(i) is int and 0 <= i < size


def _rgb(values):
    return len(values) == 3 and all(math.isfinite(x) and x >= 0 for x in values)


def _check_part(desc, meshes, part, info):
    actors = info["meshes"]
    if part not in desc["bodies"] and part.rpartition(".")[0] not in desc["bodies"]:
        raise ValueError(f"Unknown visual body {part}")
    slots = set()
    for actor in actors:
        if meshes.get(actor["name"]) != len(actor["slots"]):
            raise ValueError(f"Unbound material slot on {part}")
        if any(type(slot) is not int or slot < 0 for slot in actor["slots"]):
            raise ValueError(f"Invalid material slot on {part}")
        if "local" in actor:
            matrix = actor["local"]
            if (
                len(matrix) != 4
                or any(len(row) != 4 or not all(map(math.isfinite, row)) for row in matrix)
                or matrix[-1] != [0, 0, 0, 1]
            ):
                raise ValueError(f"Invalid local transform on {part}")
        slots.update(actor["slots"])
    materials = info.get("materials", {})
    for slot, (color, emission, _) in materials.items():
        if int(slot) not in slots or not _rgb(color) or not _rgb(emission):
            raise ValueError(f"Invalid dynamic material {part}/{slot}")
    channels = info.get("channels", {})
    for suffix, links in channels.items():
        if not links:
            raise ValueError(f"Empty channel {part}/{suffix}")
        for link in links:
            ref = link.get("ref")
            if ref is not None and not _index(ref, len(actors)):
                raise ValueError(f"Unbound actor on {part}/{suffix}")
            kind = link.get("kind")
            if not ((kind == "object" and ref is not None) or (kind == "material" and link.get("surfaces"))):
                raise ValueError(f"Missing actor or surface on {part}/{suffix}")
            owned = slots if ref is None else actors[ref]["slots"]
            for slot, rgb, strength, _, _ in link.get("surfaces", ()):
                if (
                    slot not in owned
                    or str(slot) not in materials
                    or not _rgb(rgb)
                    or not math.isfinite(strength)
                    or strength < 0
                ):
                    raise ValueError(f"Invalid surface on {part}/{suffix}")
    for key, value in info.get("defaults", {}).items():
        kind, _, suffix = key.partition(":")
        target = (desc.get("targets") or {}).get(suffix)
        valid = (kind == "visible" and isinstance(value, bool)) or (
            kind == "value" and type(value) in (int, float) and math.isfinite(value)
        )
        if suffix not in channels or (target and kind != target["kind"]) or not valid:
            raise ValueError(f"Invalid default {part}/{key}")


def check_bindings(desc, meshes, parts):
    """Require a real surface or independent actor on each declared body."""
    # Catch host-specific fonts and textures before shipping a source pack.
    _relocate(parts, publishing=False)
    for part, info in parts.items():
        _check_part(desc, meshes, part, info)

    count = 0
    drivers = {}
    for body, name, target in _targets(desc):
        info = parts.get(body, {})
        links = info.get("channels", {}).get(name)
        if not links:
            raise ValueError(f"Missing local channel {body}/{name}")
        kind = target["kind"]
        for link in links:
            if kind in ("emission", "text", "image"):
                surfaces = link.get("surfaces")
                if not surfaces or (kind == "emission" and not any(s[2] > 0 for s in surfaces)):
                    raise ValueError(f"Missing dynamic surface on {body}/{name}")
            elif kind in ("visible", "value"):
                ref = link.get("ref")
                if ref is None or info["meshes"][ref].get("hidden"):
                    raise ValueError(f"No controllable actor on {body}/{name}")
                if drivers.setdefault((body, kind, ref), name) != name:
                    raise ValueError(f"Shared {kind} actor on {body}/{name}")
                if kind == "value":
                    mode = link.get("value")
                    if mode in ("color", "emission"):
                        if not link.get("surfaces"):
                            raise ValueError(f"Missing dynamic surface on {body}/{name}")
                    elif mode in ("scale_x", "scale_y", "scale_z"):
                        local = info["meshes"][ref].get("local")
                        if local and not any(row["xyz".index(mode[-1])] for row in local[:3]):
                            raise ValueError(f"Missing scale direction for {body}/{name}")
                    elif mode in ("rot_x", "rot_y", "rot_z"):
                        if not {"pivot", "rest", "sign"} <= link.keys():
                            raise ValueError(f"Missing rotation parameters for {body}/{name}")
                    elif mode != "tank_depth":
                        raise ValueError(f"Unknown value mode on {body}/{name}")
            else:
                raise ValueError(f"Unknown channel type {kind!r}")
        count += 1
    return count


def generate(desc, doc, selectors=None):
    """Build a sidecar for named GLB parts and independent device surfaces."""
    if selectors is None:
        selectors = {}
    if not isinstance(selectors, dict) or any(not isinstance(pick, dict) for pick in selectors.values()):
        raise ValueError("Expected a JSON object of selectors keyed by target name")
    if desc.get("states"):
        raise ValueError("Edit state selectors in the existing sidecar")
    targets = desc.get("targets") or {}
    if unknown := selectors.keys() - targets.keys():
        raise ValueError(f"Unknown targets {sorted(unknown)}")
    meshes = {m["name"]: m["primitives"] for m in doc["meshes"]}
    parts = {}
    owners = {}

    def actor(body, mesh):
        if mesh not in meshes:
            raise ValueError(f"Missing mesh {mesh!r} for {body}")
        if (mesh in desc["bodies"] and mesh != body) or owners.setdefault(mesh, body) != body:
            raise ValueError(f"Mesh {mesh!r} is attached to multiple bodies")
        actors = parts[body]["meshes"]
        for index, item in enumerate(actors):
            if item["name"] == mesh:
                return index
        start = sum(len(a["slots"]) for a in actors)
        actors.append(dict(name=mesh, slots=list(range(start, start + len(meshes[mesh])))))
        return len(actors) - 1

    for body, name, target in _targets(desc):
        info = parts.setdefault(body, dict(meshes=[], channels={}))
        if body in meshes:
            actor(body, body)
        kind = target["kind"]
        pick = selectors.get(name, {})
        allowed = (
            {"mesh", "default", "local"} if kind in ("visible", "value") else {"mesh", "primitive", "emit", "color"}
        )
        if kind in ("value", "text"):
            allowed.add(kind)
        if unknown := pick.keys() - allowed:
            raise ValueError(f"Unsupported {kind} fields for {name}: {sorted(unknown)}")
        mesh = pick.get("mesh", target.get("object", name))
        index = actor(body, mesh)
        item = info["meshes"][index]
        link = dict(kind="object", ref=index)
        info["channels"][name] = [link]
        if kind in ("visible", "value"):
            if "local" in pick:
                item["local"] = pick["local"]
            if kind == "value":
                link["value"] = pick.get("value", target.get("value"))
                if link["value"] not in ("scale_x", "scale_y", "scale_z", "tank_depth"):
                    raise ValueError(f"Specify a scale axis or tank_depth for {name}")
            default = pick.get("default", False if kind == "visible" else 0.0)
            info.setdefault("defaults", {})[f"{kind}:{name}"] = default
            continue
        primitives = meshes[mesh]
        which = pick.get("primitive", 0 if len(primitives) == 1 else None)
        if not _index(which, len(primitives)):
            raise ValueError(f"Specify one primitive for {name} in {mesh}")
        slot = item["slots"][which]
        material = doc["materials"][primitives[which]["material"]]
        rgb = material["pbrMetallicRoughness"].get("baseColorFactor", [1, 1, 1])[:3]
        strength = pick.get("emit", target.get("emit", 1.0))
        color = pick.get("color", target.get("color", rgb))[:3]
        if kind == "text":
            link["text"] = pick.get("text", target.get("text", {}))
        emission = [strength] * 3 if kind == "text" else [0.0] * 3
        materials = info.setdefault("materials", {})
        if str(slot) in materials:
            raise ValueError(f"Two independent targets control {body} slot {slot}")
        materials[str(slot)] = [rgb, emission, None]
        link["surfaces"] = [[slot, color, strength, False, None]]
    if unused := meshes.keys() - owners.keys() - desc["bodies"].keys():
        raise ValueError(f"Unassigned meshes require explicit bindings: {sorted(unused)}")
    check_bindings(desc, {label: len(p) for label, p in meshes.items()}, parts)
    return parts


def check_object(folder):
    desc = json.loads((folder / "object.json").read_bytes())
    path = folder / "visual.json"
    if not path.exists() and not desc.get("targets"):
        return 0
    doc = Chunk(folder / "mesh.glb").doc
    meshes = {m["name"]: len(m["primitives"]) for m in doc["meshes"]}
    parts = json.loads(path.read_bytes()) if path.exists() else {}
    for part in desc["bodies"]:
        object_lights(dict(part=part, body="sample_" + part), desc, parts.get(part))
    return check_bindings(desc, meshes, parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=Path(paths.ASSETS) / "objects")
    parser.add_argument("--generate", action="store_true", help="Print a new visual.json for one object")
    parser.add_argument("--selectors", type=Path, help="Local target selection JSON for --generate")
    args = parser.parse_args()
    folder = args.folder
    one = (folder / "object.json").is_file()
    if args.generate:
        if not one:
            parser.error("Select an object directory for --generate")
        try:
            desc = json.loads((folder / "object.json").read_bytes())
            picks = json.loads(args.selectors.read_bytes()) if args.selectors else {}
            result = generate(desc, Chunk(folder / "mesh.glb").doc, picks)
            print(json.dumps(result, indent=1, allow_nan=False))
        except (ValueError, TypeError, KeyError, IndexError, OSError) as exc:
            parser.error(str(exc))
        return
    if args.selectors:
        parser.error("--selectors requires --generate")
    folders = [folder] if one else sorted(path.parent for path in folder.glob("*/object.json"))
    if not folders:
        parser.error("No object directories found")
    problems = []
    count = 0
    for path in folders:
        try:
            count += check_object(path)
        except (ValueError, TypeError, KeyError, IndexError, OSError) as exc:
            problems.append(f"{path.name}: {exc}")
    if problems:
        raise SystemExit("\n".join(problems))
    print(f"Verified {len(folders)} objects and {count} declared targets")


if __name__ == "__main__":
    main()

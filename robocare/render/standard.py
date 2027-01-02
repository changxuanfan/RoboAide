"""Assemble a Lumen import from body-local glTF assets and the scene's visual bindings."""

import functools
import hashlib
import json
import re
from copy import deepcopy
from fnmatch import fnmatchcase
from pathlib import Path

import numpy as np
import zstandard

from robocare import paths

from . import rigs, surface_detail, visual_lights
from .gltf import Chunk
from .lumen_bundle import _relocate
from .object_visuals import local_targets, read_metadata
from .rigs import _stable, bodies, digest, rig_id, variant_id


def layout(spec, state):
    look = spec["look"]
    # Moving a body changes the frame, never the mesh selection.
    shell = digest([spec["objects"], spec["skins"]])
    key = digest([shell, bodies(spec), _stable(look.get("lights")), _stable(look.get("targets")), _stable(state)])
    return shell, key


def _file(root, name):
    path = Path(name)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("Expected a pack-relative asset")
    return root / path


def _read(root, key):
    if not re.fullmatch("[0-9a-f]{64}", key):
        raise ValueError("Expected a resolved visual layout key")
    path = root / "visual" / "layouts" / (key + ".json.zst")
    return json.loads(zstandard.ZstdDecompressor().decompress(path.read_bytes(), max_output_size=64 << 20))


def layout_key(spec, state, *, root=None, authoring=False):
    """Return a resolved, installed opening key, or None for a custom composition."""
    root = Path(root or paths.ASSETS)
    _, key = layout(spec, state)
    folder = root / "visual"
    variant_file = folder / "variants.json"
    variants = json.loads(variant_file.read_bytes()) if variant_file.is_file() else {}
    if key in variants:
        tag = variant_id(spec)
        if tag not in variants[key]:
            raise ValueError("Unrecognized resident or support surface variant")
        key = variants[key][tag]

    if not _file(folder / "layouts", key + ".json.zst").is_file():
        return None
    if not authoring:
        data = rigs.index(root)
        if data is None:
            if (folder / "index.json").is_file():
                raise ValueError("Missing visual/rigs.json.zst. Install the matching asset release.")
        elif not rigs.exact(root, spec, key, data):
            return None
    return key


def _layout(root, spec, state, *, load=None):
    key = layout_key(spec, state, root=root)
    if key is not None:
        return _read(root, key)
    data = rigs.index(root)
    if data is None:
        raise ValueError("Missing visual/rigs.json.zst. Install the matching asset release to edit scenes.")
    keys = json.loads((root / "visual/index.json").read_bytes()).get(rig_id(spec), ())
    original, request, recipe = rigs.select(spec, state, keys, data, lambda k: _read(root, k))
    added, starts = rigs.rebind(recipe, spec, rigs.edits(root, spec, data), original["extra"])
    visual_lights.update(recipe, original, request, {row[0]: i for i, row in enumerate(recipe["bodies"])})
    local = _append(recipe, spec, load or _loader(root), root, added, starts)
    _targets(recipe, original["targets"], request["targets"], added, local, state)
    return recipe


def _local_slot(recipe, key, refs, added, declaration):
    # Room-level appliance presets may add display styling and auxiliary
    # targets. The named port and its physical owner must still match.
    links = recipe["bindings"]["channels"].get(key, ())
    owners = {recipe["bodies"][link["h"]][0] for link in links if link.get("h") in added}
    if not owners or any(ref.get("body") not in owners for ref in refs):
        return False
    if declaration:
        for field in ("body", "object", "material", "mask"):
            if [ref.get(field) for ref in declaration] != [ref.get(field) for ref in refs]:
                return False
    return True


def _targets(recipe, before, after, added, local, state):
    """Reuse a known visual slot by declaration, never by a similar-looking name."""

    def multiple(targets):
        return {key: [refs] if isinstance(refs, dict) else refs for key, refs in targets.items()}

    before, after = multiple(before), multiple(after)
    channels = recipe["bindings"]["channels"]
    lights = {item[0]: item[4] for item in recipe["scene"]["lights"]}
    for links in channels.values():
        for link in links:
            if link["kind"] == "light" and link["ref"] in lights:
                lights[link["ref"]] = link["watts"]
    bank = {}
    for key, refs in before.items():
        if key in channels:
            signature = digest(refs)
            if bank.setdefault(signature, channels[key]) != channels[key]:
                bank[signature] = None
    for key in before.keys() - after.keys():
        channels.pop(key, None)
    for key, refs in after.items():
        if not refs and refs == before.get(key):
            continue
        if not refs:
            raise ValueError(f"Empty visual target {key}")
        if len(refs) == 1 and "alias" in refs[0]:
            target = refs[0]["alias"]
            if target in channels:
                channels[key] = [dict(kind="alias", ref=target)]
            elif key in channels or refs != before.get(key):
                raise ValueError(f"Unbound alias {key} pointing to {target}")
            continue
        if any("light" in ref and ref["light"] not in lights for ref in refs):
            raise ValueError(f"Unknown source for light target {key}")
        if key in channels and before.get(key) == refs:
            # A lamp channel can survive the loss of its bulb through a
            # second binding to an independent room light. Check both.
            for ref in refs:
                if (body := ref.get("body")) and not any(
                    link.get("body") == body or ("h" in link and fnmatchcase(recipe["bodies"][link["h"]][0], body))
                    for link in channels[key]
                ):
                    raise ValueError(f"Remove or retarget {key} on missing surface of {body}")
            continue
        if _local_slot(recipe, key, refs, added, local.get(key)):
            continue
        if any(link["kind"] == "holder" for link in channels.get(key, ())):
            raise ValueError(f"Target name {key} collides with a physical body")
        if slot := bank.get(digest(refs)):
            channels[key] = deepcopy(slot)
        elif all(set(ref) == {"light"} for ref in refs):
            channels[key] = [dict(kind="light", ref=r["light"], watts=lights[r["light"]]) for r in refs]
        else:
            raise ValueError(
                f"No bound visual slot for {key}. Update the object's visual.json or reuse a known target."
            )
    baked = recipe.get("baked", recipe["opening"])
    for key in list(baked):
        typ, _, name = key.partition(":")
        if typ in ("emission", "value", "image") and (
            name not in channels
            or before.get(name) != after.get(name)
            or any(link.get("h") in added for link in channels[name])
        ):
            del baked[key]
    for key, links in channels.items():
        if links and links[0]["kind"] == "alias":
            alias = links
            for _ in range(4):
                if not alias or alias[0]["kind"] != "alias":
                    break
                alias = channels.get(alias[0]["ref"])
            if not alias or alias[0]["kind"] == "alias":
                raise ValueError(f"Invalid or cyclic visual alias {key}")
    for key in state:
        typ, _, name = key.partition(":")
        if typ not in ("liquid", "eyes", "temperature") and name not in channels:
            raise ValueError(f"Opening state {key} has no visual target")


def _translucent(source, mesh):
    materials = source.doc["materials"]
    return any(materials[p["material"]].get("alphaMode") == "BLEND" for p in mesh["primitives"])


def _append(recipe, spec, load, root, added, starts):
    declarations = {}
    if not added:
        return declarations

    # Resolve local metadata once per owner, even for articulated devices with
    # dozens of bodies. Only target declarations contain portable paths.
    @functools.cache
    def metadata(owner):
        directory = _file(root, owner).parent
        visual = directory / "visual.json"
        desc = directory / "object.json"
        config = read_metadata(desc) if desc.is_file() else {}
        return config, json.loads(visual.read_bytes()) if visual.is_file() else {}

    @functools.cache
    def pictures():
        from PIL import Image

        files = {}
        for src in sorted((root / "visual/shared").glob("*.png")):
            with Image.open(src) as im:
                files[hashlib.sha256(im.tobytes()).hexdigest()] = src.name
        return files

    scene, table, meta = recipe["scene"], recipe["bindings"], recipe["meta"]
    identity = [[int(i == j) for j in range(4)] for i in range(4)]
    serial = max((int(name[4:]) for name in scene["objects"] if re.fullmatch(r"Part[0-9]+", name)), default=-1)
    for i in added:
        asset = spec["look"]["assets"][i]
        body, obj, part, variant = recipe["bodies"][i]
        owner = f"objects/{obj}/mesh.glb"
        label = part + ("." + variant if variant else "")
        config, parts = metadata(owner)
        info = deepcopy(parts.get(label, {}))
        prefix = body.removesuffix(part) if part and body.endswith(part) else body + "_"
        if body in table["channels"]:
            raise ValueError(f"Visual body name collides with an existing channel: {body}")
        table["channels"][body] = [dict(kind="holder", ref=i)]
        visual_lights.fixture(recipe, asset, i, config, info)
        for name, target in local_targets(asset, config):
            declarations.setdefault(name, []).append(_stable(target))
        actors = []
        for entry in info.get("meshes", [{"name": label}]):
            source, mesh = load(owner, entry["name"])
            serial += 1
            actor = f"Part{serial:05}"
            actors.append(actor)
            ids = entry.get("slots", range(len(mesh["primitives"])))
            slots = [f"Extra{i}_slot{s}" for s in ids]
            if len(slots) != len(mesh["primitives"]):
                raise ValueError(f"Changed material slots for {body}. Update visual.json.")
            for slot in slots:
                meta["materials"][slot] = slot
            recipe["groups"][-1].append([owner, entry["name"], actor, slots])
            meta["actors"].append([actor, body])
            scene["objects"][actor] = None
            selection = entry.get("select")
            if selection:
                if not 0 <= selection[0] < len(asset.get("states", ())):
                    raise ValueError(f"Missing selector for {body}")
                selection[0] += starts[i]
                if not 0 <= selection[1] < len(table["slots"][selection[0]]):
                    raise ValueError(f"Invalid selector for {body}")
            table["graph"][actor] = ["body", i, entry.get("local", identity), selection, entry.get("hidden", False)]
            if _translucent(source, mesh):
                scene["translucent"].append(actor)
        for slot, material in info.get("materials", {}).items():
            scene["materials"][f"Extra{i}_slot{slot}"] = material
            if material[2]:
                name = material[2] + ".png"
                if name not in recipe["aux"]:
                    if material[2] not in pictures():
                        raise ValueError(f"Missing initial display picture for {body}")
                    recipe["aux"][name] = pictures()[material[2]]

        def channel(suffix):
            return (prefix.removesuffix("_") if not suffix or suffix.startswith(".") else prefix) + suffix

        for key, value in info.get("defaults", {}).items():
            kind, suffix = key.split(":", 1)
            table.setdefault("defaults", {})[kind + ":" + channel(suffix)] = value
        for suffix, links in info.get("channels", {}).items():
            for link in links:
                link["h"] = i
                if link.get("ref") is not None:
                    if not 0 <= link["ref"] < len(actors):
                        raise ValueError(f"Missing actor for {body}/{suffix}")
                    link["ref"] = actors[link["ref"]]
                for surface in link.get("surfaces", ()):
                    surface[0] = f"Extra{i}_slot{surface[0]}"
                    if surface[0] not in scene["materials"]:
                        raise ValueError(f"Missing dynamic material for {body}/{suffix}")
            table["channels"].setdefault(channel(suffix), []).extend(links)
    return declarations


def assemble(folder, spec, state, *, root=None):
    root = Path(root or paths.ASSETS)
    load = _loader(root)
    _assemble(folder, _layout(root, spec, state, load=load), root, load)


def assemble_layout(folder, key, *, root=None, reuse=None):
    """Build a release opening by resolved key, optionally reusing completed GLB chunks."""
    root = Path(root or paths.ASSETS)
    _assemble(folder, _read(root, key), root, _loader(root), reuse=reuse)


def _loader(root):
    cache = {}

    def load(owner, label):
        if owner not in cache:
            src = Chunk(_file(root, owner))
            cache[owner] = src, {m["name"]: m for m in src.doc["meshes"]}
        src, meshes = cache[owner]
        if label not in meshes:
            raise ValueError(f"Missing mesh {label!r} in {owner}")
        return src, meshes[label]

    return load


def _display_windows(bindings, materials, lookup, load):
    """Find flat screens sampling a rectangle of an atlas instead of a whole image."""
    adjusted = set()
    for entries in bindings.get("channels", {}).values():
        for entry in entries:
            actor = entry.get("ref")
            if entry.get("kind") != "object" or actor not in lookup:
                continue
            owner, label, _, slots = lookup[actor]
            for slot, *_ in entry.get("surfaces", ()):
                if slot not in slots or ("text" not in entry and not (slot in materials and materials[slot][2])):
                    continue
                source, mesh = load(owner, label)
                part = mesh["primitives"][slots.index(slot)]

                def attribute(name, width):
                    field = source.doc["accessors"][part["attributes"][name]]
                    return np.frombuffer(source.view(field["bufferView"]), "<f4").reshape(-1, width)

                uv = attribute("TEXCOORD_0", 2)
                if len(uv) != 4:
                    continue
                lo, hi = uv.min(0), uv.max(0)
                if np.any(lo < 0) or np.any(hi > 1) or np.any(hi <= lo) or np.all(hi - lo > 0.999):
                    continue
                if len(np.unique(uv, axis=0)) != 4 or not np.all((uv == lo) | (uv == hi)):
                    continue
                entry.setdefault("text", {})["window"] = [*lo.tolist(), *hi.tolist()]
                # A separate display plate can be only 30 microns above
                # its backing. Keep it clear of depth quantization in UE.
                if actor not in adjusted and len(slots) == 1:
                    normal = attribute("NORMAL", 3).mean(0)
                    if np.linalg.norm(normal) > 0.999:
                        local = np.array(bindings["graph"][actor][2], float)
                        local[:3, 3] += local[:3, :3] @ (normal[[0, 2, 1]] * [1, -1, 1]) * 0.0003
                        bindings["graph"][actor][2] = local.tolist()
                        adjusted.add(actor)


def _layered_geometry(source, mesh):
    """Return (candidate, triangle count) in the object's local coordinates."""
    accessors = source.doc["accessors"]
    parts = mesh["primitives"]
    faces = sum(accessors[p["indices"]]["count"] // 3 for p in parts)
    bounds = []
    for part in parts:
        pos = accessors[part["attributes"]["POSITION"]]
        if "min" not in pos or "max" not in pos:
            continue
        lo, hi = pos["min"], pos["max"]
        thin, width, _ = sorted(b - a for a, b in zip(lo, hi))
        # Include separately authored panels. Their backing can be in a
        # different primitive or in an opaque sibling of a glass surface.
        if thin < 0.0016 and width >= 0.015:
            return True, faces
        mat = source.doc["materials"][part["material"]]
        bounds.append(((*lo, *hi), "baseColorTexture" in mat.get("pbrMetallicRoughness", {})))
    # A wraparound book jacket has a substantial bounding volume. Look for
    # a printed shell and its backing separated by fractions of a mm.
    for i, (outer, printed) in enumerate(bounds):
        for inner, other_printed in bounds[:i]:
            if not (printed or other_printed):
                continue
            delta = max(abs(a - b) for a, b in zip(outer, inner))
            if 1e-6 < delta <= 0.0015:
                return True, faces
    return False, faces


def _regular_meshes(lookup, instances, load):
    # A face label and the backing below it must use the same precision.
    # The exporter splits a body at material boundaries with a ~N suffix.
    families = {}
    for actor, (owner, label, _, _) in lookup.items():
        part = label.split("~", 1)[0]
        group = families.setdefault((owner, part), [])
        group.append((actor, *_layered_geometry(*load(owner, label))))
    regular = set()
    for family in families.values():
        if any(layered for _, layered, _ in family):
            # Limit fallback draw cost, and preserve dense foliage and hair.
            regular.update(actor for actor, _, count in family if count <= 16000)
    regular.update(actor for actor, parent in instances.items() if parent in regular)
    return sorted(regular)


def _diffuse_finishes(lookup, load):
    # Native chunks can be reused across layouts. Resolve their slot IDs from
    # the source even when the build callback is skipped. Leave ambiguous
    # slots alone if two meshes supply different finishes under one name.
    by_slot = {}
    for owner, label, _, slots in lookup.values():
        source, mesh = load(owner, label)
        for part, slot in zip(mesh["primitives"], slots, strict=True):
            finish = surface_detail.diffuse_finish(source, part["material"])
            if by_slot.setdefault(slot, finish) != finish:
                by_slot[slot] = None
    return {slot: finish for slot, finish in by_slot.items() if finish}


def _assemble(folder, recipe, root, load, *, reuse=None):
    scene = recipe["scene"]
    groups = recipe["groups"]
    lookup = {row[2]: row for group in groups for row in group}
    # Identical assets in different objects can share an instance until one
    # of the owners is edited. At that point import its own mesh instead.
    for actor, (owner, label, slots) in recipe.get("copies", {}).items():
        ref, part, _, _ = lookup[scene["instances"][actor]]
        src, mesh = load(owner, label)
        other, orig = load(ref, part)
        key, vectors, _ = src.signature(mesh)
        previous, refs, _ = other.signature(orig)
        if key != previous or not src.matches(vectors, other, refs):
            del scene["instances"][actor]
            groups[-1].append([owner, label, actor, slots])
            lookup[actor] = groups[-1][-1]

    # A material edit can change the Nanite and opacity requirements without
    # changing the layout. Check source meshes even for reused GLB chunks,
    # after resolving copies that now have independent materials.
    blended = {actor for owner, label, actor, _ in lookup.values() if _translucent(*load(owner, label))}
    instances = scene.get("instances", {})
    blended.update(actor for actor, parent in instances.items() if parent in blended)
    # Keep explicitly translucent procedural actors without a source mesh.
    blended.update(actor for actor in scene.get("translucent", ()) if actor not in lookup and actor not in instances)
    scene["translucent"] = sorted(blended)
    scene["regular_meshes"] = _regular_meshes(lookup, instances, load)
    recipe["meta"]["diffuse_finishes"] = _diffuse_finishes(lookup, load)

    for name, file in recipe["aux"].items():
        _file(folder, name).write_bytes(_file(root / "visual" / "shared", file).read_bytes())

    def build(group, path):
        batch = surface_detail.DetailAssembly(root)
        for owner, label, actor, slots in group:
            source, mesh = load(owner, label)
            if len(mesh["primitives"]) != len(slots):
                raise ValueError(f"Changed material slots for {owner}/{label}. Update visual.json.")
            batch.mesh(source, mesh, actor, slots)
        surface_detail.add_detail(batch, root)
        batch.write(path)

    for name, group in zip(scene["chunks"], groups, strict=True):
        path = _file(folder, name)
        if reuse is None:
            build(group, path)
        else:
            reuse(group, path, build)
    bindings = _relocate(recipe["bindings"], publishing=False)
    _display_windows(bindings, scene.get("materials", {}), lookup, load)
    # A recompiled opening can start with a different lamp or display state
    # than the one baked into its source materials. Apply changes on frame one.
    baked = recipe.get("baked", recipe["opening"])
    bindings["initial"] = {k: v for k, v in baked.items() if k.startswith(("emission:", "value:"))}
    bindings["initial"].update(
        {k: "on" if v and v != "off" else "off" for k, v in baked.items() if k.startswith("image:")}
    )
    for name, value in (("bindings", bindings), ("lumen-meta", recipe["meta"]), ("lumen", scene)):
        tmp = folder / (name + ".tmp")
        tmp.write_text(json.dumps(value, separators=(",", ":"), allow_nan=False))
        tmp.replace(folder / (name + ".json"))

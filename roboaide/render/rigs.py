"""Portable authoring data for selecting and editing a published visual layout."""

import functools
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import zstandard

from roboaide import paths


def _stable(value):
    if isinstance(value, dict):
        return {k: _stable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_stable(v) for v in value]
    if isinstance(value, str) and value.startswith("/"):
        if "/../" in value or value.endswith("/.."):
            raise ValueError(f"Unexpected relative segment in visual input: {Path(value).name}")
        for folder, label in ((paths.ASSETS, "assets"), (paths.BENCHMARK, "benchmark")):
            prefix = str(folder).rstrip("/") + "/"
            if value.startswith(prefix):
                return label + "/" + value[len(prefix) :]
        for sep in ("/assets/", "/screens/", "/benchmark/"):
            if sep in value:
                return sep.strip("/") + "/" + value.split(sep, 1)[1]
        raise ValueError(f"Unexpected absolute visual input: {Path(value).name}")
    return value


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def bodies(spec):
    return [[a["body"], a["object"], a["part"], a.get("variant", "")] for a in spec["look"]["assets"]]


def rig_id(spec):
    # MuJoCo numbers the array slots and the unnamed geoms only after the
    # whole room is built. A newly inserted prop shifts later numbers.
    meshes = []
    for row in spec["objects"]:
        item = {k: v for k, v in row.items() if k not in ("v", "f")}
        if re.fullmatch(r"geom[0-9]+", item["name"]):
            item["name"] = ""
        meshes.append(item)
    return digest([meshes, spec["skins"]])


def variant_id(spec):
    # Some occupants share topology but have different face anchors or
    # different bed/seat configurations. Generated filenames are host-specific.
    look = spec["look"]
    heads = [skin["head_signature"] for skin in look.get("skins", {}).values() if "head_signature" in skin]
    return digest([look.get("support_surfaces"), heads])


@functools.lru_cache(maxsize=4096)
def _hash(path, signature):
    # Stat data only invalidates the local memo. Only SHA-256 leaves this process.
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _checksum(path):
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    return _hash(path, (stat.st_dev, stat.st_ino, stat.st_ctime_ns, stat.st_mtime_ns, stat.st_size))


def _sidecars(root, spec):
    owners = {row["object"] for row in spec["look"]["assets"]}
    if any(name in {"", ".", ".."} or "/" in name or "\\" in name for name in owners):
        raise ValueError("Invalid visual object directory")
    return {name: _checksum(root / "objects" / name / "visual.json") for name in owners}


def _profile(spec):
    look = spec["look"]
    rows = look["assets"]
    if len({a["body"] for a in rows}) != len(rows):
        raise ValueError("Duplicate visual body name")
    extra = {}
    for row in rows:
        if row.get("file"):
            expected = f"objects/{row['object']}/mesh.glb"
            source = str(row["file"])
            if (
                "/../" in source
                or source.startswith("../")
                or (source != expected and not source.endswith("/" + expected))
            ):
                raise ValueError(f"Visual source for {row['body']} must match {expected}")
        fields = {k: v for k, v in row.items() if k not in {"file", "body", "object", "part", "variant"}}
        if fields:
            extra[row["body"]] = _stable(fields)
    # Support panels are indexed in the live body array. Their identity is
    # the owning body, independent of how many props were inserted before it.
    panels = {}
    for panel in look.get("support_surfaces", ()):
        i = panel["index"]
        if not isinstance(i, int) or not 0 <= i < len(rows):
            raise ValueError("A support surface refers to a missing visual body")
        panels.setdefault(rows[i]["body"], []).append(digest(dict(panel, index=rows[i]["object"])))
    skins = {}
    for name, skin in look.get("skins", {}).items():
        skins[name] = {
            k: _checksum(Path(v)) if isinstance(v, str) and Path(v).is_absolute() else v for k, v in skin.items()
        }
    # Camera settings, debug overlays and free-body poses are handled by the runtime.
    live = {
        "assets",
        "machine",
        "free_bodies",
        "support_surfaces",
        "skins",
        "object_displays",
        "lights",
        "sun",
        "targets",
        "render",
    }
    environment = {k: digest(_stable(v)) for k, v in look.items() if k not in live}
    return dict(
        environment=environment,
        resident=digest(skins),
        geometry=spec.get("geometry_sha256"),
        panels=panels,
        extra=extra,
        lights=_stable(look.get("lights", [])),
        sun=_stable(look.get("sun")),
        targets=_stable(look.get("targets", {})),
    )


# Opening-specific selectors differ even when several tasks use the same
# room. Keep a single read-only copy of each declaration in memory.
_SHARED = ("lights", "targets", "environment", "extra", "panels")


def _share(layouts):
    tables = {}
    for field in _SHARED:
        rows, indices = [], {}
        for key in sorted(layouts):
            profile = layouts[key]
            signature = digest(profile[field])
            if signature not in indices:
                indices[signature] = len(rows)
                rows.append(profile[field])
            profile[field] = indices[signature]
        tables[field] = rows
    return tables


def build(openings, destination, *, root=None):
    """Write a deterministic authoring index from resolved (key, spec, state) triples."""
    root = Path(root or paths.ASSETS)
    layouts = {}
    sidecars = {}
    for key, spec, state in openings:
        profile = _profile(spec)
        if layouts.setdefault(key, profile) != profile:
            raise ValueError(f"Opening {key} has incompatible authoring inputs")
        for owner, signature in _sidecars(root, spec).items():
            if sidecars.setdefault(owner, signature) != signature:
                raise ValueError(f"Visual bindings changed during indexing for {owner}")
    expected = {p.name.split(".")[0] for p in (root / "visual/layouts").glob("*.json.zst")}
    if layouts.keys() != expected:
        raise ValueError("Incomplete authoring inputs for the installed visual layouts")
    data = dict(version=1, layouts=layouts, sidecars=sidecars, tables=_share(layouts))
    raw = json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    Path(destination).write_bytes(zstandard.ZstdCompressor(level=12).compress(raw))


@functools.lru_cache(maxsize=2)
def _index(data):
    raw = zstandard.ZstdDecompressor().decompress(data, max_output_size=64 << 20)
    index = json.loads(raw)
    if index.get("version") != 1:
        raise ValueError("Unsupported visual rig index version")
    for field, rows in index.pop("tables", {}).items():
        if field not in _SHARED or not isinstance(rows, list):
            raise ValueError(f"Invalid visual rig table: {field}")
        for key, profile in index["layouts"].items():
            i = profile.get(field)
            if type(i) is not int or not 0 <= i < len(rows):
                raise ValueError(f"Invalid {field} reference for visual layout {key}")
            profile[field] = rows[i]
    return index


def index(root):
    path = root / "visual/rigs.json.zst"
    return _index(path.read_bytes()) if path.is_file() else None


def edits(root, spec, data):
    """Return all owners with modified mesh bindings, including deleted sidecars."""
    changed = set()
    for owner, signature in _sidecars(root, spec).items():
        if owner in data["sidecars"] and data["sidecars"][owner] != signature:
            if signature is None:
                raise ValueError(f"Missing visual.json for {owner}. Restore the object's mesh bindings.")
            changed.add(owner)
    return changed


def exact(root, spec, key, data):
    if key not in data["layouts"]:
        raise ValueError("Visual rig index is incomplete. Install the matching asset release.")
    return data["layouts"][key] == _profile(spec) and not edits(root, spec, data)


def _distance(opening, state):
    # Every added liquid container contributes to one shared frame list.
    # Compare shapes individually so a new cup cannot mask a running tap.
    liquids = "liquid:shapes"
    old = Counter(map(digest, opening.get(liquids) or ()))
    new = Counter(map(digest, state.get(liquids) or ()))
    changed = (old | new).total() - (old & new).total()
    return changed + sum(opening.get(k) != state.get(k) for k in (state.keys() | opening.keys()) - {liquids})


def select(spec, state, keys, data, read):
    """Require a compatible environment and a unique nearest opening."""
    request = _profile(spec)
    rows = {tuple(row) for row in bodies(spec)}
    names = {row[0] for row in rows}
    normalized = _stable(state)
    best = result = None
    ambiguous = False
    differences = set()
    for key in keys:
        original = data["layouts"][key]
        a, b = original["environment"], request["environment"]
        if a != b:
            differences.update(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))
            continue
        if original["geometry"] != request["geometry"]:
            differences.add("static mesh geometry")
            continue
        if original["resident"] != request["resident"]:
            differences.add("resident")
            continue
        if {k: v for k, v in original["panels"].items() if k in names} != request["panels"]:
            differences.add("support_surfaces")
            continue
        recipe = read(key)
        before = {tuple(row) for row in recipe["bodies"]}
        retained = rows & before
        if any(original["extra"].get(row[0]) != request["extra"].get(row[0]) for row in retained):
            differences.add("body metadata or joint selectors")
            continue
        opening = recipe["opening"]
        distance = (
            len(before ^ rows),
            _distance(opening, normalized),
            sum(original[k] != request[k] for k in ("targets", "lights", "sun")),
        )
        if best is None or distance < best:
            best, result, ambiguous = distance, (original, request, recipe), False
        elif distance == best:
            ambiguous = True
    if result is None:
        why = ", ".join(sorted(differences)) or "room, resident or robot topology"
        raise ValueError(f"No matching visual rig for {why}. Install or author a compatible layout.")
    if ambiguous:
        raise ValueError("Ambiguous visual rig. Choose a compatible opening before editing the scene.")
    return result


def _prune(recipe, removed):
    """Remove only invalidated actors, promoting live instances when their source disappears."""
    scene, meta = recipe["scene"], recipe["meta"]
    copies = recipe.setdefault("copies", {})
    groups = recipe["groups"]
    sources = {actor: (owner, label, slots) for group in groups for owner, label, actor, slots in group}
    for actor, source in list(scene["instances"].items()):
        if actor in removed:
            del scene["instances"][actor]
            copies.pop(actor, None)
        elif source in removed:
            # A copy in another asset may have diverged since publication.
            owner, label, slots = copies.pop(actor, sources[source])
            groups[-1].append([owner, label, actor, slots])
            del scene["instances"][actor]
    for group in groups:
        group[:] = [row for row in group if row[2] not in removed]
    for i in reversed(range(len(groups))):
        if not groups[i] and len(groups) > 1:
            del groups[i], scene["chunks"][i]
    for actor in removed:
        scene["objects"].pop(actor)
        scene.get("layers", {}).pop(actor, None)
    scene["translucent"] = [actor for actor in scene["translucent"] if actor not in removed]
    meta["actors"] = [row for row in meta["actors"] if row[0] not in removed]
    used = {slot for group in groups for row in group for slot in row[3]}
    for _, _, slots in copies.values():
        used.update(slots)
    for table in (scene, meta):
        table["materials"] = {k: v for k, v in table["materials"].items() if k in used}


def rebind(recipe, spec, edited, extra):
    """Remap body and joint indices after insertion, removal, replacement or reordering."""
    rows = bodies(spec)
    positions = {tuple(row): i for i, row in enumerate(rows)}
    old = recipe["bodies"]
    indices = {
        i: positions[tuple(row)] for i, row in enumerate(old) if tuple(row) in positions and row[1] not in edited
    }
    removed = {row[0] for i, row in enumerate(old) if i not in indices}
    table = recipe["bindings"]
    starts, slots = [], []
    for row in spec["look"]["assets"]:
        starts.append(len(slots))
        slots.extend(entry["values"] for entry in row.get("states", ()))
    # Each selector is an offset into the old flattened joint array. Keep
    # the body-local offset even for a part with multiple selectors.
    remap = {}
    offset = 0
    for i, row in enumerate(old):
        count = len(extra.get(row[0], {}).get("states", ()))
        if i in indices:
            remap.update({offset + j: starts[indices[i]] + j for j in range(count)})
        offset += count
    gone = set()
    for actor, row in list(table["graph"].items()):
        kind, i, _, selector, _ = row
        if kind != "body":
            continue
        if i not in indices:
            gone.add(actor)
            del table["graph"][actor]
            continue
        row[1] = indices[i]
        if selector:
            index = remap.get(selector[0])
            if index is None or slots[index] != table["slots"][selector[0]]:
                raise ValueError(f"Changed joint selector for {old[i][0]}")
            selector[0] = index
    table["slots"] = slots
    if gone:
        _prune(recipe, gone)
    for name, row in list(table["light_parents"].items()):
        if row[0] == "body":
            if row[1] not in indices:
                del table["light_parents"][name]
            else:
                row[1] = indices[row[1]]
    for name, links in list(table["channels"].items()):
        keep = []
        for link in links:
            if link.get("body") in removed or link.get("ref") in gone:
                continue
            field = "ref" if link["kind"] == "holder" else "h"
            if field in link:
                if link[field] not in indices:
                    continue
                link[field] = indices[link[field]]
            keep.append(link)
        if keep:
            table["channels"][name] = keep
        else:
            del table["channels"][name]
    recipe["bodies"] = rows
    return sorted(set(range(len(rows))) - set(indices.values())), starts

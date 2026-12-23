"""Reindex existing visual layouts after collision-only edits renumber MuJoCo geoms."""

import argparse
import copy
import json
import math
import multiprocessing
import os
import shutil
import sys
import tempfile
from pathlib import Path

import zstandard

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from roboaide import catalog, paths
from roboaide.render import rigs, standard
from roboaide.render.lumen_bundle import _identity


def _read(root):
    folder = root / "visual"
    groups = json.loads((folder / "index.json").read_bytes())
    openings = json.loads((folder / "openings.json").read_bytes())
    variants = folder / "variants.json"
    return groups, openings, json.loads(variants.read_bytes()) if variants.exists() else {}


def _plan(root, requests, assets):
    groups, openings, variants = _read(root)
    keys = [key for group in groups.values() for key in group]
    if len(keys) != len(set(keys)) or set(keys) != {entry["layout"] for entry in openings.values()}:
        raise ValueError("Incomplete or duplicate layout index")
    if {p.name for p in (root / "visual/layouts").iterdir()} != {k + ".json.zst" for k in keys}:
        raise ValueError("Installed layout files differ from the index")
    if {row["id"].lower() for row in requests} != openings.keys():
        raise ValueError("The request catalog differs from the opening index")
    selected = set()
    matched = set()
    for group in groups.values():
        included = set()
        for key in group:
            if assets:
                included.update(row[1] for row in standard._read(root, key)["bodies"] if row[1] in assets)
        if included or not assets:
            selected.update(group)
            matched.update(included)
    if missing := set(assets) - matched:
        raise ValueError(f"No published layout uses {sorted(missing)}")
    for base, aliases in variants.items():
        if not any(base in group and base in aliases.values() and set(aliases.values()) <= set(group)
                   for group in groups.values()):
            raise ValueError(f"Invalid variant family for {base}")
    plan = []
    for row in requests:
        entry = openings[row["id"].lower()]
        if entry != dict(_identity(row), layout=entry["layout"]):
            raise ValueError(f"Published task identity changed for {row['id']}")
        if entry["layout"] in selected:
            plan.append(row)
    return plan


def _liquid_columns(before, after):
    """Allow a filled vessel to settle or drain without changing its bindings."""
    updated = copy.deepcopy(before)
    columns = updated.get("liquid:shapes", [])
    current = after.get("liquid:shapes", [])
    if len(columns) != len(current):
        return False
    for old, new in zip(columns, current, strict=True):
        if old.get("shape") != "body":
            continue
        if "height" in old:
            height = new.get("height")
            if type(height) not in (int, float) or not math.isfinite(height) or height <= 0:
                return False
            old["height"] = height
        for field in ("center", "axis"):
            v = new.get(field)
            if field not in old or not isinstance(v, list) or len(v) != 3 or not all(
                type(x) in (int, float) and math.isfinite(x) for x in v
            ):
                return False
            if field == "axis" and abs(math.hypot(*v) - 1) > .0001:
                # Shape coordinates are rounded to four decimal places.
                return False
            old[field] = v
    return rigs.digest(updated) == rigs.digest(after)


def _checked(root, row, spec, state, *, liquid_columns=False):
    groups, openings, variants = _read(root)
    task = row["id"].lower()
    key = openings[task]["layout"]
    recipe = standard._read(root, key)
    data = rigs.index(root)
    opening = rigs._stable(state)
    # rig_id ignores array-slot names and generated geom numbers. Check the actual
    # geometry digest, authoring inputs, actor order and initial channels separately.
    if (not spec.get("geometry_sha256") or data is None
            or key not in groups.get(rigs.rig_id(spec), ())
            or not rigs.exact(root, spec, key, data)
            or recipe["bodies"] != rigs.bodies(spec)):
        raise ValueError(f"{task} has visible changes. Re-export its visual assets.")
    for aliases in variants.values():
        if key in aliases.values() and aliases.get(rigs.variant_id(spec)) != key:
            raise ValueError(f"{task} changed resident or support-surface variant")
    target = standard.layout(spec, state)[1]
    if rigs.digest(recipe["opening"]) != rigs.digest(opening):
        if not liquid_columns or not _liquid_columns(recipe["opening"], opening):
            raise ValueError(f"{task} changed initial visual channels. Re-export its visual assets.")
        return task, target, opening
    return task, target


def _capture(job):
    from tools.bulk_prepare import _capture as capture

    row, cache, liquid_columns = job
    row, spec, state = capture((row, cache))
    return _checked(Path(paths.ASSETS), row, spec, state, liquid_columns=liquid_columns)


def _mapping(groups, openings, variants, expected, captures, *, replacements=None):
    remaining = {row["id"].lower() for row in expected}
    raw = {}
    if replacements is None:
        replacements = {}
    for task, new, *changed in captures:
        if task not in remaining:
            raise ValueError(f"Unexpected or duplicate opening {task}")
        remaining.remove(task)
        old = openings[task]["layout"]
        if changed:
            replacements[old], = changed
        if raw.setdefault(old, new) != new:
            raise ValueError(f"Tasks sharing {old} no longer have a single layout")
    if remaining:
        raise ValueError(f"Missing captures for {sorted(remaining)}")
    rename = {key: raw.get(key, key) for group in groups.values() for key in group}
    updated = {}
    for base, aliases in variants.items():
        # Residents can share the same layout hash before a simulation edit
        # but settle with different liquid poses. Keep each distinct recipe
        # and require an exact resident match within each resulting family.
        families = {}
        for tag, key in aliases.items():
            families.setdefault(raw.get(key, base), {})[tag] = key
        if len(families) > 1 and (not replacements.keys() & aliases.values()
                                  or not set(aliases.values()) <= raw.keys()):
            raise ValueError(f"Variant family split at {base}")
        for target, members in families.items():
            primary = base if base in members.values() else min(members.values())
            for tag, key in members.items():
                if target == base:
                    rename[key] = key
                else:
                    rename[key] = target if key == primary else rigs.digest([target, tag])
            updated[target] = {tag: rename[key] for tag, key in members.items()}
    if any(k != v and v in rename for k, v in rename.items()):
        raise ValueError("A new layout key collides with another source layout")
    if len(set(rename.values())) != len(rename):
        raise ValueError("Distinct layouts would share a key")
    return rename, updated


def reindex(root, destination, plan, captures, *, changes=None):
    """Stage only the layout files and their indexes. Leave the installed pack intact."""
    if destination.exists():
        raise FileExistsError(destination)
    if changes and (changes.resolve().is_relative_to(destination.resolve())
                    or changes.resolve().is_relative_to(root.resolve())):
        raise ValueError("Write the changes file outside the source and destination trees")
    if changes and changes.exists():
        raise FileExistsError(changes)
    groups, openings, variants = _read(root)
    replacements = {}

    rename, variants = _mapping(groups, openings, variants, plan, captures, replacements=replacements)
    data = copy.deepcopy(rigs.index(root))
    if data is None or data["layouts"].keys() != rename.keys():
        raise ValueError("Visual rig index differs from installed layouts")
    data["layouts"] = {rename[k]: profile for k, profile in data["layouts"].items()}
    data["tables"] = rigs._share(data["layouts"])
    for item in openings.values():
        item["layout"] = rename[item["layout"]]
    groups = {rid: [rename[k] for k in keys] for rid, keys in groups.items()}

    def compact(value):
        return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp) / "visual"
        (stage / "layouts").mkdir(parents=True)
        for key, target in rename.items():
            src = root / "visual/layouts" / (key + ".json.zst")
            dst = stage / "layouts" / (target + ".json.zst")
            if key in replacements:
                recipe = standard._read(root, key)
                recipe["opening"] = replacements[key]
                dst.write_bytes(zstandard.ZstdCompressor(level=12).compress(compact(recipe)))
            else:
                shutil.copyfile(src, dst)
        (stage / "index.json").write_text(json.dumps(groups, separators=(",", ":")))
        (stage / "openings.json").write_text(json.dumps(openings, sort_keys=True, indent=2) + "\n")
        (stage / "variants.json").write_bytes(compact(variants))
        (stage / "rigs.json.zst").write_bytes(zstandard.ZstdCompressor(level=12).compress(compact(data)))
        if changes:
            moves = {}
            if replacements:
                files = json.loads((root / "manifest.json").read_bytes())["files"]
            for key, target in rename.items():
                if key != target:
                    src = f"visual/layouts/{key}.json.zst"
                    moves[src] = None
                    if key in replacements:
                        # Only byte-identical renames can use stage_assets' "from".
                        credit = {k: v for k, v in files[src].items() if k not in ("bytes", "sha256")}
                    else:
                        credit = {"from": src}
                    moves[f"visual/layouts/{target}.json.zst"] = credit
            for path in stage.glob("*.json*"):
                original = root / "visual" / path.name
                if not original.exists() or original.read_bytes() != path.read_bytes():
                    moves["visual/" + path.name] = {}
            changes.parent.mkdir(parents=True, exist_ok=True)
            with changes.open("x") as stream:
                json.dump(moves, stream, sort_keys=True, indent=2)
                stream.write("\n")
        stage.rename(destination)
    return sum(k != v for k, v in rename.items())


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("destination", type=Path, help="New directory for layouts and four visual indexes")
    parser.add_argument("--changes", type=Path, help="New stage_assets changes file outside the pack and staging directory")
    parser.add_argument("--liquid-columns", action="store_true",
                        help="Also update liquid column positions, axes and heights after settling")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--asset", action="append", default=[], help="Limit builds to rigs using this asset. Repeat as needed.")
    parser.add_argument("--plan", action="store_true", help="List affected tasks without building any worlds")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Use a positive worker count")
    root = Path(paths.ASSETS)
    plan = _plan(root, list(catalog.requests()), set(args.asset))
    print(f"Selected {len(plan)} published task openings", flush=True)
    if args.plan:
        print(" ".join(row["id"] for row in plan))
        return
    if args.destination.exists():
        parser.error("Choose a new staging directory")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    with tempfile.TemporaryDirectory() as cache, multiprocessing.get_context("spawn").Pool(
        args.workers, maxtasksperchild=1
    ) as pool:
        samples = pool.imap_unordered(_capture, [(row, cache, args.liquid_columns) for row in plan])
        changed = reindex(root, args.destination, plan, samples, changes=args.changes)
    print(f"Reindexed {changed} layouts in {args.destination}")


if __name__ == "__main__":
    main()

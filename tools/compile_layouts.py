"""Compile visual layouts for new openings using installed room and resident rigs.

Run against a copy of the pack before updating its release manifest.
The destination is the copy's visual directory. A normal build captures
the full catalog. For incremental builds use --task and a common --records
directory outside the pack. Rerun affected tasks after edits. Every invocation
replaces the destination indexes and layouts with the selected openings,
including all previously accumulated records when --records is used.

This reuses body-local glTF meshes and live deformation bindings. New robot
or skin topology, architecture and environments need compatible source rigs.
"""

import argparse
import hashlib
import json
import multiprocessing
import os
import sys
import tempfile
from pathlib import Path

import zstandard

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from roboaide import catalog, paths
from roboaide.render import rigs, standard, visual_lights
from roboaide.render.lumen_bundle import _identity


def _json(value):
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()


def _pack(value):
    return zstandard.ZstdCompressor(level=12).compress(_json(value))


def _resident_parts(recipe):
    """Map each resident mesh to its live skin or head attachment by name."""
    labels = dict(recipe["meta"]["actors"])
    parts = {}
    for group in recipe["groups"]:
        for row in group:
            if not row[0].startswith("visual/resident/"):
                continue
            actor, slots = row[2:]
            name = labels[actor]
            if name in parts or actor in recipe["bindings"]["graph"]:
                raise ValueError(f"Invalid resident actor {name}")
            parts[name] = (
                row,
                (
                    recipe["bindings"]["skins"].get(actor),
                    recipe["scene"]["layers"].get(actor),
                    actor in recipe["scene"]["translucent"],
                    recipe["scene"]["objects"][actor] is not None,
                    [recipe["meta"]["materials"][slot] for slot in slots],
                ),
            )
    return parts


def _resident(root, recipe, profiles, resident):
    """Bring the matching head anchors and meshes from another room as one set."""
    parts = _resident_parts(recipe)
    if parts:
        for key in sorted(profiles):
            if profiles[key]["resident"] != resident:
                continue
            donor = standard._read(root, key)
            source = _resident_parts(donor)
            if source.keys() != parts.keys() or any(parts[n][1] != source[n][1] for n in parts):
                continue
            for name, (row, _) in parts.items():
                row[:2] = source[name][0][:2]
            recipe["aux"]["heads.npz"] = donor["aux"]["heads.npz"]
            return
    raise ValueError("Missing a compatible resident mesh and head anchor set")


# Day and night presets select different scenery, ambient settings and initial
# devices. The backdrop mesh and material must come from the requested preset.
_SKY = {
    "backdrop",
    "daylight",
    "exposure",
    "sky_model",
    "state0",
    "time",
    "hdri",
    "hdri_strength",
    "hdri_rot",
    "hdri_hsv",
    "hdri_view",
    "hdri_tint",
}


def _backdrop(recipe):
    (row,) = [
        row
        for group in recipe["groups"]
        for row in group
        if row[0].startswith("visual/environment/") and row[1].split("~")[0] == "backdrop"
    ]
    (slot,) = row[3]
    return row, slot


def _lighting(root, recipe, profiles, profile, request, state):
    sky = request["environment"]
    row, slot = _backdrop(recipe)
    for key, source in sorted(profiles.items()):
        if any(source["environment"].get(k) != sky.get(k) for k in _SKY - {"time", "state0"}):
            continue
        donor = standard._read(root, key)
        other, material = _backdrop(donor)
        if recipe["scene"]["objects"][row[2]] != donor["scene"]["objects"][other[2]]:
            continue
        row[:2] = other[:2]
        recipe["scene"]["materials"][slot] = donor["scene"]["materials"][material]
        break
    else:
        raise ValueError("No matching backdrop for the lighting preset")

    # A night preset can omit switched fixtures. Keep their rated power
    # and bindings when the actual switches still drive them at runtime.
    active = {
        link["ref"]
        for name, links in recipe["bindings"]["channels"].items()
        if "emission:" + name in state
        for link in links
        if link["kind"] == "light"
    }
    lights = list(request["lights"])
    missing = active - {light["name"] for light in lights}
    lights.extend(light for light in profile["lights"] if light["name"] in missing)
    return dict(request, lights=lights)


def _source(root, spec, state):
    # For an authored release, panel offsets may change with the arrangement
    # of the support columns. Lumen uses the rigid body-local mesh. Require
    # the same panel owners and keep the new panel fingerprints in the index.
    data = rigs.index(root)
    if data is None or not spec.get("geometry_sha256"):
        raise ValueError("Missing visual rigs or scene geometry digest")
    request = rigs._profile(spec)
    rows = {tuple(row) for row in rigs.bodies(spec)}
    keys = json.loads((root / "visual/index.json").read_bytes()).get(rigs.rig_id(spec), ())
    candidates = []
    for key in keys:
        profile = data["layouts"][key]
        before_sky, after_sky = profile["environment"], request["environment"]
        changed = {k for k in before_sky.keys() | after_sky.keys() if before_sky.get(k) != after_sky.get(k)}
        if profile["geometry"] != request["geometry"] or changed - _SKY:
            continue
        if changed and "backdrop" not in changed:
            continue
        recipe = standard._read(root, key)
        before = {tuple(row) for row in recipe["bodies"]}
        retained = rows & before
        if any(profile["extra"].get(row[0]) != request["extra"].get(row[0]) for row in retained):
            continue
        if profile["panels"].keys() != request["panels"].keys() or not (
            request["panels"].keys() <= {row[0] for row in retained}
        ):
            continue
        distance = (
            bool(changed),
            profile["resident"] != request["resident"],
            len(rows ^ before),
            profile["panels"] != request["panels"],
            rigs._distance(recipe["opening"], rigs._stable(state)),
            key,
        )
        candidates.append((distance, profile, recipe))
    if not candidates:
        raise ValueError("No compatible geometry, resident and panel owners in the source pack")
    _, profile, recipe = min(candidates)
    if profile["resident"] != request["resident"]:
        _resident(root, recipe, data["layouts"], request["resident"])
    if profile["environment"] != request["environment"]:
        request = _lighting(root, recipe, data["layouts"], profile, request, state)
    added, starts = rigs.rebind(recipe, spec, rigs.edits(root, spec, data), profile["extra"])
    visual_lights.update(recipe, profile, request, {row[0]: i for i, row in enumerate(recipe["bodies"])})
    local = standard._append(recipe, spec, standard._loader(root), root, added, starts)
    standard._targets(recipe, profile["targets"], request["targets"], added, local, state)
    return recipe


def compile_opening(root, row, spec, state):
    recipe = _source(root, spec, state)
    look = spec["look"]
    if not look.get("sun") and look.get("hdri_tint") and look.get("backdrop"):
        # Imported garden panoramas share a display-referred texture. The
        # daytime material emits 18 even after removing the sun. Apply the
        # night preset in linear colour and avoid lighting the shell twice.
        _, slot = _backdrop(recipe)
        material = recipe["scene"]["materials"][slot]
        radiance = 18 * look["backdrop"]["strength"] * 2 ** look.get("exposure", 0)
        material[0] = [0, 0, 0]
        material[1] = [radiance * channel for channel in look["hdri_tint"]]
    opening = rigs._stable(state)
    baked = {
        k: v
        for k, v in recipe.get("baked", recipe["opening"]).items()
        if k.startswith(("image:", "emission:", "value:"))
    }
    if baked != {k: v for k, v in opening.items() if k.startswith(("image:", "emission:", "value:"))}:
        recipe["baked"] = baked
    recipe["opening"] = opening
    return dict(
        task=row["id"].lower(),
        entry=_identity(row),
        base=standard.layout(spec, state)[1],
        rig=rigs.rig_id(spec),
        tag=rigs.variant_id(spec),
        profile=rigs._profile(spec),
        sidecars=rigs._sidecars(root, spec),
        recipe=_pack(recipe),
    )


def write_indexes(destination, results):
    """Stage recipes and four indexes in the visual directory of a copied pack."""
    if destination.resolve().is_relative_to(Path(paths.ASSETS).resolve()):
        raise ValueError("Choose a staging directory outside the installed pack")
    destination.mkdir(parents=True, exist_ok=True)
    layouts = destination / "layouts"
    if layouts.is_symlink():
        raise ValueError("Stage layouts in a private directory")
    layouts.mkdir(exist_ok=True)
    families = {}
    for item in results:
        families.setdefault(item["base"], set()).add(item["tag"])
    groups, openings, variants, profiles, sidecars, recipes = {}, {}, {}, {}, {}, {}
    for item in results:
        task, base, tag = item["task"], item["base"], item["tag"]
        if task in openings:
            raise ValueError(f"Duplicate opening for {task}")
        key = base if tag == min(families[base]) else rigs.digest([base, tag])
        if len(families[base]) > 1:
            variants.setdefault(base, {})[tag] = key
        openings[task] = dict(item["entry"], layout=key)
        groups.setdefault(item["rig"], set()).add(key)
        if profiles.setdefault(key, item["profile"].copy()) != item["profile"]:
            raise ValueError(f"Conflicting rig profiles for {task}")
        if recipes.setdefault(key, item["recipe"]) != item["recipe"]:
            raise ValueError(f"Conflicting recipes for {task}")
        for owner, signature in item["sidecars"].items():
            if sidecars.setdefault(owner, signature) != signature:
                raise ValueError(f"Inconsistent mesh metadata for {owner}")
    if not recipes:
        raise ValueError("No captures to publish")
    data = dict(version=1, layouts=profiles, sidecars=sidecars, tables=rigs._share(profiles))
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp)
        for key, value in recipes.items():
            path = stage / (key + ".json.zst")
            path.write_bytes(value)
            path.replace(layouts / path.name)
        (stage / "index.json").write_bytes(_json({k: sorted(v) for k, v in groups.items()}))
        (stage / "rigs.json.zst").write_bytes(_pack(data))
        (stage / "variants.json").write_bytes(_json(variants))
        (stage / "openings.json").write_text(json.dumps(openings, sort_keys=True, indent=2) + "\n")
        for path in stage.iterdir():
            path.replace(destination / path.name)
        for path in layouts.glob("*.json.zst"):
            if path.name.removesuffix(".json.zst") not in recipes:
                path.unlink()
    return openings


def _request(task):
    """Read one in-progress task before the complete catalog is available."""
    from roboaide.harness.task import Task

    scene = dict(catalog.services())[task]
    path = catalog.ROOT / scene / "tasks" / task.lower() / "public.yaml"
    setup = Task(path.parent, metadata_only=True)
    if setup.init["service"] != task or setup.scene != scene or setup.rand["episodes"] != 1:
        raise ValueError(f"Unexpected setup for {task}")
    return dict(
        id=task,
        robot=setup.meta["scene_options"]["robot"],
        scene=scene,
        ordinal=0,
        file=path.relative_to(catalog.ROOT).as_posix(),
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )


def _compile(job):
    from tools.bulk_prepare import _capture

    row, cache = job
    try:
        result = compile_opening(Path(paths.ASSETS), *_capture((row, cache)))
    except Exception as exc:
        exc.add_note(f"Compiling {row['id']}")
        raise
    print(f"Compiled {row['id']}", flush=True)
    return result


def _merge(records, results):
    """Accumulate staged recipes across partial builds in a private working directory."""
    records.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=records) as tmp:
        for result in results:
            path = Path(tmp) / (result["task"] + ".json.zst")
            data = dict(result, recipe=result["recipe"].hex())
            path.write_bytes(_pack(data))
            path.replace(records / path.name)
    combined = []
    for task, _ in catalog.services():
        path = records / (task.lower() + ".json.zst")
        if path.is_file():
            data = json.loads(zstandard.ZstdDecompressor().decompress(path.read_bytes(), max_output_size=64 << 20))
            data["recipe"] = bytes.fromhex(data["recipe"])
            combined.append(data)
    return combined


def main():
    import fcntl

    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "destination", type=Path, help="Replace the layouts and indexes in this staged visual directory"
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--task",
        type=str.upper,
        action="append",
        choices=dict(catalog.services()),
        help="Select one opening. Repeat for multiple openings. Defaults to the complete catalog",
    )
    parser.add_argument(
        "--records",
        type=Path,
        help="Accumulate partial builds here, outside the pack. Use a fresh directory for each release",
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Use a positive worker count")
    if args.destination.resolve().is_relative_to(Path(paths.ASSETS).resolve()):
        parser.error("Choose a staging directory outside the installed pack")
    if args.records and any(
        args.records.resolve().is_relative_to(path.resolve()) for path in (Path(paths.ASSETS), args.destination)
    ):
        parser.error("Keep working records outside the installed and staged visual assets")
    rows = [_request(task) for task in args.task] if args.task else list(catalog.requests())
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    with (
        tempfile.TemporaryDirectory() as cache,
        multiprocessing.get_context("spawn").Pool(min(args.workers, len(rows)), maxtasksperchild=1) as pool,
    ):
        results = pool.map(_compile, [(row, cache) for row in rows], chunksize=1)
    # Lock only publication. Independent workers can capture worlds concurrently.
    args.destination.mkdir(parents=True, exist_ok=True)
    fd = os.open(args.destination, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        if args.records:
            results = _merge(args.records, results)
        openings = write_indexes(args.destination, results)
    finally:
        os.close(fd)
    print(f"Indexed {len(openings)} openings in {args.destination}")


if __name__ == "__main__":
    main()

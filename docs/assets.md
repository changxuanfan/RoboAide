# Standard source assets

Release `0.4.5+data90` installs 1,796 object directories. Its 28 archives occupy about 3.12 GiB and expand to about 4.65 GiB plus the manifest. Keep 12 GiB free during installation. Allow separate space for the simulator, Unreal and derived native assets. The full scene pack includes **noncommercial material**. See [NOTICE](../NOTICE) and the installed `licences.json`, `sources.json` and `credits/`.

## Build from public downloads

For a fresh checkout use [the full setup](install.md). It installs the source pack directly from [the dataset](https://huggingface.co/datasets/fanchangxuan/roboaide-assets/tree/data90/__releases__/data90). It does not reconstruct older releases or start an editor. In an existing simulator environment, install only the pack with

```bash
python -m roboaide.harness fetch --assets-only
python -m roboaide.harness fetch --assets-only --check
python -m roboaide.physics.asset_index check
```

A nonempty mismatched directory is left intact. Keep it with the original checkout for older recordings. Use a fresh checkout or specify `--assets-dir` for staging. The simulator expects `assets/` under the checkout root.

## Build offline

Copy the files named in [the release descriptor](../roboaide/data/asset_release.json) into one directory. In the installed environment run

```bash
python -m roboaide.harness fetch --assets-only --assets-from /path/to/shards
```

The fetcher checks archive sizes, hashes and member counts, the manifest digest and each extracted file before installing the staged directory. Keep the pinned descriptor in source control. When copying the pack, include the [Noto Sans SC](../LICENSES/noto_sans_sc.txt) and [DSEG](../LICENSES/dseg.txt) licences alongside the archives. The object index verifies the files grouped under each object, including visual bindings.

## Release contents

The 120 openings use 75 layouts. The pack includes editable meshes, textures, collision geometry, visual bindings, source credits and licences. Authoring prompts, search logs and generation settings are excluded. Changes to this metadata do not change the physical geometry or images. Install into a fresh checkout and run `./ra prepare-lumen --tasks all --native` to build the matching Unreal library.

## Visual asset ownership

| File | What to edit |
| --- | --- |
| `objects/<id>/object.json` | Physical frames, joints, roles, behavior configuration and target names |
| `objects/<id>/collision.npz` | Convex contacts in the physical frames |
| `objects/<id>/mesh.glb` | Named meshes in local metres with glTF Y up and embedded PBR textures |
| `objects/<id>/visual.json` | Optional child meshes, placement matrices, joint selectors and device material slots |
| `visual/` | Shared room, robot, resident and environment meshes, opening bindings and display images |

See [authoring GLB meshes](gltf.md), [authoring a device surface](object-visuals.md) and [editing placements and rooms](editing-scenes.md) for the corresponding validation commands.

The pack has 8,869 payloads. `visual/openings.json` maps the 120 primary task assignments to 75 layouts. `variants.json` disambiguates layouts with distinct residents or support surfaces. `rigs.json.zst` records the validated source geometry, light, material and binding information used to check edits. The body mesh and expression identify each prepared face. The same head transform drives glasses and hair. All of these files live under `visual/`. Their contents travel with the release.

A placement picks an object and identifies the physical body for each visible part. The basic case needs one glTF mesh named after each part. The assembler reads named meshes directly, so apply authoring transforms to their vertices. Use indexed triangles, tightly packed float32 positions, normals and UVs, uint32 indices, named metallic-roughness materials and embedded JPEG or PNG images. Preserve the primitive order for existing live material channels. Keep local labels unique. The kitchen scale's LCD uses a named variant in the same source as its standard face. The charger base, crib base and shower riser have explicit empty visual bindings.

Use [portable objects](portable-objects.md) for additional placements. The current release includes 75 opening layouts for the 120 requests. A new rigid prop can use a supported room, resident and robot combination. A new room structure, skin topology or robot needs new layout bindings. Editing mesh bytes alone cannot change a collision surface, add a new control port or relocate a built-in lamp. Update the corresponding ownership data and test the affected openings.

## Check the installed pack

```bash
python tools/check_visual_assets.py --release assets
./ra verify
```

For local iteration use a development copy and the disposable build option described in [Lumen setup](lumen.md). A shared benchmark release must pass the pinned manifest checks. The [native builder](../tools/lumen_library.py) groups compatible meshes across rooms and imports only changes. The matching engine build produces the runtime library locally. Never distribute engine binaries or generated packages as part of this source pack.

## Prepare a new asset revision

Work on a copy. The installed pack stays pinned to the checkout for existing recordings. Start with a new output directory.

```bash
mkdir -p out/authoring
cp -a assets out/authoring/assets
```

Edit the [object files](portable-objects.md) and update their sources, credits and any affected [layout bindings](editing-scenes.md). Record each reviewed change in `out/authoring/changes.json`. Paths start inside the copied assets directory. For example, if you edit the kitchen scale's object description and its existing credits still apply, use

```json
{"objects/kitchen_scale_dial/object.json": {}}
```

An empty object retains the file's credits. For a new file, give its `licence` and `attribution`. For a removal, use `null`. To move unchanged content, list the removal and give the new name a value such as `{"from": "previous/path.glb"}`. Leave the generated object index and manifest out of the list.

Preview the new digest, then write the verified manifest and index. The version below is a local example.

```bash
.venv/bin/python -m tools.stage_assets out/authoring/assets local.1 out/authoring/changes.json
.venv/bin/python -m tools.stage_assets out/authoring/assets local.1 out/authoring/changes.json --apply
.venv/bin/python tools/check_visual_assets.py --release out/authoring/assets
.venv/bin/python tools/pack_assets.py out/authoring/assets out/authoring/shards
```

The tool checks file membership and credits. It cannot assess the geometry or decide whether a licence permits redistribution. Check the edited object in its room and in the apartment, review the credits, and run the physics checks below. For a public release, publish the validated shards and pin the dataset commit in the checkout's [descriptor](../roboaide/data/asset_release.json). Test a clean installation from that revision.

## What still comes from upstream

Robot models and policy files come from [the robot source list](../roboaide/robots/sources.json). The official core and RM build inputs have their own pins. Unreal is installed separately by the user. The source pack includes the credits for the converted robot display meshes and original artwork.

## Rebuild the distribution locally

Use the checkout's pinned Python dependencies. The following command reads the installed manifest and writes to a new directory. It checks every file and its credits, omits host metadata and produces deterministic tar.zst shards and a local `release.json`. Verify the list of digests against the checkout before using the shards as an offline mirror. The public download URL is pinned separately in the checkout.

```bash
.venv/bin/python tools/pack_assets.py assets out/source-shards
.venv/bin/python - <<'PYTHON'
import json
from pathlib import Path
published = json.loads(Path("roboaide/data/asset_release.json").read_bytes())
local = json.loads(Path("out/source-shards/release.json").read_bytes())
assert all(local[k] == published[k] for k in ("version", "manifest_sha256", "shards"))
PYTHON
```

## Verify physics after an asset change

After `./ra setup`, compare RM and official MuJoCo on the same host. The default checks S02-02. The second command covers the primary assigned opening and robot for every request. Lower `--jobs` if memory is limited. Each worker runs one simulator at a time. No GPU, editor, model login or network access is needed for these checks.

```bash
.venv/bin/python tools/verify_physics.py
mkdir -p out
.venv/bin/python tools/verify_physics.py --tasks all --jobs 4 > out/physics.jsonl
.venv/bin/python tools/verify_physics.py --move --tasks all --jobs 4 > out/moving.jsonl
```

For each task the probe compares selected model arrays, checks for unstable states and solver warnings, hashes the state at steps 0, 100, 1000, 2000 and 3000, and compares the complete Motion recording. A difference stops the check with a nonzero exit code. Keep the JSON lines alongside your Git revision to compare future runs on the same machine. Exact hashes can depend on the CPU, compiler and libraries.

The optional `--move` trial commands a half-second base movement, then waits 0.8 and 1.3 simulated seconds. It checks the opening and each action boundary, including sleep counters, contacts, forces and sensors. The physical step count includes the robot's own settling time. Each engine's `ms_per_step` measures the simulation loop including devices and Motion recording, excluding startup, rendering and model inference. Use identical CPU allocations, thread counts and background loads for speed comparisons. Lower `--jobs` to reduce contention.

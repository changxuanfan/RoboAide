# Standard source assets

[Pack 2027-01-03](https://huggingface.co/datasets/fanchangxuan/robocare-assets/tree/2027-01-03/__releases__/2027-01-03) contains 1,796 object directories in 28 verified archives. Keep 12 GiB free during extraction. Allow separate space for the simulator, Unreal and derived native assets. The full scene pack includes **noncommercial material**. See [NOTICE](../NOTICE) and the installed `licences.json`, `sources.json` and `credits/`.

GitHub and Hugging Face use the same calendar tag, `2027-01-03`. The Python distributions use `2027.1.3.post2` for the updated Python worker limits. Record the source commit and asset manifest digest with each batch.

## Install the matching pack

Run [setup](install.md) to install the simulator and pinned scene pack together. In an existing simulator environment, install only the pack with

```bash
python -m robocare.harness fetch --assets-only
python -m robocare.harness fetch --assets-only --check
python -m robocare.physics.asset_index check
```

A nonempty mismatched directory is left intact. Keep it with the original checkout for older recordings. Use a fresh checkout or specify `--assets-dir` for staging. The simulator expects `assets/` under the checkout root.

## Build offline

Copy all 28 shards named in [the release descriptor](../robocare/data/asset_release.json) into one directory. For a new installation, run `./robocare.sh setup --assets-from /path/to/shards`. This supplies the scene pack only. For a machine without network access, also follow the [offline installation guide](install.md#reinstall-without-network-access). In an existing simulator environment run

```bash
python -m robocare.harness fetch --assets-only --assets-from /path/to/shards
```

The fetcher checks archive sizes, hashes and member counts, the manifest digest and each extracted file before installing the staged directory. Keep the pinned descriptor in source control. When copying the pack, include the [Noto Sans SC](licenses/noto_sans_sc.txt) and [DSEG](licenses/dseg.txt) licences alongside the archives. The object index verifies the files grouped under each object, including visual bindings.

## Release contents

The 120 connected openings use 73 distinct layouts. The 90 optional standalone room starts bring the combined total to 123 layouts. The pack includes editable meshes, textures, collision geometry, visual bindings, source credits and licences. A full `./robocare.sh setup` prepares the connected library. Run `./robocare.sh prepare-lumen --tasks all --native --single-room` to add standalone rooms.

## Visual asset ownership

| File | Contents |
| --- | --- |
| `objects/<id>/object.json` | Physical frames, joints, roles, behavior configuration and target names |
| `objects/<id>/collision.npz` | Convex contacts in the physical frames |
| `objects/<id>/mesh.glb` | Named meshes in local metres with glTF Y up and embedded PBR textures |
| `objects/<id>/visual.json` | Optional child meshes, placement matrices, joint selectors and device material slots |
| `visual/` | Shared room, robot, resident and environment meshes, opening bindings and display images |

Use the matching pack for the recorded scene revision.

## Check the installed pack

```bash
python tools/check_visual_assets.py --release assets
./robocare.sh verify
```

For local iteration use a development copy and the disposable build option described in [Lumen setup](lumen.md). A shared benchmark release must pass the pinned manifest checks. The [native builder](../tools/lumen_library.py) groups compatible meshes across rooms and imports only changes. The matching engine build produces the runtime library locally. Never distribute engine binaries or generated packages as part of this source pack.

## What still comes from upstream

Robot models and policy files come from [the robot source list](../robocare/robots/sources.json). The official core and RM build inputs have their own pins. Unreal is installed separately by the user. The source pack includes the credits for the converted robot display meshes and original artwork.

## Verify physics after an asset change

After `./robocare.sh setup`, compare RM and official MuJoCo on the same host. The default checks S02-02. The second command covers the primary assigned opening and robot for every request. Lower `--jobs` if memory is limited. Each worker runs one simulator at a time. No GPU, editor, model login or network access is needed for these checks.

```bash
.runtime/venv/bin/python tools/verify_physics.py
mkdir -p out
.runtime/venv/bin/python tools/verify_physics.py --tasks all --jobs 4 > out/physics.jsonl
.runtime/venv/bin/python tools/verify_physics.py --move --tasks all --jobs 4 > out/moving.jsonl
```

For each task the probe compares selected model arrays, checks for unstable states and solver warnings, hashes the state at steps 0, 100, 1000, 2000 and 3000, and compares the complete Motion recording. A difference stops the check with a nonzero exit code. Keep the JSON lines alongside your Git revision to compare future runs on the same machine. Exact hashes can depend on the CPU, compiler and libraries.

The optional `--move` trial commands a half-second base movement, then waits 0.8 and 1.3 simulated seconds. It checks the opening and each action boundary, including sleep counters, contacts, forces and sensors. The physical step count includes the robot's own settling time. Each engine's `ms_per_step` measures the simulation loop including devices and Motion recording, excluding startup, rendering and model inference. Use identical CPU allocations, thread counts and background loads for speed comparisons. Lower `--jobs` to reduce contention.

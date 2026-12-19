# Rebuild the scene pack

**Reading requests or checking the catalog?** Those [development checks](install.md) need no scene files. Use this guide to reconstruct the house that goes with the 240-task source. The application version is `0.3.1`; look for the **data** version `0.3.1+data82` in [asset_release.json](../roboaide/data/asset_release.json).

The installer combines five [original archives](https://huggingface.co/datasets/fanchangxuan/roboaide-assets/tree/464d9bbdd3587b9970c3caa4707617bc70e03249) with five smaller update archives and their metadata. Both sets are required. You do not need an existing installation, the files used to author the objects or an earlier checkout. Neither set works alone. Do not unzip the updates by hand: the entries are named by content hash, not destination path.

The combined scene pack includes **noncommercial material**. Read [NOTICE](../NOTICE) and retain the file and object credits in `manifest.json` and `licences.json`. The code license does not cover the scene pack, robot weights or media.

## Visual asset ownership

Maintain one versioned source pack. Object geometry, textures and authored materials belong there. Blender source files in the current pack still need an authoring host for conversion. The deployed Unreal library is generated output. Editing a generated mesh in place will invalidate its receipt. Legacy Cycles uses the source look and does not read back Unreal edits.

After publishing an updated source pack, use the matching checkout, run `./ra prepare-lumen --tasks all --native` into a fresh directory for the new release, and replace the installed library after validation. To update a layout within a release, rebuild the affected selection into the existing library. The builder reuses matching meshes. Keep the same library for Lumen and experimental path tracing.

New exports carry `source.json` with the asset pack version and manifest SHA-256. The suite checks source bytes when exporting and before using published inputs for run, resume or render. A runtime-only install can omit Blender files. Older exports lack the marker and still require a matching opening fingerprint. The native loader also verifies engine identity and file receipts. Keep the original checkout and inputs for older recordings. Colors and shader behavior can differ across renderers even when source identity matches.

## Build from public downloads

Use a fresh checkout on Linux with glibc and Python 3.11 or newer. Reserve **12 GiB of free space** for the downloads, staging and finished pack. The downloads total about 4.83 GB. The installer needs `zstandard`, but no GPU, model account, Blender or MuJoCo. Start at the repository root with **no `assets/` directory**, not even an empty one.

```bash
python3 -m venv .venv-assets
. .venv-assets/bin/activate
python -m pip install zstandard==0.26.0
python -IB roboaide/harness/asset_delta.py --out assets
```

The [installer](../roboaide/harness/asset_delta.py) reads `composite.base_revision` and `composite.revision` from the descriptor. It downloads from those fixed Hugging Face revisions into `.cache/assets/0.3.1+data82/` beside `assets/`, checks the input archives, reconstructs the files in a temporary directory and verifies each payload before publishing the new directory. No `git lfs` checkout of the data repository is needed. If the update revision is missing, use a matching released checkout or a verified [local mirror](#build-offline). Do not point the installer at the latest branch by hand.

Expect **11,026 payloads** (5,427,865,406 bytes) plus `manifest.json`: 10,112 unchanged files, 912 new or updated files, and two indexes. The manifest digest is a convenient check that you got the intended inventory:

```bash
printf '%s  assets/manifest.json\n' '480d418b894fe8d8082661111a60d9712bee3a020bfb0321bc6e2430a99e98f5' | sha256sum -c -
```

That last command checks only the manifest. The offline rebuild of this release checked all 11,067 original archive members and all 11,026 installed payloads. It did not run a robot.

## Build offline

This is an **alternative** to the download step. Use the same installer environment, with `zstandard` already installed. Bring the five original `.tar.zst` files and the complete `__releases__/data82/` directory to the machine. A copy of the verified download cache has the right layout. Keep the `base/` metadata and `delta/` ZIP files inside the update directory.

```text
mirror/
  library.tar.zst
  objects.tar.zst
  prints.tar.zst
  resident.tar.zst
  wear.tar.zst
  __releases__/data82/
    base/
    delta/
    PATCH.json
    SHA256SUMS
    ...
```

With `mirror/` in the checkout root, run the following once. A directory of unpacked objects is not a mirror.

```bash
(cd mirror/__releases__/data82 && sha256sum -c SHA256SUMS)
python -IB roboaide/harness/asset_delta.py --assets-from "$PWD/mirror" --out assets
```

## Check the installed pack

In the [application environment](running.md#before-simulating-a-room), use the harness to recheck the complete installed pack without downloading anything:

```bash
python -m roboaide.harness fetch --assets-only --check
```

Look for `11026 of 11026 files match` and read the [crib mobile check](crib-mobile.md) too. `INCOMPATIBLE` means the structure differs. `unavailable` means it could not be checked. In either case, stop before building a room, even if the file counts agree. Do not mix tables or edit the manifest to make mismatched inputs pass. If you chose a different output path, append `--assets-dir` and that path to the check. This selects the check destination, not the simulator’s runtime directory.

In a full application environment, `python -m roboaide.harness fetch --assets-only` can also install the pack into a new destination. Choose one installation method. Do not run a second installer over an existing directory.

## What still comes from upstream

The scene pack is separate from the [robot inputs](../roboaide/robots/sources.json). The simulator uses model files from MuJoCo Menagerie and a G1 walking controller from NVIDIA GR00T Whole-Body Control. These vendor files and their licenses are not replaced by the scene update. A full `fetch` without `--assets-only` can contact the upstream repositories and checks for a separate code execution environment. The [workshop pack example](../workshop/README.md) uses invented inputs. Neither that example nor a successful file check establishes robot performance.

[Install and verify](install.md) · [Development checks](running.md) · [Back to RoboAide](../README.md)

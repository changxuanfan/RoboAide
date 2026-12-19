# Install and verify RoboAide

Use the **240-task checkout** for the request catalog, kitchen physics check and scene installer. Use the [earlier simulator](#earlier-simulator) in a separate directory for its 20 original tasks. The commands below use a Linux shell. Start each section at the repository root unless noted otherwise.

| Goal | What you need | What you learn |
| --- | --- | --- |
| Read a request | Python 3.11 or newer | What the resident asks for and which robot is assigned |
| Validate the request files | Python and PyYAML | Whether the public YAML files match the expected structure and index |
| [Step the kitchen shell](shell-smoke.md) | Linux x86-64, Python 3.13 and the small physics environment | Whether the unfurnished kitchen floor supports a falling test sphere |
| [Build the scene pack](assets.md) | Linux with glibc, Python 3.11+, `zstandard` and 12 GiB free | Whether all 11,026 payloads can be reconstructed and verified |
| Build an earlier room | Earlier checkout, Python 3.13, simulator dependencies and matching assets | Whether that earlier room builds on your machine |

## Install the full simulator

Start from a fresh Git checkout in a path without whitespace. Use a regular user account on Linux x86-64 with AVX, glibc, Landlock, seccomp and Python 3 with venv. Setup installs [uv](https://docs.astral.sh/uv/) in a local bootstrap environment if needed. For an Ubuntu 24.04 host, install the system prerequisites once.

```bash
sudo apt-get update
sudo apt-get install -y build-essential clang-20 libc++-20-dev libc++abi-20-dev libunwind-20-dev curl git patch ca-certificates python3 python3-venv libseccomp2 libgl1 libegl1 libx11-6 libxrender1 libxi6 libxkbcommon0 libsm6 libxfixes3 libxxf86vm1 libxrandr2
```

Allow about 45 GiB of free space during installation, including package caches and space on the filesystem containing `/var/tmp`. Use a host with enough RAM for C++ compilation and the furnished home. Reduce the number of compiler jobs with `JOBS=1` if necessary. Read [NOTICE](../NOTICE) before downloading. Some scene content is restricted to noncommercial use. The robot files have separate terms.

```bash
git clone https://github.com/changxuanfan/RoboAide.git
cd RoboAide
./ra setup
source .venv/bin/activate
python -m roboaide.harness.offline record D02-01 --script examples/turn.json --runs runs --run-id kitchen --threads 4
python -m roboaide.harness review runs/kitchen
python tools/motion_preview.py runs/kitchen head-view --renderer cycles --mp4 --limit 3
```

The example turns TIAGo's head, waits and finishes. Use a new run ID and output path if repeating it. Expect `terminated` to be `done`, 20 Hz motion and a short `head-view/review.mp4`. Omit `--limit 3` in a fresh output directory for the full video. The first occupied scene builds an Anny cache (about 1 GiB) under `~/.cache/anny`. CPU rendering may take a while. This exercise needs no GPU, model login or API key. To run a live model, see [the Codex quickstart](codex.md).

For a runtime machine using [published Lumen inputs](lumen.md#run-without-blender-on-the-ue-machine), run `./ra setup --lumen-only` on the new checkout. This skips bpy and omits Blender source files from the new asset installation. The upstream archive download size is unchanged. If a native library is already installed in `out/lumen-library`, setup selects Lumen-only automatically. Otherwise the full setup supports converting the public source pack. Use `./ra setup --with-blender` on a fresh checkout for authoring and legacy Cycles. Setup leaves existing installations intact.

### What setup does

| Location | Contents |
| --- | --- |
| `.python/`, `.venv/` | Checkout-local CPython 3.13.18, locked simulator, rendering, MP4 and test packages |
| `.rm/`, `roboaide/physics/_accelerated*.so` | RM core built from pinned and verified sources, its wheel and the native device scheduler |
| `assets/`, `third_party/` | Verified [scene pack and robot inputs](assets.md) from Hugging Face and upstream Git repositories |
| `/var/tmp/pyenv-<lock hash>/` | Separate read-only Python environment for agent code, pinned by the [agent lock](../roboaide/harness/run_code/requirements.lock) |

The installer uses the [Clang 20 wrapper](../accelerators/rm/clang++.sh) to link the tested libc++ runtime. Changing the C++ library can change the initial poses even if the collision tests pass. Keep the wrapper when building manually.

Setup never launches a model. Run it once per fresh checkout, from the project root. The agent environment must be owned by your account. The final check runs a fixed arithmetic expression in the offline Python worker. It uses the checkout directly. No editable installation or global Python package is needed. Use `--engine official` on the recording command to select stock MuJoCo. Start a new process to switch engines.

- To resume an interrupted download, repeat `bash tools/setup.sh`. Verified archives are reused. Investigate checksum failures before replacing a file. Existing scenes are checked in place.
- Run `bash tools/setup.sh --check` to check the installation without fetching data. Run `bash tools/verify.sh` for the test suites, collision comparisons and two local recordings with matching motion. No GPU or model calls are needed.
- After verification, the downloaded archives under `.cache/assets/` and `.cache/rm/` and compiler output under `build/` are optional. Retain the exact source, assets, robot inputs and compiled binaries for [playback and recovery](recordings.md). Do not move an installed virtual environment. Use a fresh checkout for an engine update.
- For manual setup or a mirror, see [scene installation](assets.md), [building RM](../accelerators/README.md) and [development checks](running.md).

## Read a request

No installation is needed for this step. Run the commands in the directory containing `roboaide/` and `benchmark/`.

```bash
python3 -m roboaide.catalog --check
python3 -m roboaide.catalog --show D02-10
```

Expect **240 requests**, split into 180 single-room and 60 cross-room tasks, with 80 assignments per robot. The second command prints a kitchen request. See [the room guide](benchmark.md#room-guide) for other IDs. To install just the catalog outside this checkout, see [the standalone catalog guide](quickstart.md).

## Validate the request files

Use a fresh virtual environment. The small requirements file installs PyYAML, not the physics engine or renderer. Installation needs access to the package or a local package mirror. After that, the checks run offline. On a machine without `python3.13`, use your Python 3.12 interpreter for these source checks.

```bash
python3.13 -m venv .venv-checks
. .venv-checks/bin/activate
python -m pip install -r requirements-public.txt
python -m pip check
python -m roboaide.harness validate services --public
```

Expect one `PASS` line per request. This checks public files, not the position of the robot or the state of the room. If the catalog reports a checksum mismatch, start from a clean copy of the same revision rather than mixing files from two revisions.

## Try physics or prepare a scene

For a first physics check, follow the [kitchen example](shell-smoke.md) in a fresh environment. It uses the room geometry already in this checkout. You do **not** need the scene pack to run it.

To prepare furnished rooms, [reconstruct the scene pack](assets.md) from the base archives and update. The installer can download both from fixed revisions or use a local mirror. Do not reuse an old `assets/` folder. The [simulation prerequisites](running.md#before-simulating-a-room) explain which files still come from other sources.

## Earlier simulator

The [20-task revision](https://github.com/changxuanfan/RoboAide/tree/9afd6de59ea880ef1a0f519d026ebda5a55991d8) uses the [0.3.0 scene pack](https://huggingface.co/datasets/fanchangxuan/roboaide-assets/tree/v0.3.0). These are historical examples, not a way to score the 240 tasks. Start in a **new terminal and an empty directory**, with Git and Python 3.13. The Python dependencies include Blender and can take time to download. The first example does not download any scene or call a model.

```bash
git clone https://github.com/changxuanfan/RoboAide.git RoboAide-20
cd RoboAide-20
git checkout --detach 9afd6de59ea880ef1a0f519d026ebda5a55991d8
python3.13 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m pip install -e '.[render,dev]' -c requirements-lock.txt
python -m pip check
python -m roboaide.harness describe benchmark/s01/tasks/fetch-cup-right-hand
python -m roboaide.harness synthetic benchmark/s01/tasks/fetch-cup-right-hand
```

Look for seven matching cup examples. To build the earlier room, continue in **that checkout** with `uv` available. Allow about 6 GB for the separate code environment, a 4.5 GB pack download, space for the unpacked files and additional robot models. Standard rendering uses an NVIDIA GPU. Read the earlier [asset notes](https://github.com/changxuanfan/RoboAide/blob/9afd6de59ea880ef1a0f519d026ebda5a55991d8/docs/assets.md) before downloading.

```bash
python roboaide/harness/run_code/env.py build
python -m roboaide.harness fetch
python -m roboaide.harness fetch --check
python -m roboaide.harness validate --deep benchmark/s01/tasks/fetch-cup-right-hand
```

Use the original robot downloads, not a reduced mirror assembled from the old file list. The old list omits four referenced robot inputs. A successful file check does not guarantee that every model loads. The last command attempts to build and validate the earlier scene. It does not run an agent. Live model runs are separate and may incur charges.

[Task guide](benchmark.md) · [Back to RoboAide](../README.md)

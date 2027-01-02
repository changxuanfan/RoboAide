# Install and verify RoboCare

For the 120 tasks, start at the repository root on Linux. You can [read a request](#read-a-request) with Python alone or [try the kitchen shell](shell-smoke.md) before installing the simulator.

## Install the full simulator

Use a regular account on Linux x86-64 with AVX, glibc, Landlock and seccomp. Choose a fresh checkout on a local disk with no whitespace in its path. Read [NOTICE](../NOTICE) before downloading. Some scenes include noncommercial material. The robot models have separate terms.

On Ubuntu 24.04 with a working NVIDIA Vulkan driver, run the following command from the checkout root to install the [system packages](../tools/requirements/ubuntu-24.04.txt) and the simulator. Only the package manager runs through `sudo`. Skip `--install-system` when your administrator has installed the prerequisites. The installer leaves GPU drivers and model clients under your control.

```bash
./robocare.sh setup --install-system
```

On a prepared machine, use `./robocare.sh setup`. To install the packages separately, an administrator can run `sudo apt-get update` followed by `sudo apt-get install -y -- $(cat tools/requirements/ubuntu-24.04.txt)`.

Allow about 45 GiB of free space for the simulator and its package caches, including space on the filesystem containing `/var/tmp`. Budget additional space for the editor, generated scenes, shaders and recordings. For a full source build a conservative starting budget is 250 GiB of free space. Use [an existing editor or a local ZIP](#enable-cameras-and-video) to skip engine compilation.

Setup installs the pinned Python environment, builds RM, prepares the offline Python worker, downloads the [28 verified shards](../robocare/data/asset_release.json) and checks the robot sources. It overlaps independent jobs. It builds the camera bridge and the distinct opening layouts for all 120 tasks, then exercises three mounted cameras on each robot type. It makes no model requests.

- For physics, tests or catalog work without Unreal, run `./robocare.sh setup --minimal`. Later, run `./robocare.sh setup` to add cameras.
- If the pinned scene release is unavailable, use `./robocare.sh setup --assets-from FOLDER_OR_URL` with a matching copy of all 28 shards. Add `--minimal` for physics only. Rerun the command after an interruption. Setup can resume partial HTTP downloads if the source supports ranges. It checks each completed archive before extraction.
- The installer obtains [uv](https://docs.astral.sh/uv/) 0.13.7 if necessary. Set `JOBS=1` for a low-memory RM build. The default sizes builds from available memory and CPUs.
- Keep `out/lumen-library` and `.cache/unreal` in the checkout. Keep shader data in `.cache/shaders/`. Setup reuses compatible local data. After changing the editor, driver or GPU allocation, rerun setup. Use a clean checkout for a new source release.
- Each episode still builds the physics world, launches its editor and checks live cameras before the first agent handoff. Warmup moves shared compilation out of that path. Individual scene loading and first use of new shader permutations can still take time.
- For the optional standalone rooms, also run `./robocare.sh prepare-lumen --single-room --tasks all --native --jobs auto` to build a separate library in `out/lumen-rooms`.

Save the plan and Git revision with your results. For a source ZIP, keep the archive and its checksum.

After updating a checkout, run setup again with the original installation options. Robot source changes can invalidate the offline descriptions even when the editor and shader caches remain valid. Use `./robocare.sh setup --check` to verify the installed files without rebuilding. Start a new batch after a release change. Resume older runs with their original checkout and scene pack.

`./robocare.sh verify` runs the test suites and collision checks, then compares the recorded motion of a kitchen turn under RM and official MuJoCo. Use `./robocare.sh verify --release` to add visual asset validation, stress tests, grasp checks for all three robots and targeted drop tests under both engines. These commands make no model calls. For the full opening comparison run `.runtime/venv/bin/python tools/verify_physics.py --tasks all --move --jobs 2`. Choose the worker count to fit available memory. Measure [on-demand camera latency](lumen.md#measure-one-camera-request) separately on the target GPU.

Use `./robocare.sh plan` to inspect the 120 assignments without starting an evaluation. To save a short scripted recording without a model, run

```bash
source .runtime/venv/bin/activate
python -m robocare.harness.offline record S02-02 --script tests/fixtures/turn.json --runs runs --run-id kitchen --threads 4
python -m robocare.harness review runs/kitchen
```

The script turns TIAGo's head, waits and finishes. Expect `terminated` to be `done` and Motion at 20 Hz. Give each run a new ID. Add `--engine official` to the recording command to use stock MuJoCo. Start a new process to switch engines.

### Enable cameras and video

Use an NVIDIA GPU with a working Vulkan SM6 driver. Even offscreen, Unreal loads desktop and audio libraries. The Ubuntu package list above includes them. Choose one editor source.

| Editor | Command |
|---|---|
| Auto-detect, otherwise build pinned source | `./robocare.sh setup` |
| Reuse an installation that contains `Engine/` | `./robocare.sh setup --ue-dir /opt/UE_5.9` |
| Extract an [official Linux editor ZIP](https://dev.epicgames.com/documentation/en-us/unreal-engine/linux-development-quickstart-for-unreal-engine) | `./robocare.sh setup --ue-zip ~/Downloads/LinuxEditor.zip` |

An explicit option takes precedence over `UE_EDITOR`, which points to the executable `Engine/Binaries/Linux/UnrealEditor`. Auto-detection then checks the previously configured editor, the local installation and `UnrealEditor` on `PATH`. An invalid explicit path fails without falling back to a download.

If no editor is available, setup asks you to review and accept [Epic's EULA](https://www.unrealengine.com/eula) before downloading [Unreal Engine 5.9.0](https://github.com/UnrealEngine/UnrealEngine/tree/3eff67728f3af055923319b71972e86b39cc77bd). For unattended builds, pass `--accept-ue-eula` only if you accept the terms. The installer checks the pinned commit and uses Epic's Linux dependencies, bundled SDK and build tools. `JOBS` limits build parallelism. Rerun setup after an interruption to resume a local source build. `UV_OFFLINE=1` requires an installed editor or local ZIP for camera setup.

Both managed installation paths place the editor under `.runtime/unreal/5.9.0/`. Keep the original ZIP outside version control. Repeating the same ZIP reuses the extracted files. A different archive or source build will not overwrite an existing installation. Use a fresh checkout to switch local builds, or select an external editor with `--ue-dir`. The camera module is built against your editor and checked against its build ID. Record the exact editor build with your experiment.

### Reuse an editor or change machines

The initial source build compiles the entire editor. A compatible installation or Linux editor ZIP skips that compilation. All three paths still build the camera module and prepare scenes and shaders on first use. Subsequent runs reuse the verified installation. Run `./robocare.sh setup --check` to check it without reinstalling.

Native scenes depend on Unreal's build ID. Two installations of 5.9 can have different IDs. Stop any active jobs before switching editors. Run `./robocare.sh setup --ue-dir /path/to/editor` to select the new build. Setup saves the previous default libraries under `out/.lumen-builds/` and restores a matching copy when available. On a cache miss it generates the connected home locally. If you also need standalone rooms, repeat the optional room preparation step. The 28 source archives do not change.

This switch applies to `out/lumen-library/` and `out/lumen-rooms/` only. Keep custom libraries with their original editor. A check or an evaluation never switches the active library. On a new machine, start with a clean checkout and let setup populate the local caches.

See [Lumen setup](lumen.md#local-setup) for device selection and nonstandard library paths. Setup finds a previously configured editor in `.cache/unreal`. To add video after a minimal installation, run `./robocare.sh setup` and use the kitchen recording above.

```bash
.runtime/venv/bin/python tools/motion_preview.py runs/kitchen head-view --mp4 --limit 3 --lumen-assets out/lumen-library
```

The bridge build uses the editor's binaries. The installer checks the source and editor build ID. Repeat `setup-lumen` after changing the editor or bridge. See [running the benchmark](running.md) to log in to Codex, prepare more openings and run live tasks. Live runs can incur charges.

### Inspect a machine

Run `./robocare.sh doctor` after setup in the environment that will launch Unreal. It reports the process CPU allowance, hybrid CPU groups when available, host RAM, free checkout space, sandbox prerequisites and visible Vulkan adapters. A null adapter means discovery failed. The RTX name check reports a request for hardware tracing. Verify the active renderer on the target machine. Use `./robocare.sh setup --check` to exercise the actual worker.

Automatic placement uses at most one worker per visible GPU. For sharing, check the [free VRAM estimates](running.md) and test peak usage while starting all workers. The desktop and other processes can reduce the available memory.

### What setup installs

| Location | Contents |
| --- | --- |
| `.runtime/python/`, `.runtime/venv/` | CPython 3.13.18, the [simulator lock](../tools/requirements/lock.txt), CPU PyTorch for resident geometry, test and video tools |
| `.runtime/mujoco/`, `robocare/physics/_accelerated*.so` | RM core, wheel and native device scheduler |
| `.cache/resident-rest.npz` | Local Anny topology and rest coordinates for the four standard household profiles, about 6.5 MiB |
| `assets/`, `third_party/` | Verified [scene pack and robot inputs](assets.md) |
| `/var/tmp/pyenv-<account and lock digest>/` | Read-only agent environment owned by your account, with its own [offline CPU lock](../robocare/harness/run_code/requirements.lock) |
| `/var/tmp/robot-<digest>/` | Per-account standalone robot descriptions and meshes. Only the assigned robot is readable from Agent Python. |
| `.runtime/unreal/5.9.0/` | Managed source or ZIP installation when no external editor is used |
| `.cache/unreal/` | Camera project and links to the selected editor |
| `.cache/shaders/`, `.cache/lumen/`, `out/lumen-library/` | Local derived data, prepared assets and shared native scene library |
| `.cache/uv/`, `.cache/pip/`, `.cache/assets/`, `.cache/rm/` | Package and build downloads |

Agent environment builds use a per-directory lock. An existing environment with the earlier lock-only name can be reused by its owner. New directories separate accounts without embedding login names. Fresh RM builds write the link mode to `.runtime/mujoco/link-mode`. Keep this value with your build details.

The [Clang 20 wrapper](../accelerators/rm/clang++.sh) links the tested libc++ runtime. A different C++ library can change initial poses even when collision tests pass. The installer removes temporary build paths from RM's native fingerprint. Keep the exact sources, installed assets and binaries with important [recordings](recordings.md). Compiler versions and platforms can still affect that fingerprint.

Setup computes resident geometry locally and removes Anny's temporary build files. Keep `resident-rest.npz` private to the installation. Omit it when transferring a checkout or preparing a release. A run verifies the arrays before use. Custom profiles, a custom `ANNY_ROOT_DIR`, or missing or incompatible arrays use the original Anny process. Clothing, pose and contact geometry still follow the individual opening. Repeat `./robocare.sh setup` to refresh the local arrays.

- Use `./robocare.sh setup --check` to verify the installation without downloading data. Run `./robocare.sh verify` for the full engine checks.
- Investigate checksum failures before replacing a file. A nonempty mismatched asset or robot directory is left intact. Use a fresh checkout for an engine or release change. Do not move a virtual environment.
- After verification, `.cache/assets/`, `.cache/rm/` and `build/` are optional unless you plan to reinstall offline. See [building RM](../accelerators/README.md) for manual builds.

### Upgrade or reproduce a run

Keep the old installation intact. Clone into a new directory and check out the desired Git commit **before** running `./robocare.sh setup`. Use the [asset descriptor](../robocare/data/asset_release.json) from that commit. Setup leaves nonempty mismatched directories in place. A partial robot mirror may be missing files such as the GR00T `LICENSE`. Rebuild the [Unreal library](lumen.md#shared-native-library) for the new pack before using cameras.

For replay, keep the original source, robot inputs, asset pack, both Python locks, `.runtime/mujoco/` and the matching `robocare/physics/_accelerated*.so`. A rebuild can produce a different binary fingerprint even with the same MuJoCo and Clang version numbers. The recording's runtime check rejects mismatched bindings, plugins and device dispatch. To record the installation details locally after setup, run

```bash
git rev-parse HEAD
sha256sum tools/requirements/lock.txt robocare/harness/run_code/requirements.lock robocare/data/asset_release.json
sha256sum -c --quiet .runtime/mujoco/build.sha256
./robocare.sh setup --check
```

The last command prints both runtime fingerprints. Compare the selected one with `runtime` in the [recording manifest](recordings.md). Keep installation logs local if they contain machine paths. When building wheels, follow the [version and checksum checks](running.md#build-reproducible-wheels).

### Reinstall without network access

Prepare the following files on a connected Linux x86-64 host after `./robocare.sh setup`. Keep simulator and agent wheels separate. Only the simulator needs CPU PyTorch. Use a dedicated local directory on a filesystem with enough free space.

```bash
mirror="$PWD/../robocare-mirror"
mkdir -p "$mirror"/{simulator,worker,python/20261026}
.runtime/venv/bin/python -m pip download --only-binary=:all: --require-hashes --no-deps \
    --find-links https://download.pytorch.org/whl/cpu/torch/ \
    -d "$mirror/simulator" -r tools/requirements/lock.txt
.runtime/venv/bin/python -m pip download --only-binary=:all: --require-hashes --no-deps \
    -d "$mirror/worker" -r robocare/harness/run_code/requirements.lock
archive=cpython-3.13.18+20261026-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz
curl --fail --location --proto '=https' --retry 3 --retry-all-errors \
    "https://github.com/astral-sh/python-build-standalone/releases/download/20261026/${archive/+/%2B}" \
    -o "$mirror/python/20261026/$archive"
```

On the offline host use the same Git revision, system prerequisites and uv 0.13.7. Transfer the mirror next to the checkout. Copy `third_party/`, `.cache/rm/` and `.cache/assets/` into their matching checkout paths. If setup bootstrapped uv, you can also copy `.cache/bootstrap/bin/uv` to the matching path. Preserve licence files and executable permissions. Include the checkout’s `docs/licenses/` directory with copies of the pack for the [font notices](../NOTICE). Existing asset shards must match the [release descriptor](../robocare/data/asset_release.json).

```bash
mirror="$(cd ../robocare-mirror && pwd)"
UV_OFFLINE=1 UV_NO_INDEX=1 UV_PYTHON_INSTALL_MIRROR="file://$mirror/python" \
    WHEELHOUSE="$mirror/simulator" UV_FIND_LINKS="$mirror/worker" ./robocare.sh setup --minimal
./robocare.sh setup --check
```

This prepares the simulator. Live Codex access and Unreal installation are separate.

## Read a request

Use Python 3.11 or newer. No package installation is needed. Run the commands in the directory containing `robocare/` and `benchmark/`.

```bash
./robocare.sh catalog --check
./robocare.sh catalog --show S02-10
```

Expect **120 requests**, split into 90 single-room and 30 cross-room tasks, with 40 assignments per robot. The second command prints a kitchen request. See [the room guide](benchmark.md#room-guide) for other IDs. To install just the catalog outside this checkout, see [the standalone catalog guide](quickstart.md).

## Validate the request files

Use a fresh virtual environment. The small requirements file installs PyYAML, not the physics engine or renderer. Installation needs access to the package or a local package mirror. After that, the checks run offline. On a machine without `python3.13`, use your Python 3.12 interpreter for these source checks.

```bash
python3.13 -m venv .venv-checks
. .venv-checks/bin/activate
python -m pip install -r tools/requirements/public.txt
python -m pip check
python -m robocare.harness validate services --public
```

Expect one `PASS` line per request. This checks public files, not the position of the robot or the state of the room. If the catalog reports a checksum mismatch, start from a clean copy of the same revision rather than mixing files from two revisions.

## Try physics or prepare a scene

For a first physics check, follow the [kitchen example](shell-smoke.md) in a fresh environment. It uses the room geometry already in this checkout. You do **not** need the scene pack to run it.

To prepare furnished rooms, [install the matching standard assets](assets.md). Use a separate checkout for earlier releases.

[Task guide](benchmark.md) · [Back to RoboCare](../README.md)

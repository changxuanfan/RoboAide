# Install and verify RoboAide

For the 120 tasks, start at the repository root on Linux. You can [read a request](#read-a-request) with Python alone or [try the kitchen shell](shell-smoke.md) before installing the simulator.

## Install the full simulator

Use a regular account on Linux x86-64 with AVX, glibc, Landlock and seccomp. On Ubuntu 24.04, install these prerequisites once.

```bash
sudo apt-get update
sudo apt-get install -y build-essential clang-20 lld-20 libc++-20-dev libc++abi-20-dev libunwind-20-dev curl git patch ca-certificates python3 libseccomp2 libgl1 libegl1 libx11-6 libxrender1 libxi6 libxkbcommon0 libsm6 libxfixes3 libxxf86vm1 libxrandr2
```

Allow about 45 GiB of free space for setup, including package caches and the filesystem containing `/var/tmp`. Unreal, generated scenes and run recordings need additional space. Choose a fresh checkout path without whitespace. Read [NOTICE](../NOTICE) before downloading. Some scenes include noncommercial material. The robot models have separate terms.

```bash
git clone https://github.com/changxuanfan/RoboAide.git
cd RoboAide
git rev-parse HEAD
./ra setup
./ra verify
./ra plan --tasks all
```

These commands need no editor, GPU or model login. Save the printed Git revision for reproduction. Setup uses [uv](https://docs.astral.sh/uv/) 0.13.7 and downloads a verified local copy if needed. It builds RM, checks the source assets and runs an isolated Python worker. Use `JOBS=1 ./ra setup` if memory is limited during C++ compilation. To resume after a network failure, repeat `./ra setup`. Verified archives are reused.

`./ra verify` runs the test suites and collision checks, then compares the recorded motion of a kitchen turn under RM and official MuJoCo. Use `./ra verify --release` to add visual asset validation, stress tests, grasp checks for all three robots and targeted drop tests under both engines. These commands make no model calls. For the full opening comparison run `.venv/bin/python tools/verify_physics.py --tasks all --move --jobs 2`. Choose the worker count to fit available memory. Measure [on-demand camera latency](lumen.md#measure-one-camera-request) separately on the target GPU.

The plan lists all 120 assignments. To keep a recording of your own, run

```bash
source .venv/bin/activate
python -m roboaide.harness.offline record S02-02 --script examples/turn.json --runs runs --run-id kitchen --threads 3
python -m roboaide.harness review runs/kitchen
```

The script turns TIAGo's head, waits and finishes. Expect `terminated` to be `done` and Motion at 20 Hz. Give each run a new ID. Add `--engine official` to the recording command to use stock MuJoCo. Start a new process to switch engines.

### Enable cameras and video

Provide a separate Unreal Engine 5.9 Linux editor, its matching build tools and a Vulkan SM6 GPU. Even offscreen, the editor loads desktop and audio libraries. On a minimal Ubuntu 24.04 host install these additional packages.

```bash
sudo apt-get install -y libnss3 libasound2t64 libatk-bridge2.0-0t64 libcairo2 libpango-1.0-0 libxdamage1 libxcomposite1 libgbm1 libvulkan1
```

Follow [Lumen setup](lumen.md#local-setup) for GPU selection and local runtime paths. Set `UE_ROOT` to the folder containing `Engine/`. Build the bridge and test a short video before running a model.

```bash
./ra setup-lumen "$UE_ROOT/Engine/Binaries/Linux/UnrealEditor"
./ra prepare-lumen --tasks S02-02 --native
.venv/bin/python tools/motion_preview.py runs/kitchen head-view --mp4 --limit 3 --lumen-assets out/lumen-library
```

The bridge build uses the editor's binaries. A source-built editor must already be compiled. The installer checks the source and editor build ID. Repeat `setup-lumen` after changing the editor or bridge. See [running the benchmark](running.md) to log in to Codex, prepare more openings and run live tasks. Live runs can incur charges.

### What setup installs

| Location | Contents |
| --- | --- |
| `.python/`, `.venv/` | CPython 3.13.18, the [simulator lock](../requirements-lock.txt), CPU PyTorch for resident geometry, test and video tools |
| `.rm/`, `roboaide/physics/_accelerated*.so` | RM core, wheel and native device scheduler |
| `.cache/resident-rest.npz` | Local Anny topology and rest coordinates for the four standard household profiles, about 6.5 MiB |
| `assets/`, `third_party/` | Verified [scene pack and robot inputs](assets.md) |
| `/var/tmp/pyenv-<account and lock digest>/` | Read-only agent environment owned by your account, with its own [CUDA PyTorch lock](../roboaide/harness/run_code/requirements.lock) |
| `.cache/unreal/` | Local project and links created only by `setup-lumen` |

Agent environment builds use a per-directory lock. An existing environment with the earlier lock-only name can be reused by its owner. New directories separate accounts without embedding login names. Fresh RM builds write the link mode to `.rm/link-mode`. Keep this value with your build details.

The [Clang 20 wrapper](../accelerators/rm/clang++.sh) links the tested libc++ runtime. A different C++ library can change initial poses even when collision tests pass. The installer removes temporary build paths from RM's native fingerprint. Keep the exact sources, installed assets and binaries with important [recordings](recordings.md). Compiler versions and platforms can still affect that fingerprint.

Setup computes resident geometry locally and removes Anny's temporary build files. Keep `resident-rest.npz` private to the installation. Omit it when transferring a checkout or preparing a release. A run verifies the arrays before use. Custom profiles, a custom `ANNY_ROOT_DIR`, or missing or incompatible arrays use the original Anny process. Clothing, pose and contact geometry still follow the individual opening. Repeat `./ra setup` to refresh the local arrays.

- Use `./ra setup --check` to verify the installation without downloading data. Run `./ra verify` for the full engine checks.
- Investigate checksum failures before replacing a file. A nonempty mismatched asset or robot directory is left intact. Use a fresh checkout for an engine or release change. Do not move a virtual environment.
- After verification, `.cache/assets/`, `.cache/rm/` and `build/` are optional unless you plan to reinstall offline. See [building RM](../accelerators/README.md) for manual builds.

### Upgrade or reproduce a run

Keep the old installation intact. Clone into a new directory and check out the desired Git commit **before** running `./ra setup`. Use the [asset descriptor](../roboaide/data/asset_release.json) from that commit. Setup leaves nonempty mismatched directories in place. A partial robot mirror may be missing files such as the GR00T `LICENSE`. Rebuild the [Unreal library](lumen.md#shared-native-library) for the new pack before using cameras.

For replay, keep the original source, robot inputs, asset pack, both Python locks, `.rm/` and the matching `roboaide/physics/_accelerated*.so`. A rebuild can produce a different binary fingerprint even with the same MuJoCo and Clang version numbers. The recording's runtime check rejects mismatched bindings, plugins and device dispatch. To record the installation details locally after setup, run

```bash
git rev-parse HEAD
sha256sum requirements-lock.txt roboaide/harness/run_code/requirements.lock roboaide/data/asset_release.json
sha256sum -c --quiet .rm/build.sha256
./ra setup --check
```

The last command prints both runtime fingerprints. Compare the selected one with `runtime` in the [recording manifest](recordings.md). Keep installation logs local if they contain machine paths. When building wheels, follow the [version and checksum checks](running.md#build-reproducible-wheels).

### Reinstall without network access

Prepare the following files on a connected Linux x86-64 host after `./ra setup`. Keep simulator and agent wheels separate because the two environments use different builds of PyTorch. Use a dedicated local directory on a filesystem with enough free space.

```bash
mirror="$PWD/../roboaide-mirror"
mkdir -p "$mirror"/{simulator,worker,python/20261026}
.venv/bin/python -m pip download --only-binary=:all: --require-hashes --no-deps \
    --find-links https://download.pytorch.org/whl/cpu/torch/ \
    -d "$mirror/simulator" -r requirements-lock.txt
.venv/bin/python -m pip download --only-binary=:all: --require-hashes --no-deps \
    -d "$mirror/worker" -r roboaide/harness/run_code/requirements.lock
archive=cpython-3.13.18+20261026-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz
curl --fail --location --proto '=https' --retry 3 --retry-all-errors \
    "https://github.com/astral-sh/python-build-standalone/releases/download/20261026/${archive/+/%2B}" \
    -o "$mirror/python/20261026/$archive"
```

On the offline host use the same Git revision, system prerequisites and uv 0.13.7. Transfer the mirror next to the checkout. Copy `third_party/`, `.cache/rm/` and `.cache/assets/` into their matching checkout paths. If setup bootstrapped uv, you can also copy `.cache/bootstrap/bin/uv` to the matching path. Preserve licence files and executable permissions. Include the checkout’s `LICENSES/` directory with copies of the pack for the [font notices](../NOTICE). Existing asset shards must match the [release descriptor](../roboaide/data/asset_release.json).

```bash
mirror="$(cd ../roboaide-mirror && pwd)"
UV_OFFLINE=1 UV_NO_INDEX=1 UV_PYTHON_INSTALL_MIRROR="file://$mirror/python" \
    WHEELHOUSE="$mirror/simulator" UV_FIND_LINKS="$mirror/worker" ./ra setup
./ra setup --check
```

This prepares the simulator. Live Codex access and Unreal installation are separate.

## Read a request

Use Python 3.11 or newer. No package installation is needed. Run the commands in the directory containing `roboaide/` and `benchmark/`.

```bash
python3 -m roboaide.catalog --check
python3 -m roboaide.catalog --show S02-10
```

Expect **120 requests**, split into 90 single-room and 30 cross-room tasks, with 40 assignments per robot. The second command prints a kitchen request. See [the room guide](benchmark.md#room-guide) for other IDs. To install just the catalog outside this checkout, see [the standalone catalog guide](quickstart.md).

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

To prepare furnished rooms, [install the matching standard assets](assets.md). Use a separate checkout for earlier releases.

[Task guide](benchmark.md) · [Back to RoboAide](../README.md)

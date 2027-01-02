# Run and verify RoboCare

For a full simulator checkout use [the setup script](install.md#install-the-full-simulator) and run `./robocare.sh verify`. For day-to-day work on a request, use the following commands from the checkout root. The catalog needs only Python. The remaining source checks use the PyYAML version in [tools/requirements/public.txt](../tools/requirements/public.txt).

```bash
./robocare.sh catalog --show S02-10
python3 -m robocare.harness validate services --public
python3 -m unittest discover -s tests -p test_public.py
```

## Run the repository tests

For a **source-only subset** on Linux x86-64, start in a fresh checkout with CPython 3.13. This path uses stock MuJoCo without a scene pack, robot download, GPU or model account.

```bash
python3.13 -m venv .venv-tests
. .venv-tests/bin/activate
python -m pip install --index-url https://pypi.org/simple --only-binary=:all: \
    -c tools/requirements/lock.txt -r tools/requirements/tiago.txt trimesh pytest zstandard imageio-ffmpeg
python -m pip check
bash tools/check_source.sh
```

The [source check](../tools/check_source.sh) verifies the index, catalog and empty kitchen before running pytest. The three omitted modules read clothing textures, display fonts or object descriptions. Two additional scene checks load the cotton jersey texture when resolving child poses. With the [verified scene pack](assets.md) installed, use the full command below to run these checks as well. Run the living room window clearance check separately.

```bash
MUJOCO_GL=disable python -m pytest -q --strict-config --strict-markers
MUJOCO_GL=disable python -m pytest -q tests/scenes/s03/native_wind_window.py
```

The default selection excludes tests marked `render` or `stress`. Some checks also require local binaries or robot files. For both engines and the recording comparison, use [the full setup and verification](install.md#install-the-full-simulator). Run the [Workshop checks](../tools/validation/README.md) separately.

## Pick a task and opening

The [index](../benchmark/requests.json) records `robot`, `starts` and the zero-based primary `ordinal`. The catalog display counts from one. Every task uses a single opening with ordinal zero.

Each task has a public request and a private scene setup. Keep the checkout and simulator files outside the agent environment. Give the agent its assigned request, interface and permitted observations.

Setup installs [RM and the native device scheduler](../accelerators/README.md). For stock MuJoCo, set `engine: official` in a per-scene batch or use `--engine official` with the offline recorder.

[Record a script](offline.md) and [render its motion](motion-preview.md) for human review. Use `--debug` to keep the agent's original RGB and depth files as well. See [what to keep](recordings.md) for the file formats and interruption recovery.

### Public run settings

Online episodes integrate one millisecond per step and run at up to real time, on demand or streaming. If work takes longer, physics runs slower without skipping steps or catching up after stalls. The same four-hour operator deadline runs from first handoff through recovery. Loading and camera warmup precede it. Use the [recorded timing fields](recordings.md) when comparing machines. Scripted physics, recovery replay and offline video are unpaced.

Use `./robocare.sh run --live` to start the default suite after setup and login. To inspect the plan first or reuse settings, choose one of the following.

- **Suite settings.** Use CLI flags or [evaluation.yaml](examples/evaluation.yaml). Explicit flags override the file. Omitted settings use the launcher defaults. Reuse the same file and selection for `resume`, `status`, `render` and `review`. Model access requires `--live` on `run` and `resume`.
- **Per-scene batch.** A file with `scene`, `select`, `models` and `dev` defines a single batch. Use `./robocare.sh plan --config FILE`, `./robocare.sh check --config FILE` and `./robocare.sh run --config FILE --live`. Repeat that run command to continue the batch. Change model and machine settings in the file. The CLI accepts `--timeout` to override `timeout_s` before the first run. See [paired clients](paired.md).

Both formats reject duplicate YAML keys. Environment variables can restrict visible GPUs and locate credentials. Lumen runs detect a compatible library at the default path or accept `--lumen-assets DIR` or `--no-lumen-cache`.

| Setting | New public primary run | How to change it |
| --- | --- | --- |
| Model | Codex with `gpt-6.3-astra`, high effort | `--model`, `--effort` or the selected YAML model entry. An explicit empty `effort:`, blank string or `auto` delegates to the client. Preflight rejects levels missing from the selected Codex model’s advertised list and catches Claude Code warnings about ignored levels. Claude Code requires a model ID and defaults to client effort. |
| Tool interface | Robot's standard interface | The stand-in profile is reserved for scripted development checks. |
| Layout | Connected home, 1 ms per physics tick | `--single-room` or `dev.full_home: false` applies to S requests only. |
| Task timeout | 14,400 seconds per task | Top-level YAML `timeout_s` or CLI `--timeout`, in seconds. |
| CPU | Auto, up to four total | `--threads` or `machine.threads`. Use 1 for serial execution. The launcher accepts 1 through 128. |
| Cameras and storage | On demand, standard Motion archive | `--realtime` enables streaming. `--debug` retains delivered camera data. These choices are independent. |

Timing starts at the first agent handoff, after scene and camera preparation. The deadline includes inference, API delays, tools, waits, pauses and recovery. A reconnect does not reset it. Offline rendering and review are outside the timed run. The suite pilot defaults to 180 seconds. A command-line timeout overrides the YAML value. Use a new batch name to change a frozen timeout. Interrupted episodes retain their saved physics thread counts. With `--jobs auto`, the suite reduces concurrent workers if these counts exceed CPU capacity. Explicit overcommit or a single episode too large for the machine fails before launch. Resume older experiments with their original checkout.

The agent receives task instructions, sensor timestamps and simulation time. The harness withholds the task deadline and remaining allowance. Simulation advances in 1 ms steps during live inference. Simulation time and model time are diagnostics only. A timeout stops new actions. An in-flight operation may require additional time to return and release resources.

```bash
./robocare.sh plan --tasks S02-02 --timeout 7200
./robocare.sh plan --config docs/examples/claude.yaml --timeout 7200
```

### Plan one episode per request

To select the 15 kitchen requests from the suite, run `./robocare.sh plan --tasks s02`. For the same selection in a per-scene batch, save the following as `kitchen.yaml` in the checkout root.

```yaml
name: kitchen-primary
scene: s02
select: {tasks: primary, models: [agent]}
models:
  agent: {harness: codex, model: gpt-6.3-astra, effort: high}
dev: {profile: standard, images: lumen}
machine: {model_home: user}
```

After installation, inspect the batch without a model call.

```bash
./robocare.sh plan --config kitchen.yaml
```

For the published evaluation use `primary`. In a custom development batch, `select.tasks: services` pairs each task with every selected robot. Omitting the robot list there includes all four adapters, including Stretch 3.

Expect **15 episodes**. The assigned robot and opening come from `select.tasks: primary`. Leave out `select.robots`, `select.episodes` and `dev.robot`. The connected home is the default even for these kitchen requests. Choose `dev.full_home: false` for the standalone kitchen.

Use `./robocare.sh check --config kitchen.yaml` to verify the installation and login before a live trial. This example uses the user's Codex login. Low-level batch files that omit `machine.model_home` use the isolated login. [Prepare Lumen](lumen.md) for camera access.

### Read the batch resource plan

YAML defaults to `machine.parallel: 1` and `machine.threads: auto`. Use `--jobs auto` for automatic placement in the suite. Parallelism and threads control different resources.

- `parallel` limits concurrent episodes. A free worker takes the next unsealed episode, including tasks in the next room. Each room keeps its own lock, index and resume state. Extra workers can increase model charges and GPU memory use.
- `threads: 1` runs physics without a pool. For larger values, the total includes the calling thread. The default uses up to four threads per episode. Only eligible MuJoCo work uses the pool. Resumed episodes keep recorded scene options.
- The planner checks process affinity and the cgroup CPU quota. A request for three workers with four threads needs at least 12 usable logical CPUs. The usual planning budget reserves headroom and caps at 32. The low-level `--cores` option changes the budget, within the host limit.
- Depth uses up to four threads per job. Unreal receives a hint of up to six logical CPUs per editor. Both use a share of the available budget. Neither is an affinity mask.
- With `machine.gpu: auto`, workers use distinct visible cards in order of free memory before sharing. Explicit physical IDs must exist within the scheduler mask. Suite settings require distinct indices. A per-scene batch can repeat an index if there is enough memory for all assigned slots.
- `--jobs auto` assigns at most one task to each eligible visible GPU, subject to CPU and available RAM. Explicit job counts can share a GPU. Allow 8 GiB of free VRAM per worker, or 14.75 GiB total for a pair on an RTX card. These are estimates. Check `./robocare.sh doctor` under the intended load. Use one batch so workers on the same card can coordinate [camera requests](lumen.md#hardware-lumen-on-linux).

## Repeated camera requests

Lumen captures the requested cameras on demand. An identical warm view can be reused when the pose and display state match. With `--realtime`, the renderer continually replaces the last completed RGB bundle, and each request can use a view up to one simulation second old. Depth is computed on demand in both modes. The client gets its own observation file, independent of subsequent captures. Only Debug keeps the requested images after sealing.

## Choose a camera view

New live G1, TIAGo Dual and RB-Y1 episodes use Unreal Lumen on demand. [Install the matching bridge and prepare the opening](lumen.md). Scripted runs without RGB requests and Motion-only recording need no editor.

Depth comes from rays against physical geometry. Plain MuJoCo diagnostic images can omit furniture that is present in collision and depth data.

Choose the renderer when starting a development run, not inside `look`. Use `--images` for a single task or `dev.images` in a batch YAML file. Do not pass `--images` alongside a YAML file.

| Renderer | Use |
| --- | --- |
| `lumen` | Default on-demand RGB. Set `dev.realtime` for continuous streaming. |
| `mujoco` | Development diagnostic. Furniture can be missing even when it affects contact and depth. |
| `mujoco_proxy` | [Collision shapes](tiago-task.md#see-the-kitchen-through-the-head-camera) in artificial colors, only in S02, S06 and HOME. Not suitable for checking materials, water levels or reflections. |

Formal runs reject both diagnostic modes.

Check `scene.options.images` in the manifest to identify the renderer. Keep each run's original checkout. Start a new run or batch to change renderers.

## Renderer settings across scenes

All six rooms and HOME share one renderer and the same object schema. Use the default automatic Vulkan selection. `CUDA_VISIBLE_DEVICES` chooses the GPU at process startup. The [native library](lumen.md#shared-native-library) lets multiple openings share imported assets. Use the same source release and engine build across workers.

## Before simulating a room

Try the [unfurnished kitchen](shell-smoke.md) to check MuJoCo without the scene pack or a renderer. The test drops a 60 mm sphere, measures floor contact and overlap, and verifies that the sphere settles. Use the [furnished kitchen](kitchen-smoke.md) to check the installed assets.

For the automated path, follow [the full setup](install.md#install-the-full-simulator). The main project is distinct from the [standalone catalog](quickstart.md). It targets Linux and Python 3.13. Its [lock file](../tools/requirements/lock.txt) includes large runtime, rendering and development dependencies. Building a wheel or installing these packages alone does not provide a compatible house. For an isolated developer installation with a prepared local wheelhouse, use a fresh checkout and virtual environment, without a model login:

```bash
: "${WHEELHOUSE:?Set WHEELHOUSE to a trusted local directory of compatible packages}"
python3.13 -m venv .runtime/venv
. .runtime/venv/bin/activate
python -m pip install --no-index --find-links "$WHEELHOUSE" -r tools/requirements/lock.txt
python -m pip install --no-index --no-build-isolation --no-deps -e '.[dev]'
python -m pip check
```

Prepare the [CPU wheel and separate Agent dependencies](install.md#reinstall-without-network-access). The simulator wheelhouse must include build dependencies from [pyproject.toml](../pyproject.toml). This optional preparation is not required for the checks above. Use the [scene installer](assets.md#install-the-matching-pack) for this checkout. Do not use the older base archives on their own. See [assets and file checks](assets.md), [room layout](home-layout.md), [home mode](home-mode.md), [resident models](household.md), and [physics](physics.md).

A full episode also needs the [upstream robot files](assets.md#what-still-comes-from-upstream) and the separate runtime for code execution. After installing the application dependencies and the scene pack, these commands check the existing files and environment without downloading them:

```bash
python -m robocare.harness fetch --assets-only --check
python -m robocare.harness fetch --check
```

The first check covers only the scene files. The second also checks the robot files and looks for the code environment. An asset-only installation will not pass the second check. Stop at the offline checks if any part is absent or incompatible. The source does not include a qualified 120-task batch, a model login or an official score. Invoking an external model can send data off the machine and incur charges. Record the exact code and pack revisions, opening, robot, renderer and any overrides for any separately authorized experiment. A successful replay is a consistency check, not proof of task success.

## Asynchronous actions and agent Python

Motion commands wait by default. Set `data.wait=false` for asynchronous execution. Use `job` to inspect one action, `wait_events` for a result, or `wait` to let a fixed amount of simulation time pass. An empty `call_ids` list is invalid. Omitting it watches pending top-level actions. A timeout leaves the command active. A batch with only persistent control left reports `phase=holding` and can still be stopped.

Codex, Claude Code and API clients receive the same action events. After a text-only turn the harness can deliver an unread result once in the original conversation. It gives no hints. A deliberate `done` ends the episode immediately, even during motion. See [termination records](recordings.md).

`run_code` starts a fresh offline Python interpreter for each call. It uses one logical CPU, a 10 GiB virtual address space limit and a 1 GiB per-file limit. Child processes and network access are disabled. Calls share files within one episode. Use `images/` for observations and `tmp/` for scratch files. Above 10 GiB per episode, the next call can only read and delete files. Writes resume on a subsequent call once usage is at or below 10 GiB. This check happens between calls.

Each call defaults to 120 seconds of wall time. The agent can specify `timeout_s` from 0.001 to 600 seconds for that call alone. The remaining episode time always caps the worker limit. Live simulation continues during execution.

## Build reproducible wheels

Install the full simulator from a source checkout or the release source ZIP with [setup](install.md). The Python wheel omits the launcher, native build inputs and scene pack. The catalog wheel serves only the public requests.

The simulator and standalone catalog share the numeric version in [pyproject.toml](../pyproject.toml). Give changed wheel contents a new release version. The asset descriptor separately pins the scene pack version, manifest and shards. Preserve the Git commit, the wheel digests and the installed engine fingerprints with each release.

With the [full setup](install.md) complete, build from a clean archive of the committed source. This excludes local binaries, caches, run files and uncommitted edits. Use the same Python and locked build tools for comparisons.

```bash
umask 077  # Match the file permissions used for the published wheels.
rev=$(git rev-parse HEAD)
build=$(mktemp -d)
mkdir "$build/source"
git archive "$rev" | tar -x -C "$build/source"
SOURCE_DATE_EPOCH=$(git show -s --format=%ct "$rev") \
    .runtime/venv/bin/python -Im pip wheel --no-index --no-cache-dir --no-build-isolation --no-deps \
    --wheel-dir "$build/dist" "$build/source"
.runtime/venv/bin/python -IBS "$build/source/tools/build_catalog.py" "$build/dist"
sha256sum "$build"/dist/*.whl
```

Repeat in another empty directory to compare digests. A matching wheel digest covers that wheel's contents. Follow the [simulator upgrade guide](install.md#upgrade-or-reproduce-a-run) for native libraries and assets. For the text-only command see [catalog upgrades](quickstart.md#upgrade-an-installed-catalog).

[Validation tools](../tools/validation/README.md) · [Task guide](benchmark.md) · [Back to RoboCare](../README.md)

## Configuration reference for the public catalog

| Setting | `./robocare.sh` default | Alternatives and constraints |
|---|---|---|
| Tasks and layout | All 120 in HOME | `--tasks pilot` gives S02-02 a three-minute deadline. Select a request ID, s01 through s06, or home. `--single-room` affects only S requests. Use it for preparation, running and batch review. |
| Model access | Codex with the user login | `--isolated` selects a separate login. For Claude Code, set `--provider claude_code --model MODEL_ID`. Use [paired batch files](paired.md) for matched context settings. |
| Physics | RM 4.2.0, 1 ms timestep | Batch YAML and offline recording also support official MuJoCo 4.2.0. Start a new process to change engines. |
| Concurrency | One job, up to four physics threads | `--jobs auto` estimates placement from visible GPUs and CPU capacity. `--threads 1` disables the pool. Low-level YAML defaults to one worker with automatic thread allocation. |
| Live RGB | Lumen on demand | `--realtime` enables streaming. Depth remains on demand. See [camera settings](lumen.md). |
| Asset preparation | Local cache, or a detected native library | `--native` builds a library. `--lumen-assets` selects a library or exports portable assets during preparation. `--no-lumen-cache` builds a disposable scene. These switches are mutually exclusive. |
| Archiving | Standard Motion | `--debug` retains requested camera files. Use distinct batch names for different settings. |
| Video | Lumen head view | `--camera follow` or a mounted camera, or `--view` with distinct finite camera and target coordinates. Experimental path tracing accepts 2–1024 samples. A recording fixes the scene. |

Check catalog motion without a model or editor using `python tools/verify_physics.py --move --tasks all --jobs 2`. The tool runs both engines and compares motion, state, contacts and sensors at the configured checkpoints. Repeat with `--single-room --threads 1` to exercise the standalone path. A worker's reported mean under load cannot establish a per-step latency percentile.

The cross-engine diagnostic compares exact state hashes. It reports even floating-point differences in positions or quaternions. Inspect the reported fields, array deltas and motion digest before interpreting a mismatch as a physics regression.

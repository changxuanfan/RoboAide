# Run the development checks

For a full simulator checkout use [the setup script](install.md#install-the-full-simulator) and run `bash tools/verify.sh`. For day-to-day work on a request, use the following commands from the checkout root. The catalog needs only Python. The remaining source checks use the PyYAML version in [requirements-public.txt](../requirements-public.txt).

```bash
python3 -m roboaide.catalog --show S02-10
python3 -m roboaide.harness validate services --public
python3 -m unittest discover -s tests -p test_public.py
```

## Run the repository tests

For a **source-only subset** on Linux x86-64, start in a fresh checkout with CPython 3.13. This path uses stock MuJoCo without a scene pack, robot download, GPU or model account.

```bash
python3.13 -m venv .venv-tests
. .venv-tests/bin/activate
python -m pip install --index-url https://pypi.org/simple --only-binary=:all: \
    -c requirements-lock.txt -r requirements-tiago.txt trimesh pytest zstandard imageio-ffmpeg
python -m pip check
MUJOCO_GL=disable python -m pytest -q --strict-config --strict-markers \
    --ignore=tests/test_resident_installation.py \
    --ignore=tests/test_lumen_bindings.py \
    --ignore=tests/test_portable_objects.py
```

The three omitted modules read clothing textures, display fonts or object descriptions. With the [verified scene pack](assets.md) installed, include them by dropping the three `--ignore` options. Run the living room window clearance check separately.

```bash
MUJOCO_GL=disable python -m pytest -q --strict-config --strict-markers
MUJOCO_GL=disable python -m pytest -q tests/scenes/s03/native_wind_window.py
```

The default selection excludes tests marked `render` or `stress`. Some checks also require local binaries or robot files. For both engines and the recording comparison, use [the full setup and verification](install.md#install-the-full-simulator). Run the [Workshop checks](../workshop/README.md) separately.

## Pick a task and opening

The [index](../benchmark/requests.json) records `robot`, `starts` and the zero-based primary `ordinal`. The catalog display counts from one. Every task uses a single opening with ordinal zero.

Each task has a public request and a private scene setup. Keep the checkout and simulator files outside the agent environment. Give the agent its assigned request, interface and permitted observations.

[Install RM and the native device scheduler](../accelerators/README.md) before running the Benchmark. Both modes default to RM. Add `--engine official` or configure `engine: official` in a batch for stock MuJoCo.

[Record a script](offline.md) and [render its motion](motion-preview.md) for human review. Use `--debug` to keep the agent's original RGB and depth files as well. See [what to keep](recordings.md) for the file formats and interruption recovery.

### Plan one episode per request

For all scenes with Codex, use [the suite launcher](codex.md) to generate and run these plans.

Save this development example as `kitchen.yaml` in the checkout root. `select.tasks: primary` uses the assigned robot and opening for each of the 15 kitchen requests.

```yaml
name: kitchen-primary
scene: s02
select: {tasks: primary, models: [pilot]}
models:
  pilot: {harness: codex, model: REPLACE_WITH_MODEL_ID}
dev: {profile: standard, images: lumen}
machine: {render_device: auto}
```

**Check the plan locally.** With PyYAML installed, you can leave the placeholder in place. This checks the selection only: no downloads, simulator, model calls or login checks.

```bash
python3 - <<'PY'
from pathlib import Path
import yaml
from roboaide import catalog
from roboaide.harness import config
from roboaide.harness.task import find_tasks

plan = yaml.safe_load(Path('kitchen.yaml').read_text())
tasks = find_tasks(catalog.ROOT / plan['scene'] / 'tasks')
robots = {row['robot'] for row in catalog.requests()}
cfg = config.validate(plan, [Path(t).name for t in tasks], robots)
print(config.plan_text(cfg))
PY
```

Expect **15 episodes**. For the complete suite use seven batches, one for each room (15 each) and one for the connected home (30). Every robot has 40 assignments.

- **Selection:** Leave out `select.robots`, `select.episodes` and `dev.robot`. Keep `dev` nonempty. `select.tasks: services` instead combines tasks with the selected robots, models and openings.
- For live images install [Unreal](lumen.md). Debug retains requested RGB and depth after completion.
- **Before launch:** Replace `REPLACE_WITH_MODEL_ID` and authorize the CLI in its batch environment. Unlike the local check, batch `--dry-run` checks robot files and CLI login status. The suite checks the Codex model catalog without a paid test prompt. Live episodes can incur charges.

### Read the batch CPU plan

`machine.parallel` and `machine.threads` both default to 1. They control different things:

- `parallel` limits concurrent episodes, not rooms in one home. Each live episode can start its own simulator and model client. Sealed episodes are skipped. Increasing concurrency can raise renderer memory use and the rate of billable model calls.
- `threads: 1` runs physics without a pool. For `threads: N` above one, the harness requests **N helpers in addition to the caller** for eligible MuJoCo 4.1 work. HOME applies the request directly; single-room scenes use the pool only with physics sleep enabled (normally on for the three robots). This does not parallelize the Python loop. Resumed episodes keep their recorded scene options.
- `run BATCH.yaml --cores N` sets a planning budget for depth rays, not a CPU quota. By default the budget leaves headroom and tops out at 32. An explicit positive budget can exceed 32, up to the detected usable CPUs. It does not cap episode slots, MuJoCo, Unreal or model tools.

For example, with a budget of 8, `parallel: 3`, `threads: 4` and at least three new episodes, the plan warns that up to 15 threads could participate in physics work: three callers plus 12 helpers. That is not measured CPU use. Each depth image can use up to two workers: divide 8 by the configured 3, round down and clamp to 1–4. A smaller image or worker CPU budget can reduce that further.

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

If you only want to run MuJoCo, try the [unfurnished kitchen](shell-smoke.md) first. That check advances the physics engine without a renderer or scene download. It does not exercise the robot, furniture, resident or task opening. In two runs with MuJoCo 4.1.0, the 60 mm test sphere first contacted the floor at step 256 of 1,000. Its centre settled about 30 mm above the floor. The maximum overlap was about 4.04 mm, so a successful drop does not mean the surfaces never overlapped.

For the automated path, follow [the full setup](install.md#install-the-full-simulator). The main project is distinct from the [standalone catalog](quickstart.md). It targets Linux and Python 3.13. Its [lock file](../requirements-lock.txt) includes large runtime, rendering and development dependencies. Building a wheel or installing these packages alone does not provide a compatible house. For an isolated developer installation with a prepared local wheelhouse, use a fresh checkout and virtual environment, without a model login:

```bash
: "${WHEELHOUSE:?Set WHEELHOUSE to a trusted local directory of compatible packages}"
python3.13 -m venv .venv
. .venv/bin/activate
python -m pip install --no-index --find-links "$WHEELHOUSE" -r requirements-lock.txt
python -m pip install --no-index --no-build-isolation --no-deps -e '.[dev]'
python -m pip check
```

Prepare the [CPU wheel and separate Agent dependencies](install.md#reinstall-without-network-access). The simulator wheelhouse must include build dependencies from [pyproject.toml](../pyproject.toml). This optional preparation is not required for the checks above. Use the [scene installer](assets.md#build-from-public-downloads) for this checkout. Do not use the older base archives on their own. See [assets and file checks](assets.md), [room layout](home-layout.md), [home mode](home-mode.md), [resident models](household.md), and [physics](physics.md).

A full episode also needs the [upstream robot files](assets.md#what-still-comes-from-upstream) and the separate runtime for code execution. After installing the application dependencies and the scene pack, these commands check the existing files and environment without downloading them:

```bash
python -m roboaide.harness fetch --assets-only --check
python -m roboaide.harness fetch --check
```

The first check covers only the scene files. The second also checks the robot files and looks for the code environment. An asset-only installation will not pass the second check. Stop at the offline checks if any part is absent or incompatible. The source does not include a qualified 120-task batch, a model login or an official score. Invoking an external model can send data off the machine and incur charges. Record the exact code and pack revisions, opening, robot, renderer and any overrides for any separately authorized experiment. A successful replay is a consistency check, not proof of task success.

## Build reproducible wheels

The simulator and standalone catalog share the numeric version in [pyproject.toml](../pyproject.toml). Give changed wheel contents a new release version. The asset descriptor separately pins the scene pack version, manifest and shards. Preserve the Git commit, the wheel digests and the installed engine fingerprints with each release.

With the [full setup](install.md) complete, build from a clean archive of the committed source. This excludes local binaries, caches, run files and uncommitted edits. Use the same Python and locked build tools for comparisons.

```bash
rev=$(git rev-parse HEAD)
build=$(mktemp -d)
mkdir "$build/source"
git archive "$rev" | tar -x -C "$build/source"
SOURCE_DATE_EPOCH=$(git show -s --format=%ct "$rev") \
    .venv/bin/python -Im pip wheel --no-index --no-cache-dir --no-build-isolation --no-deps \
    --wheel-dir "$build/dist" "$build/source"
.venv/bin/python -IBS "$build/source/tools/build_catalog.py" "$build/dist"
sha256sum "$build"/dist/*.whl
```

Repeat in another empty directory to compare digests. A matching wheel digest covers that wheel's contents. Follow the [simulator upgrade guide](install.md#upgrade-or-reproduce-a-run) for native libraries and assets. For the text-only command see [catalog upgrades](quickstart.md#upgrade-an-installed-catalog).

[Workshop tools](../workshop/README.md) · [Task guide](benchmark.md) · [Back to RoboAide](../README.md)

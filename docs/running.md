# Run the development checks

Start with the [installation guide](install.md). For day-to-day work on a request, use the following commands from the checkout root. The catalog needs only Python. The remaining source checks use the PyYAML version in [requirements-public.txt](../requirements-public.txt).

```bash
python3 -m roboaide.catalog --show D02-10
python3 -m roboaide.harness validate services --public
python3 -m roboaide.examples D02-10
python3 -m roboaide.examples --verbose
python3 -m unittest discover -s tests -p test_public.py
```

The spoon request has three written examples. The full set has 741, including 499 expected rejections. `validate services --public` checks the public view only. `roboaide.examples` compares the grader with the expected decisions in the examples. It does not load scene adapters, apply forces or prove that the initial state can be built. Neither command starts an agent.

## Run the repository tests

The full `tests/` directory also checks the scene code, import boundaries and what the agent may see. From the checkout root on Linux x86-64 with CPython 3.13, use a fresh environment:

```bash
python3.13 -m venv .venv-tests
. .venv-tests/bin/activate
python -m pip install --index-url https://pypi.org/simple --only-binary=:all: -c requirements-lock.txt -r requirements-tiago.txt trimesh pytest
python -m pip check
MUJOCO_GL=disable python -m pytest -q --strict-config --strict-markers
```

This reuses the [TIAGo dependency list](../requirements-tiago.txt) for the simulator imports. No robot download, scene pack, GPU or model account is needed. The default selection excludes tests marked `render` or `stress`. Run the [Workshop checks](../workshop/README.md) separately.

With the [verified scene pack](assets.md) installed, run `MUJOCO_GL=disable python -m pytest -q tests/scenes/s03/native_wind_window.py` separately. This native check measures the X03-10 window clearance in MuJoCo before settling. The default suite checks the opening and projected clearance from fixed dimensions without loading the pack.

## Pick a task and opening

The [index](../benchmark/requests.json) records `robot`, `starts` and the zero-based primary `ordinal`. The catalog display counts from one. For D06-22 and X01-01, the designated opening is the second of two; every other task has one. The earlier 20 tasks are maintained in a [separate revision](install.md#earlier-simulator).

Each task directory holds three files. `public.yaml` contains the request and opening. `private.yaml` supplies evaluator-only setup, randomization and grading; `synthetic.yaml` supplies authored logic tests. These are development fixtures, not unseen test data. The model must not read the checkout, evaluator install, request index or grader records. Keep them outside its environment and supply only the projected request, interface and permitted observations. Do not install the evaluator in the model's interpreter.

To try the assigned robot without a model, [record a script and inspect the motion](offline.md). The offline `grade` command checks the recording without replaying physics or awarding credit. Use `grade --replay` only when you want to re-simulate and evaluate the task.

[Install RM and the native device scheduler](../accelerators/README.md) before running the Benchmark. Both modes default to RM. For the official MuJoCo installation, add `--engine official` to the run command or set `engine: official` in the batch YAML. Use the original executable environment to resume or score.

Agent runs record measurements and defer grading by default. Scoring a new production recording does not rerun physics. [Score a production recording](recordings.md#score-a-production-recording) with `python -m roboaide.harness grade PATH --output scores.jsonl`. Use `--debug` for live scoring.

See [what to keep after a run](recordings.md) for disk usage, replay files and optional depth archives.

### Plan one episode per request

Save this development example as `kitchen.yaml` in the checkout root. `select.tasks: primary` uses the [assigned robot and opening](benchmark.md) for each of the 30 kitchen requests. This plan explicitly selects [Blender Cycles](#choose-a-camera-view).

```yaml
name: kitchen-primary
scene: s02
select: {tasks: primary, models: [pilot]}
models:
  pilot: {harness: codex, model: REPLACE_WITH_MODEL_ID}
dev: {profile: standard, images: blender}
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

Expect **30 episodes**. `pilot` is the model key in names such as `d02-06__tiago_dual__pilot__00`. For all 240 requests per model, use seven YAML files, changing `scene` and `name` for each batch: `s01` through `s06` (30 each) and `home` (60). Each robot gets 80 assignments. Only `d06-22` and `x01-01` use opening `01`.

- **Selection:** Leave out `select.robots`, `select.episodes` and `dev.robot`. Keep `dev` nonempty. `select.tasks: services` instead combines tasks with the selected robots, models and openings.
- **Images and storage:** Install the [simulator inputs](#before-simulating-a-room), and Blender dependencies. Install `zstandard` for quantized debug archives. `auto` targets an NVIDIA GPU (OptiX or CUDA); without one, set `render_device: cpu` under `machine`. [Quantization](depth-archive.md) only affects sealed depth frames. Omit `depth_archive` for temporary observations. Explicit `raw` or `quantized` enables debug retention. Use a fresh batch name for a different plan.
- **Before launch:** Replace `REPLACE_WITH_MODEL_ID` and authorize the CLI in its batch environment. Unlike the local check, batch `--dry-run` checks robot files and CLI login status. A live batch probes models before starting episodes and can incur charges.

### Read the batch CPU plan

`machine.parallel` and `machine.threads` both default to 1. They control different things:

- `parallel` limits concurrent episodes, not rooms in one home. Each live episode can start its own simulator and model client. Sealed episodes are skipped. Increasing concurrency can raise renderer memory use and the rate of billable model calls.
- `threads: 1` runs physics without a pool. For `threads: N` above one, the harness requests **N helpers in addition to the caller** for eligible MuJoCo 4.1 work. HOME applies the request directly; single-room scenes use the pool only with physics sleep enabled (normally on for the three robots). This does not parallelize the Python loop. Resumed episodes keep their recorded scene options.
- `run BATCH.yaml --cores N` sets a planning budget for depth rays, not a CPU quota. By default the budget leaves headroom and tops out at 32. An explicit positive budget can exceed 32, up to the detected usable CPUs. It does not cap episode slots, MuJoCo, Blender or model tools.

For example, with a budget of 8, `parallel: 3`, `threads: 4` and at least three new episodes, the plan warns that up to 15 threads could participate in physics work: three callers plus 12 helpers. That is not measured CPU use. Each depth image can use up to two workers: divide 8 by the configured 3, round down and clamp to 1–4. A smaller image or worker CPU budget can reduce that further.

## Choose a camera view

**New online harness runs with G1, TIAGo Dual or RB-Y1 use Blender Cycles for RGB by default.** This covers `look` and images requested with an action. Install the [rendering dependencies](#cpu-cycles-for-development) before launching a model. If Cycles fails, the harness does not switch to MuJoCo. Scripted runs without RGB requests and [motion-only recordings](offline.md) do not start the renderer.

In [D02-06](../benchmark/s02/tasks/d02-06/public.yaml), the same TIAGo head camera showed a nearly empty kitchen in plain MuJoCo and two open drawers and a trolley in Cycles. The raw depth files matched: depth uses rays cast against physical geometry, not the RGB image. Plain MuJoCo also missed a nursery door and handle in [D06-04](../benchmark/s06/tasks/d06-04/public.yaml) and a sideboard and its contents in [X01-01](../benchmark/home/tasks/x01-01/public.yaml). These checks cover specific views, not every opening.

Choose the renderer when starting a development run, not inside `look`. Use `--images` for a single task or `dev.images` in a batch YAML file. Do not pass `--images` alongside a YAML file.

| Renderer | Use |
| --- | --- |
| `blender` | Materials and lighting. Check the camera view for your task. |
| `mujoco` | Development diagnostic. Furniture can be missing even when it affects contact and depth. |
| `mujoco_proxy` | [Collision shapes](tiago-task.md#see-the-kitchen-through-the-head-camera) in artificial colors, only in S02, S06 and HOME. Not suitable for checking materials, water levels or reflections. |

Formal runs reject both diagnostic modes. Choosing Cycles does not turn the 240 development requests into formal tests.

**Comparing runs?** Check `scene.options.images` in the new manifest and, in debug archives, `backend` in each image log entry. Use the original checkout for old runs. If a robot run has no recorded renderer, this version will not resume it. Start a fresh run or batch to change renderers. [Physics replay](recordings.md#what-can-i-verify) cannot restore details missing from saved JPEGs.

### CPU Cycles for development

For a single material image without a model, follow the [TIAGo kitchen example](tiago-smoke.md#see-the-kitchen-through-tiagos-head-camera) first. A working MuJoCo installation alone is not enough: use the verified assets and the locked `bpy` and `trimesh` dependencies in that guide. Occupied tasks also need their resident and controller dependencies.

For a new single-task development run, add `--images blender --render-device cpu`. In Python pass `scene_options={"images": "blender", "render_device": "cpu"}` and a `runs_root` directory to `runner.run_inproc` so it writes the images. For a new development batch, set `dev.images: blender` and `machine.render_device: cpu` in the corresponding YAML sections. Use a new batch name when changing between GPU and CPU. The manifest records the requested device; the image log records the device reported by Cycles.

This selects CPU rendering and denoising, not a lower-quality preset or a collision preview. The normal agent preset still uses six samples and JPEG quality 85; the low-resolution condition remains separate. CPU rendering can be slow and needs temporary space. Without an explicit CPU request, the Blender backend still prefers the GPU. The renderer accepts frame and lighting requests, not Python commands.

## Before simulating a room

If you only want to run MuJoCo, try the [unfurnished kitchen](shell-smoke.md) first. That check advances the physics engine without a renderer or scene download. It does not exercise the robot, furniture, resident or task grader. In two runs with MuJoCo 4.1.0, the 60 mm test sphere first contacted the floor at step 256 of 1,000. Its centre settled about 30 mm above the floor. The maximum overlap was about 4.04 mm, so a successful drop does not mean the surfaces never overlapped.

The main project is distinct from the [standalone catalog](quickstart.md). It targets Linux and Python 3.13. Its [lock file](../requirements-lock.txt) includes large runtime, rendering and development dependencies. Building a wheel or installing these packages alone does not provide a compatible house. For an isolated developer installation with a prepared local wheelhouse, use a fresh checkout and virtual environment, without a model login:

```bash
: "${WHEELHOUSE:?Set WHEELHOUSE to a trusted local directory of compatible packages}"
python3.13 -m venv .venv
. .venv/bin/activate
python -m pip install --no-index --find-links "$WHEELHOUSE" -r requirements-lock.txt
python -m pip install --no-index --find-links "$WHEELHOUSE" -e '.[render,dev]' -c requirements-lock.txt
python -m pip check
```

The wheelhouse must include build dependencies from [pyproject.toml](../pyproject.toml). This optional preparation is not required for the checks above. Use the [scene installer](assets.md#build-from-public-downloads) for this checkout. Do not use the older base archives on their own. See [assets and file checks](assets.md), [room layout](home-layout.md), [home mode](home-mode.md), [resident models](household.md), and [physics](physics.md).

A full episode also needs the [upstream robot files](assets.md#what-still-comes-from-upstream) and the separate runtime for code execution. After installing the application dependencies and the scene pack, these commands check the existing files and environment without downloading them:

```bash
python -m roboaide.harness fetch --assets-only --check
python -m roboaide.harness fetch --check
```

The first check covers only the scene files. The second also checks the robot files and looks for the code environment. An asset-only installation will not pass the second check. Stop at the offline checks if any part is absent or incompatible. The source does not include a qualified 240-task batch, a model login or an official score. Invoking an external model can send data off the machine and incur charges. Record the exact code and pack revisions, opening, robot, renderer and any overrides for any separately authorized experiment. A successful replay is a consistency check, not proof of task success.

[Workshop tools](../workshop/README.md) · [Task guide](benchmark.md) · [Back to RoboAide](../README.md)

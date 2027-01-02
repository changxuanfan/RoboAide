# Find your way around RoboCare

Start with [the request catalog](quickstart.md) to inspect a task or [the installation guide](install.md) to run the simulator. This guide follows a request from the launcher to the review archive.

## Directory map

| Path | Purpose |
|---|---|
| [robocare/](../robocare/) | Simulator, robots, renderers and agent harness |
| [benchmark/](../benchmark/) | Tasks, scenes, objects, public instructions and evaluation criteria |
| [accelerators/](../accelerators/) | Native physics and Unreal build inputs |
| [tools/](../tools/) | Installation, validation, inspection and replay |
| [tests/](../tests/) | Automated checks and scripted [test motions](../tests/fixtures/) |
| [docs/](.) | Guides, [configuration examples](examples/), [media credits](media/credits.md) and [third-party licenses](licenses/) |

Setup creates [local dependencies and caches](install.md#what-setup-installs). Runtime files and recordings stay out of Git.

## Trace one episode

1. [robocare.sh](../robocare.sh) dispatches commands. The [suite launcher](../tools/suite.py) resolves the selection and model options. [Configuration](../robocare/harness/config.py) validates each scene batch and writes its effective settings to `batch.json`. [Scheduling](../robocare/harness/batch.py) assigns workers and verifies earlier archives on resume.
2. [The runner](../robocare/harness/runner.py) binds the task, scene, robot and release in the manifest. The six room packages under `benchmark/s01` through `s06` supply local layouts. [Home assembly](../benchmark/home) places them in the connected apartment. [Object definitions](../benchmark/objects) and [device behaviors](../robocare/behaviors) are shared.
3. [Task.public_payload](../robocare/harness/task.py) selects the public fields. [Prompt templates](../benchmark/public.md) supply fixed text. [The prompt reader](../robocare/harness/agent/prompts.py) combines the shared rules with the operating mode. [Opening messages](../robocare/harness/agent/models.py) are shared by API and [CLI adapters](../robocare/harness/agent/model_tools.py).
4. [The episode loop](../robocare/harness/episode.py) advances the simulation, dispatches [robot commands](../robocare/robots/tool_layer.py) and requests [observations](../robocare/harness/observe.py). The [offline Python worker](../robocare/harness/run_code) processes saved images and the isolated robot description. The [renderers](../robocare/render) supply RGB and depth images.
5. [Record formats](../robocare/harness/record_io.py) define journal and motion frames. [Recording management](../robocare/harness/records.py) handles recovery and sealing. [Review](../robocare/harness/review.py) checks timing and integrity. A human judges completion from the [recorded evidence](recordings.md).

## Where to put a regression test

| Change | Tests |
| --- | --- |
| Installation, launch settings or release contents | [release](../tests/release) |
| Agent prompts, cancellation, timeouts or client boundaries | [agents](../tests/agents) |
| Recovery, camera archives, data integrity or video export | [recordings](../tests/recordings) |
| Renderer, camera or visual layout | [render](../tests/render) |
| Openings, residents, rooms or connections | [scenes](../tests/scenes) |
| Sensors, appliance events or liquids | [behaviors](../tests/behaviors) |
| Solver, contacts or collision geometry | [physics](../tests/physics) |
| Robot interface, placement or odometry | [robots](../tests/robots) |
| Import boundaries and model visibility | [system](../tests/system) |

For example, run `python -m pytest -q tests/agents/test_prompts.py` in a prepared environment. For the complete test matrix, see [source checks](running.md#run-the-repository-tests) and [simulator verification](install.md#install-the-full-simulator).

## Files outside the source tree

Setup creates local dependencies, robot sources, scene assets and generated libraries. Keep them out of commits. [Installation locations](install.md#what-setup-installs) lists what can be regenerated. Preserve each run's checkout and asset version for [recovery](recordings.md).

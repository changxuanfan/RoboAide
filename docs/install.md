# Install and verify RoboAide

Use the **240-task checkout** for the request catalog, development grader, kitchen physics check and scene installer. Use the [earlier simulator](#earlier-simulator) in a separate directory for its 20 original tasks. The commands below use a Linux shell. Start each section at the repository root unless noted otherwise.

| Goal | What you need | What you learn |
| --- | --- | --- |
| Read a request | Python 3.11 or newer | What the resident asks for and which robot is assigned |
| Validate the request files | Python and PyYAML | Whether the public YAML files match the expected structure and index |
| Check the development grader | Python and PyYAML | Whether the grader agrees with the written examples |
| [Step the kitchen shell](shell-smoke.md) | Linux x86-64, Python 3.13 and the small physics environment | Whether the unfurnished kitchen floor supports a falling test sphere |
| [Build the scene pack](assets.md) | Linux with glibc, Python 3.11+, `zstandard` and 12 GiB free | Whether all 11,026 payloads can be reconstructed and verified |
| Build an earlier room | Earlier checkout, Python 3.13, simulator dependencies and matching assets | Whether that earlier room builds on your machine |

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

## Check the development grader

Keep the environment from the previous step active. Start with one task, then check the full set:

```bash
python -m roboaide.examples D02-10
python -m roboaide.examples
```

The first command checks three examples for the spoon request. The second checks **741 authored examples across 240 services**. Two services declare an additional opening, which gives 242 starts, not 242 tasks. An example supplies a sequence of events and an expected verdict. Matching an expected rejection is a passing test. The count is neither a robot success rate nor a count of simulated episodes.

These development examples are visible to researchers. When testing an agent, give it only its task instructions, opening, rules and robot interface. Keep the repository, grader and example traces out of its workspace.

The standalone catalog does not include the grader. If `roboaide.examples` is missing, use the development checkout, not the catalog wheel or the earlier simulator. No model login, robot weights, GPU or scene files are needed for these checks. A full robot episode additionally requires compatible scene assets, models and runtime components. The earlier pack alone cannot supply these for the 240-task set.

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

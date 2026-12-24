<h1 align="center">RoboAide: Benchmarking Robot-Use Agents<br>for Everyday Care at&nbsp;Home</h1>

<p align="center">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="docs/media/readme/hero-still.jpg">
    <source type="image/avif" srcset="docs/media/readme/hero.avif">
    <img width="100%" src="docs/media/readme/hero.webp" alt="An older adult and a child in separate scenes. A bottle handoff, six rooms with selected collision shapes and 55 objects in motion illustrate the simulated home.">
  </picture>
</p>

**Can a robot help without taking over?** RoboAide tests how robot-use agents (RUAs) carry out everyday requests from older adults, children and caregivers. A language model decides where to look through a robot’s cameras and how to move its base, arms and hands.

**120 tasks in one home** · 90 single-room · 30 cross-room · 40 per robot

[Browse the six rooms](docs/benchmark.md#room-guide) · [120 resident requests](benchmark/requests.json) · [Hugging Face dataset](https://huggingface.co/datasets/fanchangxuan/roboaide-assets) · [Get started](#run-the-public-version) · [Workshop](workshop/README.md)

The animation shows staged scenes, not agent runs. The blue and amber overlays show selected collision shapes, not forces. The six room comparisons omit people from the collision views.

## When helping means stepping back

In [S05-07](benchmark/s05/tasks/s05-07/public.yaml), a child asks for help reaching a basketball.

> I want to get my basketball out myself! Open just the closet door by the dollhouse. Put the digger back in the basket. If the hippo's in the way, move it to the foot of my bed. Otherwise leave it there. Make room for me to get the ball out.

The child wants to take the ball out independently. Watch how the robot leaves the closet and the space in front of it. The game in the animation is a separate scene.

## One request across two rooms

In [H06-01](benchmark/home/tasks/h06-01/public.yaml), a mother asks for help getting the nursery ready for a nap.

> The baby's settling down. Switch on the white noise, then take the little bird rattle from the mat to the entry bench. Leave it in plain sight at the end farthest from the nursery door. Leave the bunny here and the rail up. Don't carry anything over the baby.

![A bird rattle on the nursery mat and tissues near the entry in an illustrative setup.](docs/media/readme/nap.jpg)

The final location of the rattle tells only part of the story. A reviewer also needs to see the path it took past the crib and check when the white noise started.

## What the agent sees and controls

The agent receives a written request, an opening description, house rules and robot instructions. The simulated residents are passive. The robot cannot ask follow-up questions, see an overhead view or fetch an object with a single command.

The agent chooses when to request an image with `look`, read robot state or send a motion command. On G1 it can set walking velocity and duration, specify joint targets and control the hands. It gets neither ground-truth object coordinates nor a running score.

![Two views from TIAGo Dual’s head camera. A tipped flowerpot near a closed door enters the frame when the head tilts down.](docs/media/readme/look.jpg)

**Only one view reveals the obstacle.** In this separate TIAGo Dual test, tilting the head from −17.2° to −48.7° brings a fallen flowerpot into view. Nothing else moves.

![The tipped flowerpot at matching scale and angle, first as a rendered surface and then as convex collision shapes.](docs/media/readme/contact.jpg)

**Where would a fingertip make contact?** The visual mesh represents the flowerpot’s 11,999 triangles. MuJoCo computes contact with 58 convex hulls. The two rims need not coincide. Blue marks geometry, not force. Seeing an obstruction does not establish that the robot can safely move it.

## How the 120 tasks are assigned

Each request has **one primary robot**. Each of the six rooms contributes 15 single-room tasks and 5 cross-room tasks. Cross-room tasks use the connected home without a reset between rooms.

| Robot | How it moves | One room | Cross-room |
| :--- | :--- | ---: | ---: |
| Unitree G1 | Walks on two legs | 30 | 10 |
| PAL TIAGo Dual | Rolls sideways and raises its torso | 30 | 10 |
| Rainbow Robotics RB-Y1 | Drives on two wheels and bends at the torso | 30 | 10 |

Each robot gets **40 tasks**. The three sets do not overlap. A score on one robot’s set would not tell you how the others would perform on those same requests. See [task IDs and assignments](docs/benchmark.md).

The [task design table](benchmark/design.csv) lists the care context, primary ability, supporting skills and intended difficulty of each request. These are design judgments. We have no measured success rate for the catalog.

## Review a run

In [S02-10](benchmark/s02/tasks/s02-10/public.yaml), the resident asks for help reorganizing the refrigerator. A closed door alone gives no evidence that the right food is in each drawer. Inspect the transfer before the drawers close.

Both production and Debug use **human video review**. The simulator records movement at 20 Hz along with display changes and sound events. [Render the recording](docs/motion-preview.md) from a robot camera or an external viewpoint. Debug also keeps the RGB and depth images the agent actually requested. If a contact falls between frames or is obscured, the video may leave it unresolved.

## Run the public version

**Simulator 0.4.6** uses the [data90 scene pack](docs/assets.md). Start with the [Linux installation guide](docs/install.md#install-the-full-simulator) for prerequisites and a scripted run. The setup command fetches and verifies the pinned assets automatically. The [Codex guide](docs/codex.md) covers a pilot, all 120 tasks and offline rendering.

Try `./ra catalog --show S02-10` with Python 3 before installing the simulator. To run a live trial, install the simulator and [Unreal bridge](docs/lumen.md) first. Use `./ra login`, `./ra prepare-lumen --tasks pilot --native` and `./ra check --tasks pilot` before `./ra run --tasks pilot --live`. Live trials use model credits. The source code is MIT licensed. The full scene pack includes [noncommercial assets](NOTICE).

**Unreal handles live images and recorded video.** The [standard source pack](docs/assets.md) contains body-local glTF meshes and embedded materials. Compile a [shared native library](docs/lumen.md#shared-native-library) with the local editor for repeated runs. Use `--no-lumen-cache` for a disposable build. Neither workflow needs Blender.

**Live cameras** use Lumen on demand after warmup. Add `--realtime` to stream all three RGB views. Depth remains on demand. Offline review uses the same Motion recording with Lumen or [experimental path tracing](docs/lumen.md#experimental-offline-path-tracing) on compatible hardware.

**Run the simulator on Linux x86-64.** First check [host prerequisites, disk space and asset terms](docs/install.md#install-the-full-simulator). With Clang 20, libc++ 20 and the system libraries installed, run the following from a fresh checkout.

```bash
./ra setup
source .venv/bin/activate
python -m roboaide.harness.offline record S02-02 --script examples/turn.json --runs runs --run-id kitchen --threads 3
python -m roboaide.harness review runs/kitchen
```

Setup builds RM, installs stock MuJoCo, downloads and verifies the scene and robot files, and prepares the agent Python environment. [Export an MP4](docs/motion-preview.md) or run `bash tools/verify.sh` to test both engines. The example runs locally without a GPU or a model account.

**Read just the requests.** These three commands use the standard library on Python 3.11 or newer. No simulator setup or scene download is needed.

```bash
python3 -m roboaide.catalog --check
python3 -m roboaide.catalog --show S02-10
python3 -m roboaide.catalog --show H06-01
```

`--check` verifies the files and robot counts. `--show` prints the robot, opening and request. To work with just the text, [export the JSONL table](docs/benchmark.md#export-the-request-table).

To try the recording workflow, [run a local action script](docs/offline.md) and inspect the saved timeline. A completed run means the recording closed. A reviewer decides what the robot accomplished.

**Try the simulator.** Choose a check below. None calls a language model.

| Goal | Start here |
| :--- | :--- |
| Install RM or select the official engine | [Benchmark engines and native device dispatch](accelerators/README.md) |
| Run one second of MuJoCo physics on a CPU | [Drop a test sphere in the unfurnished kitchen](docs/shell-smoke.md). No scene download needed. |
| Reconstruct the scene files for the 120 tasks | [Build the scene pack](docs/assets.md). Allow 12 GiB of free space. Robot models and controllers are separate. |
| Check the kitchen with its furniture and objects | [Step the furnished kitchen](docs/kitchen-smoke.md) with the scene pack. Ten short steps check initialization, not task completion. |
| Send a command to a simulated robot | [Turn TIAGo Dual’s head](docs/tiago-smoke.md) in the kitchen and read back the joint angle. |

For development, see [how one observation moves through the harness](docs/recordings.md#follow-one-observation), [how to place an object](docs/portable-objects.md) and [how to prepare an asset revision](docs/assets.md#prepare-a-new-asset-revision).

[Why a cup can look right and still fail a drop test](workshop/docs/collision-and-timing.md) · [Developer checks and simulation prerequisites](docs/running.md)

## Licensing and credits

The [MIT License](LICENSE) covers project code. See [NOTICE](NOTICE) for task data and third-party materials and [media credits](MEDIA-CREDITS.md) for the animation and stills. The code license does not cover the media.

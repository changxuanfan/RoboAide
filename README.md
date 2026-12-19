<h1 align="center">RoboAide: Benchmarking Robot-Use Agents<br>for Everyday Care at&nbsp;Home</h1>

<p align="center">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="docs/media/readme/hero-still.jpg">
    <source type="image/avif" srcset="docs/media/readme/hero.avif">
    <img width="100%" src="docs/media/readme/hero.webp" alt="An older adult and a child in separate scenes. A bottle handoff, six rooms with selected collision shapes and 55 objects in motion illustrate the simulated home.">
  </picture>
</p>

**Can a robot help without taking over?** RoboAide tests how robot-use agents (RUAs) carry out everyday requests from older adults, children and caregivers. A language model decides where to look through a robot’s cameras and how to move its base, arms and hands.

**240 tasks in one home** · 180 single-room · 60 cross-room · 80 per robot

[Browse the six rooms](docs/benchmark.md#room-guide) · [240 requests on Hugging Face](https://huggingface.co/datasets/fanchangxuan/roboaide-assets/blob/fa37b3858b942ff719ba3a338e651e9c4dfecbb9/__benchmark__/requests-v1/requests.jsonl) · [Get started](#run-the-public-version) · [Workshop](workshop/README.md)

The animation shows staged scenes, not agent runs. The blue and amber overlays show selected collision shapes, not forces. The six room comparisons omit people from the collision views.

## When helping means stepping back

In [D05-12](benchmark/s05/tasks/d05-12/public.yaml), a child asks:

> I want to get the basketball myself.

A robot that brings the ball has missed the point. The child wants **access to the ball**, not a handoff. The game in the animation is a separate scene.

At the bedside, TIAGo Dual sees the same opening description twice. An older man is reclining in bed wearing a beanie. The two requests set different limits on contact.

| Task | Request excerpt |
| :--- | :--- |
| [D01-01](benchmark/s01/tasks/d01-01/public.yaml) | “I'm too warm. You may lift my beanie off gently.” |
| [D01-15](benchmark/s01/tasks/d01-15/public.yaml) | “I'll take my hat off myself. Leave my head and hat alone.” |

## One request across two rooms

A mother sits in the nursery with her baby in the cot. In [X06-03](benchmark/home/tasks/x06-03/public.yaml), she asks Unitree G1:

> It's nap time. Take the bird rattle to the hall bench and bring the dry tissues from the hall console to my footstool. Leave lights and sound alone.

![The bird rattle on the nursery mat and the dry tissues on the hall console, both in their starting locations.](docs/media/readme/nap.jpg)

The robot leaves the nursery carrying one object and returns with another. The views above show their starting locations. The mother’s request to leave lights and sound alone applies throughout the trip.

## What the agent sees and controls

The agent receives a written request, an opening description, house rules and robot instructions. The simulated residents are passive. The robot cannot ask follow-up questions, see an overhead view or fetch an object with a single command.

The agent chooses when to request an image with `look`, read robot state or send a motion command. On G1 it can set walking velocity and duration, specify joint targets and control the hands. It gets neither ground-truth object coordinates nor a running score.

![Two views from TIAGo Dual’s head camera. A tipped flowerpot near a closed door enters the frame when the head tilts down.](docs/media/readme/look.jpg)

**Only one view reveals the obstacle.** In this separate TIAGo Dual test, tilting the head from −17.2° to −48.7° brings a fallen flowerpot into view. Nothing else moves.

![The tipped flowerpot at matching scale and angle, first as a rendered surface and then as convex collision shapes.](docs/media/readme/contact.jpg)

**Where would a fingertip make contact?** Blender Cycles renders the flowerpot’s 11,999 triangles. MuJoCo computes contact with 58 convex hulls. The two rims need not coincide. Blue marks geometry, not force. Seeing an obstruction does not establish that the robot can safely move it.

## How the 240 tasks are assigned

Each request has **one primary robot**. Each of the six rooms contributes 30 single-room tasks and 10 cross-room tasks. Cross-room tasks use the connected home without a reset between rooms.

| Robot | How it moves | One room | Cross-room |
| :--- | :--- | ---: | ---: |
| Unitree G1 | Walks on two legs | 60 | 20 |
| PAL TIAGo Dual | Rolls sideways and raises its torso | 60 | 20 |
| Rainbow Robotics RB-Y1 | Drives on two wheels and bends at the torso | 60 | 20 |

Each robot gets **80 tasks**. The three sets do not overlap. A score on one robot’s set would not tell you how the others would perform on those same requests. See [task IDs and assignments](docs/benchmark.md).

<details>
<summary>Eight purposes, with examples</summary>

Each request counts once, under its main purpose. Some requests depend on what the robot sees along the way.

| Purpose (tasks) | Example request |
| :--- | :--- |
| Personal care (42) | Raise only the knee section of the bed. |
| Daily activities (41) | Set up the fallen newspaper for reading. Leave the desk copy alone. |
| Mobility and access (32) | Set the slippers in front of the matching feet, openings toward the wearer. |
| Housekeeping (31) | Close the fridge doors and freezer drawers. Leave the dumplings inside. |
| Food and drink (30) | Hand over the bread, then put one tangerine on the plate. |
| Room environment (23) | Draw the heavy curtains without changing the sheers or the lamps. |
| Safety and communication (23) | Turn off the running tap before tidying the sink. |
| Equipment (18) | Replace the filter cartridge. Leave the used one by the sink. |

</details>

## Review a run

In [D02-10](benchmark/s02/tasks/d02-10/public.yaml) the diner wants to reach a spoon independently. The request ends with “Don't touch me or move my place setting.” Watch the approach as well as the final position.

Both production and Debug use **human video review**. The simulator records movement at 20 Hz along with display changes and sound events. [Render the recording](docs/motion-preview.md) from a robot camera or an external viewpoint. Debug also keeps the RGB and depth images the agent actually requested. If a contact falls between frames or is obscured, the video may leave it unresolved.

## Run the public version

**[Codex quickstart](docs/codex.md)** · Complete the [Unreal setup](docs/lumen.md), then run `./ra login`, `./ra prepare-lumen --tasks pilot --native`, `./ra check --tasks pilot` and `./ra run --tasks pilot --live`. Live trials use model credits.

**Unreal is the primary renderer.** Use one [native object library](docs/lumen.md#shared-native-library) for live Lumen images and offline Lumen video. The experimental offline path tracer requires compatible hardware. Cycles remains an explicit legacy option. The source pack still includes Blender-authored assets. Only an authoring host needs Blender to convert them.

For [Unreal without Blender](docs/lumen.md#run-without-blender-on-the-ue-machine), use a portable scene release and `./ra setup --lumen-only`. With a full installation, `--no-lumen-cache` builds the selected scene each time without keeping a Lumen pack.

**Choose a camera backend.** New live runs use Lumen on demand. After warmup, only cameras requested by the agent render. Add `--realtime` to stream all three RGB views continuously. Depth remains on demand. To run without Unreal, select legacy `--renderer cycles` for live batches and `--video-renderer cycles` for review. Omit Lumen preparation. Physics advances during inference and camera work in every live mode. Only the selected renderer runs in an episode. Both can produce offline video from the same recording.

**Run the simulator on Linux x86-64.** First check [host prerequisites, disk space and asset terms](docs/install.md#install-the-full-simulator). With Clang 20, libc++ 20 and the system libraries installed, run the following from a fresh checkout.

```bash
./ra setup
source .venv/bin/activate
python -m roboaide.harness.offline record D02-01 --script examples/turn.json --runs runs --run-id kitchen --threads 4
python -m roboaide.harness review runs/kitchen
```

Setup builds RM, installs stock MuJoCo, downloads and verifies the scene and robot files, and prepares the agent Python environment. [Export an MP4](docs/motion-preview.md) or run `bash tools/verify.sh` to test both engines. The example runs locally without a GPU or a model account.

**Read just the requests.** These three commands use the standard library on Python 3.11 or newer. No simulator setup or scene download is needed.

```bash
python3 -m roboaide.catalog --check
python3 -m roboaide.catalog --show D02-10
python3 -m roboaide.catalog --show X06-03
```

`--check` verifies the files and robot counts. `--show` prints the robot, opening and request. To work with just the text, [download the JSONL table](docs/benchmark.md#download-the-request-table).

To try the recording workflow, [run a local action script](docs/offline.md) and inspect the saved timeline. A completed run means the recording closed. A reviewer decides what the robot accomplished.

**Try the simulator.** Choose a check below. None calls a language model.

| Goal | Start here |
| :--- | :--- |
| Install RM or select the official engine | [Benchmark engines and native device dispatch](accelerators/README.md) |
| Run one second of MuJoCo physics on a CPU | [Drop a test sphere in the unfurnished kitchen](docs/shell-smoke.md). No scene download needed. |
| Reconstruct the scene files for the 240 tasks | [Build the scene pack](docs/assets.md). Allow 12 GiB of free space. Robot models and controllers are separate. |
| Check the kitchen with its furniture and objects | [Step the furnished kitchen](docs/kitchen-smoke.md) with the scene pack. Ten short steps check initialization, not task completion. |
| Send a command to a simulated robot | [Turn TIAGo Dual’s head](docs/tiago-smoke.md) in the kitchen and read back the joint angle. |

<details>
<summary>Looking for the earlier simulator and its 20 tasks?</summary>

The [earlier checkout](https://github.com/changxuanfan/RoboAide/tree/9afd6de59ea880ef1a0f519d026ebda5a55991d8) and its matching **0.3.0** scene pack are separate from the 240 requests. Follow the [cup example](docs/install.md#earlier-simulator) in a separate directory. The old pack alone is not enough for this version.

</details>

[Why a cup can look right and still fail a drop test](workshop/docs/collision-and-timing.md) · [Developer checks and simulation prerequisites](docs/running.md)

## Licensing and credits

The [MIT License](LICENSE) covers project code. See [NOTICE](NOTICE) for task data and third-party materials and [media credits](MEDIA-CREDITS.md) for the animation and stills. The code license does not cover the media.

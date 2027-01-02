<h1 align="center">RoboCare: Benchmarking Robot-Use Agents<br>for Everyday Care at&nbsp;Home</h1>

<p align="center">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="docs/media/readme/hero-still.jpg">
    <source type="image/avif" srcset="docs/media/readme/hero.avif">
    <img width="100%" src="docs/media/readme/hero.webp" alt="An older adult and a child in separate scenes. A bottle handoff, six rooms with selected collision shapes and 55 objects in motion illustrate the simulated home.">
  </picture>
</p>

**Can a robot help without taking over?** RoboCare tests how robot-use agents (RUAs) carry out everyday requests from older adults, children and caregivers. A language model decides where to look through a robot’s cameras and how to move its base, arms and hands.

**120 tasks in one home** · 90 single-room · 30 cross-room · 40 per robot

[Browse the six rooms](docs/benchmark.md#room-guide) · [120 resident requests](benchmark/requests.json) · [Hugging Face dataset](https://huggingface.co/datasets/fanchangxuan/robocare-assets) · [Get started](#run-the-public-version) · [Validation](tools/validation/README.md)

The animation shows staged scenes. Blue and amber overlays identify selected collision shapes. The collision views omit people in the six room comparisons.

## When helping means stepping back

In [S05-07](benchmark/s05/tasks/s05-07/public.yaml), a child asks for help reaching a basketball.

> Can you make room for me to get my basketball out myself? I only need the closet door by the dollhouse open. The digger belongs in the basket. I'd like my hippo to stay put unless it's in my way. Then it can wait at the foot of my bed. Please leave me room to get the ball out.

The child wants to take the ball out independently. Watch how the robot leaves the closet and the space in front of it. The game in the animation is a separate scene.

## One request across two rooms

In [H06-01](benchmark/home/tasks/h06-01/public.yaml), a mother asks for help getting the nursery ready for a nap.

> The baby's just settling. Could you mask the noise with the white-noise machine before moving the little bird rattle off the mat? I want it easy to spot on the entry bench but well away from the nursery door. The bunny can stay. Please keep the rail up and don't reach over the baby.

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

Each request has **one primary robot**. Each of the six rooms contributes 15 single-room tasks and 5 cross-room tasks. All 120 requests load the connected home by default, including physics and Lumen visuals. The one-room label describes the scope of the request. Use [`--single-room`](docs/apartment-development.md) to load a furnished task room with simple adjoining spaces for S requests. H requests always use the connected home.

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

The [2027-01-03 release](https://github.com/changxuanfan/RoboCare/releases/tag/2027-01-03) uses MuJoCo 4.2.0. All 120 tasks run in the connected home by default. The optional `--single-room` flag loads standalone rooms for S tasks. Cross-room tasks always use the connected home.

### Browse the tasks

Use Python 3.11 or newer to [read the requests](docs/quickstart.md) or [export JSONL](docs/benchmark.md#export-the-request-table). This path needs only the source tree and the standard library.

```bash
./robocare.sh catalog --check
./robocare.sh catalog --show S02-10
./robocare.sh catalog --show H06-01
```

### Run the evaluation

On Linux, follow the [system requirements](docs/install.md#install-the-full-simulator). Setup reuses an installed Unreal 5.9 editor or offers to build the pinned source. To use an official Linux editor ZIP, pass `--ue-zip /path/to/editor.zip`. Setup makes no model calls.

```bash
./robocare.sh setup
```

Sign in to the model client before launching. **The following command uses model credits for all 120 tasks.**

```bash
./robocare.sh run --live
```

Setup verifies the [scene pack](docs/assets.md), builds the [shared Lumen library](docs/lumen.md#shared-native-library) and warms the cameras. Use `--assets-from` with a [matching local pack](docs/assets.md#build-offline). Keep the original checkout and assets with your recordings.

- **Try one task.** Use `./robocare.sh run --tasks pilot --live` for a three-minute trial after setup. See the [Codex guide](docs/codex.md) or the [Claude Code and Codex comparison](docs/paired.md).
- **Check without running.** Use `./robocare.sh plan` to inspect the selection, `./robocare.sh doctor` for host diagnostics or `./robocare.sh check` for preflight. Live runs perform preflight automatically.
- **Timing.** Physics advances at up to real time in 1 ms steps. The default limit is four hours per task from first handoff. Only the operator sees the limit. See [run settings](docs/running.md#public-run-settings).
- **Observations.** Lumen supplies RGB images on demand. Add `--realtime` to stream all three RGB views. Depth stays on demand. Agent Python runs offline with CPU tools and the robot description. The model client needs its own connection.

### Try scripted physics without a model

Complete the [system prerequisites](docs/install.md#install-the-full-simulator) first. Minimal setup skips Unreal and camera warmup. The following commands record and inspect a short kitchen turn.

```bash
./robocare.sh setup --minimal
source .runtime/venv/bin/activate
python -m robocare.harness.offline record S02-02 --script tests/fixtures/turn.json --runs runs --run-id kitchen --threads 4
python -m robocare.harness review runs/kitchen
```

Run `./robocare.sh verify` to check both engines. For video, complete full setup and [export an MP4](docs/motion-preview.md). Review uses the saved motion with Lumen or [experimental path tracing](docs/lumen.md#experimental-offline-path-tracing) on compatible hardware.

### More examples

| Goal | Start here |
| :--- | :--- |
| Install RM or select the official engine | [Benchmark engines and native device dispatch](accelerators/README.md) |
| Run one second of MuJoCo physics on a CPU | [Drop a test sphere in the unfurnished kitchen](docs/shell-smoke.md). No scene download needed. |
| Reconstruct the scene files for the 120 tasks | [Build the scene pack](docs/assets.md). Allow 12 GiB of free space. Robot models and controllers are separate. |
| Check the kitchen with its furniture and objects | [Step the furnished kitchen](docs/kitchen-smoke.md) with the scene pack. Ten short steps check initialization. |
| Send a command to a simulated robot | [Turn TIAGo Dual’s head](docs/tiago-smoke.md) in the kitchen and read back the joint angle. |

For diagnostics, follow [one observation through the harness](docs/recordings.md#follow-one-observation) or [check the installed assets](docs/assets.md#check-the-installed-pack).

[Why a cup can look right and still fail a drop test](tools/validation/docs/collision-and-timing.md) · [Repository map](docs/codebase.md) · [Developer checks](docs/running.md)

## Licensing and credits

The [MIT License](LICENSE) covers project code. The original task and scene data use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The complete external scene pack is limited to noncommercial use. See [NOTICE](NOTICE) for task data and third-party materials and [media credits](docs/media/credits.md) for the animation and stills. The code license does not cover the media.

[Software citation](CITATION.cff) · [Changelog](CHANGELOG.md) · [Releases](https://github.com/changxuanfan/RoboCare/releases) · [Contributing](docs/CONTRIBUTING.md) · [Code of conduct](docs/CODE_OF_CONDUCT.md) · [Security](docs/SECURITY.md)

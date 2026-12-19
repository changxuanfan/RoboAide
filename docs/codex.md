# Run the public catalog with Codex

From the checkout root on Linux, install the [host prerequisites](install.md#install-the-full-simulator) and [Codex CLI](https://learn.chatgpt.com/docs/codex/cli). Run `./ra setup` to build both engines and install the simulator. After `source .venv/bin/activate`, `roboaide` is an alias for the checkout's `./ra`. Use a fresh checkout for a new simulator revision. Keep previous installations to render or resume older recordings.

## Start without using a model

```bash
./ra verify
./ra login
./ra plan
./ra check
```

The suite uses the CLI's personal login and history by default. On a remote server, use `./ra login --device-auth`. To isolate sessions, run `./ra login --isolated --device-auth` and pass `--isolated` to check, run and resume. This puts credentials and sessions in `.cache/model_tools/codex`. Keep this directory private. Low-level batch YAML still defaults to the isolated login.

Plan checks the catalog and writes the resolved batch inputs to `out/plans/`. Check validates the local installation, agent Python worker, selected plans, login and model catalog. These steps send no model prompts. A model listing cannot guarantee that an account has remaining quota.

## Run one trial first

```bash
./ra run --tasks pilot --device cuda --live
./ra status --tasks pilot
./ra render --tasks pilot --device cuda --tail 2
./ra review --tasks pilot
```

The trial uses D02-06 and TIAGo Dual in a separate batch. It limits simulation plus model time to 180 seconds. Loading, rendering and physics computation can take much longer in real time. Use CPU rendering if your machine lacks a supported GPU. Codex model usage requires `--live` and may incur charges.

## Run all 240

```bash
./ra run --model gpt-6.2-sol --tasks all --live
./ra status
./ra resume --live
./ra render
./ra review
```

Resume is only needed after an interruption. Use the same selection, model, name, sample count, login and debug settings as the original run. One command processes the six rooms and HOME sequentially. Each model gets 80 requests on each of three robots. D06-22 and X01-01 use opening 01. A single room such as `--tasks s03`, a task ID such as `--tasks D06-22`, or `--tasks pilot` limits the selection. Single-task and pilot batches have separate names. Room selections share their corresponding full-suite batch. Pass the same selection when inspecting or exporting results.

- The default model is `gpt-6.2-sol`. Use `--name experiment1` to separate different configurations of a model. Batches freeze their inputs. A new batch name is required to change the observations or simulation budget.
- By default one episode runs at a time with four MuJoCo helpers where pooling is available. Set `--threads 1` to disable the pool. The default GPU selection prefers the most free memory, subject to a numeric CUDA device mask. Automatic mode chooses CPU if no visible card has 18 GiB free. This estimate cannot guarantee a particular scene fits.
- `--jobs auto` requests at most one episode or video per available GPU with a CPU budget for each. You may choose a smaller count via `--jobs N`. Use `CUDA_VISIBLE_DEVICES=0,1` to limit placement. Concurrent episodes can consume more model credits. Check host RAM and other GPU users before increasing parallelism.
- The default 6 Cycles samples preserve the observation preset. For faster experiments try `--samples 3` on a separate batch. Lower samples can hide fine detail. The choice is recorded. `--device cuda` and `--device optix` request different GPU backends. Benchmark them on your workload. Device choice for rendering is independent of the recorded physics.
- The simulator queues exposure measurements during setup. Before allowing the robot session to start it waits for Blender and primes the actual head view at the settled or recovered pose. No image is handed to the agent until requested. A different pose, view, display state or lens requires its own work. A cold GPU kernel build can take minutes. A quiet journal during that time is expected.
- Live tool output includes progress every 30 seconds. An interrupted batch can be resumed after fixing the cause. Sealed episodes are verified and skipped. Tasks that exhaust their budget can also be sealed. No automatic scoring runs.

To use the optional asynchronous Lumen camera, follow [Lumen setup and limits](lumen.md), run `./ra prepare-lumen --tasks pilot`, then `./ra run --tasks pilot --realtime --live`. Use the same renderer on resume. Preparation does not start the model.

## Review

Each batch under `runs/` contains a manifest, an index and a tar per recorded episode. Use `--debug` on run to retain requested RGB and depth files. The public catalog requires a nonempty dev section even when using minimal recording.

`./ra render` exports completed recordings to `out/videos/` at 20 fps. The exporter checks archive hashes, shares temporary Blender libraries per worker and skips matching complete exports. A single Motion archive covers the full episode, including display changes. Recovery snapshots are temporary. No new model calls are made. Use these options independently of the online observation settings.

```bash
./ra render --tail 2 --samples 2
./ra render --camera follow --jobs auto
./ra render --tasks s02 --view 1.6 3.4 2.1 3.2 2.1 1.0
./ra review --mark D02-06
```

Cycles is the default video renderer. For a single archive use `./ra render --recording path/to/episode.tar`. With [Lumen installed](lumen.md), prepare the archive once using `./ra prepare-lumen --recording path/to/episode.tar`. Then add `--video-renderer both` to the render command to reconstruct the same recordings with Cycles and Unreal. Use `--renderer lumen` to select a batch collected with the experimental online camera.

The default view follows the head camera. A third-person follow view can pass behind walls or equipment. Choose a fixed external view or inspect the full video when a clip is ambiguous. Marking a recording as reviewed writes a local marker keyed by archive digest. It never changes the sealed recording. A `done` call only means the agent stopped. Review also lists rejected tool calls, including rejected reports.

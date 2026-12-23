# Run the public catalog with Codex

The catalog has 90 single-room and 30 whole-home requests. Each of the three robots gets 40. Both standard and Debug runs are reviewed by a human from video. The 120 requests are registered as calibration tasks, so their frozen configurations show `formal: false` even with standard recording. This flag describes task eligibility. It does not select Debug or start a scorer.

## Prepare a fresh machine

```bash
git clone --branch main https://github.com/changxuanfan/RoboAide.git
cd RoboAide
```

Read the [Linux requirements and installation steps](install.md#install-the-full-simulator). Supply [Unreal Engine and a Vulkan GPU](lumen.md) for cameras and video. Install [Codex CLI](https://learn.chatgpt.com/docs/codex/cli) and make sure `codex` is on your PATH. Replace the editor path below. Run from the checkout root.

```bash
git rev-parse HEAD
./ra catalog --show S02-02
./ra setup
./ra verify
./ra setup-lumen /path/to/UE/Engine/Binaries/Linux/UnrealEditor
./ra login
./ra plan --tasks all
./ra prepare-lumen --tasks pilot --native
./ra check --tasks pilot
```

These steps send no model prompts. Plan writes YAML under `out/plans/`. Check validates the installation, Agent Python environment, selected plans, login, model listing and coverage of an installed library. Account quotas can still run out. For CPU-only machines use the [scripted physics example](offline.md) or [portable scene preparation](lumen.md#portable-inputs).

The default is `gpt-6.3-astra` through the CLI's personal login. Personal login honors `CODEX_HOME` during checks and runs. Isolated login uses the checkout's private directory even when `CODEX_HOME` is set. For remote login use `./ra login --device-auth`. To keep sessions separate, use `./ra login --isolated --device-auth` and pass `--isolated` to check, run and resume. Keep `.cache/model_tools/codex` private. Low-level batch YAML defaults to the isolated login.

## Run one trial first

**Live runs consume model credits.** Only start one if you intend to authorize this usage. Camera prewarm completes before the agent receives the task.

```bash
./ra run --tasks pilot --live
./ra status --tasks pilot
./ra render --tasks pilot --tail 2
./ra review --tasks pilot
```

The pilot uses S02-02 with TIAGo Dual in a separate batch. It ends when either simulated time or model time reaches 180 seconds, or when the agent stops. Total elapsed time includes initialization, physics and tool work and can be longer.

## Run all 120

Prepare the library before splitting the machine into smaller worker allocations. See [first-start costs and cache placement](lumen.md#timing-and-storage). For an independent physics check without model calls, run `.venv/bin/python tools/verify_physics.py --tasks all --jobs 4` after setup. It compares the assigned openings under both engines, then exits without starting an editor.

Extend the [native library](lumen.md#shared-native-library) to cover all openings first. By default the suite finds it in `out/lumen-library`. For another location supply `--lumen-assets DIR` on check, run, resume and render. To bypass the library, use `--no-lumen-cache`.

```bash
./ra prepare-lumen --tasks all --native --jobs auto
./ra check --tasks all
./ra run --tasks all --live
./ra status
./ra render --jobs auto
./ra review
```

The launcher takes the six rooms and HOME in sequence. One episode runs at a time by default. To limit a run, select a room with `--tasks s03`, the connected home with `--tasks home`, or one request with `--tasks S06-04`. All openings use ordinal 0. A room shares its full-suite batch. Single requests have their own batch names.

- **Interruptions.** Use `./ra resume --live` with the same selection, model, name, login and observation settings. Repeat `--isolated` if you used it at launch. A batch keeps its original login mode. Keep the original checkout, library and Codex session. Resume verifies and skips sealed recordings. Resume a batch through its launcher, including when only one episode is unfinished. An unsealed episode can resume from its [rolling snapshot and committed calls](recordings.md#interruption-recovery). A reconnecting tool gets the original reply for a committed call with the same key, even if another request arrived in between.
- **Observations.** Lumen captures requested views on demand. Use `--realtime` to stream all three RGB views. Both modes advance physics during model thinking. Depth is calculated on demand.
- **Archives.** Standard removes requested camera files after sealing. Debug keeps the requested RGB and depth. Use `--debug` consistently. Debug and streaming get distinct default batch names. Repeat custom options including `--model` and `--name` when inspecting and exporting a batch.
- **Parallelism.** `--jobs auto` allows at most one worker per visible GPU within the CPU budget. Explicit counts such as `--jobs 3` can share GPUs during live episodes. Placement allows 8 GiB of free VRAM per shared worker as an estimate. Check peak host RAM, VRAM and [single-camera latency](lumen.md#measure-one-camera-request) on a pilot first. Compare models at the same CPU allocation and GPU concurrency. The suite requests three physics helpers by default, in addition to the thread running the episode. Only eligible work uses the helpers. Use `--threads 1` to disable that pool. A batch spaces model launches by at least one second.
- **GPU selection.** Restrict cards with `CUDA_VISIBLE_DEVICES=3,5` or a comma-separated list of NVIDIA GPU UUIDs. The renderer and Agent Python share the card assigned to each episode. Inside Agent Python that card is `cuda:0`, and memory estimates describe that same physical card. In low-level batch YAML, omit `machine.gpu` to inherit the visible list or supply physical NVIDIA indices within that list. An empty mask or `-1` disables GPU access.

## Reproduce a timed load test

Use fresh names for each trial. Give one task ID per concurrent client, including repeated IDs for independent copies. Prepare the full native library before starting. These commands show placement only. **Adding `--live` starts billable sessions.** Run each stage separately and check its summary and peak memory before increasing concurrency. The reference machine has eight 40 GiB GPUs. The last stage shares GPUs.

```bash
.venv/bin/python tools/benchmark_load.py --name trial5 --seconds 120 \
    --tasks S02-02 S02-02 S02-02 S02-02 S02-02

.venv/bin/python tools/benchmark_load.py --name trial10 --seconds 600 \
    --tasks H04-01 S01-04 S03-05 S02-02 S04-02 S06-04 S05-02 S01-10 S04-08 S06-02

.venv/bin/python tools/benchmark_load.py --name trial20 --seconds 1800 \
    --tasks H05-01 H03-03 H04-02 S01-03 S01-13 S01-06 S02-14 S02-07 S02-13 S03-09 S03-08 S04-10 S04-09 S04-08 S05-10 S05-07 S05-12 S06-05 S06-09 S06-04
```

The launcher staggers warmup, waits for every camera, then starts one CLI at a time at least one second apart. Wall time starts separately for each client at handoff. A call already in progress may finish after the limit. A voluntary stop can shorten a trial. Inspect `runs/trial5/summary.json` and the per-slot archives. These tests measure system load. They do not measure task success.

## Review

For a timed load test, render an individual archive directly. Replace the slot and file name below with those from the summary. Suite commands such as `./ra render` use the separate batches created by `./ra run`.

```bash
.venv/bin/python tools/motion_preview.py runs/trial5/slot-00-s02-02/s02-02__tiago_dual__agent__00.tar \
    out/trial5-first --mp4 --lumen-assets out/lumen-library
```

Each batch in `runs/` holds a manifest, an index and a tar per sealed episode. `./ra render` produces 20 fps video in `out/videos/` from the entire Motion timeline, including recorded display changes. It verifies matching exports before skipping them. No model is called and physics does not need to be rerun.

The 20 fps rate describes playback. Export can be slower than playback when changing poses require repeated clothing fits. Keep the original recording and [resume a long export](motion-preview.md#resume-long-mp4-exports) using the same settings. Check out the recorded revision in a separate directory if your active simulator has changed since the run.

```bash
./ra render --tail 2
./ra render --camera follow --jobs auto
./ra render --tasks s02 --view 1.6 3.4 2.1 3.2 2.1 1.0
./ra review --mark S02-02
```

Use `./ra render --recording path/to/episode.tar` for a single archive. The default follows the head camera. A third-person view can pass behind walls. Use an external view to inspect ambiguous actions. Experimental [path tracing](lumen.md#experimental-offline-path-tracing) requires compatible hardware.

A `done` call means the agent stopped. A time-limited episode can also be sealed. The review command lists rejected calls and records manual review markers by archive digest without changing the recording.

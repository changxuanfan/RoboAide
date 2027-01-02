# What to keep after a run

Before sealing and on review, the verifier compares the journal, Motion timeline, reported simulation duration, elapsed wall time and image counters. It checks the mean step time against the reported step wall time with both rounding precisions. The clock samples come from the same host. These checks detect inconsistencies but cannot authenticate a host or reconstruct the latency distribution from a mean. Keep separate step traces for percentile measurements.

See [cross-build video review](motion-preview.md#check-a-different-installation) for read-only export via `--compatible`. Keep the complete recording for review. Recovery still checks the original runtime.

[中文记录与恢复说明](recording-inventory-zh.md)

Production and Debug both record a 20 Hz timeline for human review. The same physical scene, tool responses, task timeout and recovery policy apply to both. Use `--debug` when the reviewer also needs the camera files returned to the agent. Camera requests can be seconds apart, even though the motion record has 20 samples per second.

| Finished file | Production | Debug | Contents |
| --- | --- | --- | --- |
| `manifest.json` | Yes | Yes | Task, opening, configuration, engine and source fingerprints |
| `motion.bin` | Yes | Yes | Positions, rotations and motion capture poses |
| `log.jsonl` | Yes | Yes | Actions, retained Python, call results in brief, sound events and display changes |
| `result.json` | Yes | Yes | Termination reason, timing, instability information and file hashes |
| `cameras.zip` | No | If requested | Original RGB JPEGs and compressed depth frames |

A completed recording can also be [sealed in a tar](../robocare/harness/records.py) for a batch. The log and motion are gzip-compressed inside it. Keep the matching source, native libraries, controllers and assets available for rendering. Rendered video is a separate output and can be regenerated.

Finalization clears the local render cache directory from the manifest. Tar members use relative names, neutral ownership and zero modification times. Debug camera ZIP entries use a fixed timestamp. Episode creation time, durations and simulation timestamps remain available. Review agent source and custom task text before sharing, since their content is preserved.

## Follow one observation

1. The [suite](../tools/suite.py) selects a public request, its robot and an opening. The [runner](../robocare/harness/runner.py) records the configuration, then starts the simulator and model tool as separate processes.
2. The [robot bridge](../robocare/harness/agent/tool_server.py) forwards a tool call over a local socket. If the simulator restarts, the bridge retries a pending call with the same identifier. The [episode](../robocare/harness/episode.py) journals the command and simulation step.
3. The robot controller and devices update the world. For RGB, the [Lumen bridge](../robocare/render/lumen.py) sends scene updates over a Unix socket. Pixel buffers use a shared mapping, first in shared memory and otherwise in a local temporary file. Live observations do not read back the Motion file.
4. A normal `look` renders the requested views. With `--realtime`, the three mounts share a scene update and retain the latest completed set. Requested images are copied into the agent workspace. Depth is a separate on-demand operation. Above 10 GiB of logical workspace data, Agent Python can read and delete files but cannot create or modify them. Delete unneeded images or temporary files to restore writes on a subsequent call. Debug camera originals are kept outside the workspace.
5. Before final cleanup, the recorder checks the terminal call, timeline and final pose. Debug uses the committed camera list to finish the archive even after an interrupted finalization. A damaged committed journal stops recovery and leaves the working files available for inspection.

The simulator keeps running during live model turns. Offline video uses the recorded poses and display changes. Differences in camera timing, exposure or accumulated lighting can change pixels. Use the Debug camera archive for the original observations.

## Motion and visible state

The solver advances by 1 ms. Motion records the opening, then a sample every 50 steps and the final valid pose when it falls between samples. Timestamps are derived from the opening time and the integer step count. For older records, readers tolerate the accumulated clock rounding error within a quarter of one physics step. A divergent step can end the run before the next sample. The receipt records the reason. Video timing is independent of the number of images requested by the agent.

* A key frame stores all `qpos`, `mocap_pos` and `mocap_quat` components as little-endian float32. The next key is due after 600 simulated seconds.
* Deltas store a uint32 index and a float32 value for each component that differs from its last saved value by more than 0.0001 in that component's units. The last saved value is the comparison point even across many skipped changes.
* The first display sample holds the current outputs. Later rows carry changed and removed channels only. These cover light emission, visibility, screens, eyes and liquid geometry. When the set and order of liquid shapes are stable, a sparse change can update just the affected fields. Changes in layout write the full list. Nonfixed heat nodes are recorded to 0.1 °C. Sound events carry their own timestamps.
* Each frame has a length and checksum. File validation also checks timestamps, finite coordinates, delta indices and the terminal call.

The reconstruction does not recover a per-step contact graph, force peaks or every transient between samples. The file verifier can flag a broken stream. It cannot certify that every collision behaved correctly.

## Interruption recovery

The first handoff writes the same start time to two small files bound to the episode manifest. Recovery accepts a surviving copy. Conflicting records, a changed manifest, or loss of both copies after a recorded handoff stop recovery before the journal is rewound. Both files are removed after sealing.

During a run the workspace, full replies and live recovery data remain available. After five minutes of wall time, the next idle step or completed call with simulation progress can atomically replace `resume.bin`. A long in-flight call can defer this boundary. The previous file stays in place until its replacement has been written and verified. This is separate from motion key frames.

For shorter recovery gaps, use `--set checkpoint_every_s=0`. Each eligible call that advances physics then replaces the single snapshot, even if it advances many steps. Reading state alone does not trigger a save. The journal and 20 Hz motion keep their full history. This setting adds synchronous work to each such call. The default interval is 300 seconds in both modes.

Continuous live recordings carry `clock=continuous`. The journal stores the exact control step and the number of physics steps during blocking operations. Replaying those gaps never executes agent Python again. Time since the last committed boundary can be lost. Re-observe the world after an interruption.

An idle save also commits the step number, charged model time and state hash to the journal. If the snapshot cannot be restored, recovery replays the committed calls and any remaining idle steps. A mismatch at that boundary stops recovery and preserves the records.

Debug checks camera paths against the delivered replies. A temporary checksum binds the list of captured files while the log is compacted. If the camera ZIP needs rebuilding, the recorder verifies the list and original inputs before deleting anything.

A standalone motion writer can repair a partially appended final frame.
If a complete frame fails its checksum, has an invalid shape, contains
nonfinite values or goes backwards in time, the writer refuses to append
and leaves the source intact. Inspect the original before attempting
recovery. A readable prefix alone cannot certify a complete episode.

Only resume trusted local runs using the matching executable environment. Recovery restores simulator, robot, device and episode state, then processes the committed calls after the snapshot. A missing or rejected snapshot can require going back to the opening. Normal video review never uses this path. Finishing the run removes recovery files and the live workspace.

## Agent code and outputs

The action journal keeps the agent's Python source by hash, repeated references and eligible helper files. It retains execution status and available error type. A failed Python call can include up to 512 UTF-8 bytes from the last eligible stderr line. A failed tool call can retain a short error. Normal output, full replies, model sessions, intermediate images, third-party packages and working files are excluded from the final record. The reply hash cannot reconstruct a reply.

## Inspect a recording

```bash
python -m robocare.harness review runs/kitchen
python tools/recording_size.py runs/kitchen
```

The first command accepts a completed directory or sealed tar. The second counts files, frame types and bytes in a directory. Use [video review](motion-preview.md) to see what happened.

## Compare timing across runs

`./robocare.sh review` reports `timing` using the existing journal. Each simulation step spans 1 ms. For a continuous run, `steps` splits that time into intervals between calls (including initial and final idle time), steps taken while a tool waits for blocking work such as an image, other steps inside calls, and any intervals with insufficient timing metadata. All four counts add up to `sim_steps`.

`model_s` reports charged model time. `loop_s` measures wall time in the simulator loop. These intervals overlap. A busy machine can advance fewer simulation steps during the same model delay. Match task, opening, clock mode, renderer, engine, CPU allocation and concurrent jobs when comparing runs. Record GPU assignments and report the observed step counts alongside the timing. A resumed episode can include replay costs in its loop time.


## End reasons

Three questions are answered separately. The recording says how the run ended. A technical check says whether the trial is valid. A person decides from the video whether the task succeeded.

| Recorded reason | How the run ended | Next step |
|---|---|---|
| `done` | The agent said it was finished | Review the video |
| `blocked`, `unsafe` | The agent gave up or stopped for safety | Review the video |
| `agent_stopped` | The agent stopped without calling `done` | Review the video |
| `timeout` | The deadline passed | Review the video |
| `sim_unstable` | The physics diverged | Find the cause first |
| `agent_crash`, `agent_protocol`, `agent_timeout` | The client or its connection failed | Find the cause first |

The first four rows are valid trials, including those that failed. For the others, rerun the same opening only after confirming a fault in the simulator, the client or the host. The robot's own actions can also lead to an unstable state.

`done` needs an explicit `outcome`. A call without one is refused and the episode continues. A normal text-only reply ends the episode unless the robot has an outstanding asynchronous result. In that case the harness waits for the first result and returns it to the same session. It never issues a motion on the agent’s behalf. Acknowledged results do not cause another turn. Explicit termination, refusal and the task deadline take precedence.

The receipt and review separate the agent’s declaration (`agent_outcome`) from the termination reason. `pending_actions` and `holding_actions` list finite work and persistent modes at termination. These lists can include individual batch members. `action_deliveries` counts automatic deliveries, independently of crash recovery. These fields do not assign a task grade.

For `agent_stopped`, `review` adds `stop_detail` when an API model or a script ended the run: `model_end_turn` (replied without a tool call), `model_refusal`, `model_max_tokens` (output cut off three times), `max_turns` or `script_end`. It is empty for command-line clients.

New receipts store `efficiency.elapsed_s` from first handoff to termination. Review also accepts the legacy `budget_used_s` metric for old recordings. Keep the matching code and assets for physics replay.

## Reading performance counters

`python -m robocare.harness review RUN_OR_TAR` verifies the recording and reports the following diagnostics.

- Continuous runs record `perf.target_wall_us_per_step` and `perf.pacing`. The live loop duration (`live_s`) includes actual limiter waits (`sleep_s`). For steps whose work exceeds 1 ms, `slow_s` sums full work durations and `excess_s` sums only the excess. Work includes device updates, frame recording and stream submission. The nested `realtime_factor` divides live simulated time by live loop duration, excluding replay. The top-level ratio includes replay. Neither measures time outside the stepping loop.
- `perf.step_ms` is mean backend step time. `perf.live_steps` holds the measured count and nearest-rank P90 and P99 in milliseconds, rounded to microsecond bins. Recovery restores the histogram at the snapshot and excludes replayed steps. The mean uses the full loop's backend timing, including replay. Neither includes loop pacing, model calls or rendering. Review checks that the step time fits inside the loop time and that the recorded percentile tails fit inside the step time. These checks cannot authenticate a timing source.
- `perf.images` reports delivery count, time and backend. Continuous cameras also report stream metrics.
- `tools.failed_by_tool` counts explicit negative responses. Use the compact call journal for individual failure details. In `recovery`, `crashes` and `resumes` count simulator events. `client_pauses` counts failed model sessions reported by the supervisor. `client_restarts` counts recorded client launches after the first, including fresh sessions. A client can restart while the simulator keeps running.
- `model_usage` accumulates reported CLI usage across retries and resumed launches. Missing reports yield `null`. New CLI records include a `status` of `complete` when terminal counts were available for all segments, or `partial` when only some counts could be recovered. Older records may lack this field. Codex counts completed turns under `requests`. Claude Code counts observed request IDs. The cache read fraction is cached input divided by total input. Claude reports cache reads and writes separately from uncached input. Codex includes cached tokens in input.
- The termination reason records how the run ended. Review the video for the task verdict.

## Export batch metrics

Run `./robocare.sh review --config docs/examples/evaluation.yaml --summary summary.json` from the checkout, using the same configuration as your run. Pick a new file each time. This checks sealed recordings, counts selected and recorded tasks separately, and includes their archive hashes, sizes, timings, tool failures, model usage when available, and manual review status. It omits dialogue, images and host paths. The export preserves the batch and requires a new output file. During a run, `./robocare.sh status` can display the last complete entry while an append is in progress. If review reports an incomplete index or an unindexed archive, let the active writer finish. For an interrupted batch, resume with the original settings. Resume verifies the sealed files before it repairs the index and may continue pending tasks using model credits.

A `done` termination means the agent stopped. The review flag records that someone inspected a recording. Record task outcomes separately against the archive hashes.

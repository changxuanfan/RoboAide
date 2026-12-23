# What to keep after a run

See [cross-build video review](motion-preview.md#check-a-different-installation) for read-only export via `--compatible`. Keep the complete recording for review. Recovery still checks the original runtime.

[中文记录与恢复说明](recording-inventory-zh.md)

Production and Debug both record a 20 Hz timeline for human review. The same physical scene, tool responses, time limits and recovery policy apply to both. Use `--debug` when the reviewer also needs the camera files returned to the agent. Camera requests can be seconds apart, even though the motion record has 20 samples per second.

| Finished file | Production | Debug | Contents |
| --- | --- | --- | --- |
| `manifest.json` | Yes | Yes | Task, opening, configuration, engine and source fingerprints |
| `motion.bin` | Yes | Yes | Positions, rotations and motion capture poses |
| `log.jsonl` | Yes | Yes | Actions, retained Python, call results in brief, sound events and display changes |
| `result.json` | Yes | Yes | Termination reason, timing, instability information and file hashes |
| `cameras.zip` | No | If requested | Original RGB JPEGs and compressed depth frames |

A completed recording can also be [sealed in a tar](../roboaide/harness/records.py) for a batch. The log and motion are gzip-compressed inside it. Keep the matching source, native libraries, controllers and assets available for rendering. Rendered video is a separate output and can be regenerated.

Finalization clears the local render cache directory from the manifest. Tar members use relative names, neutral ownership and zero modification times. Debug camera ZIP entries use a fixed timestamp. Episode creation time, durations and simulation timestamps remain available. Review agent source and custom task text before sharing, since their content is preserved.

## Follow one observation

1. The [suite](../tools/suite.py) selects a public request, its robot and an opening. The [runner](../roboaide/harness/runner.py) records the configuration, then starts the simulator and model tool as separate processes.
2. The [robot bridge](../roboaide/harness/agent/tool_server.py) forwards a tool call over a local socket. If the simulator restarts, the bridge retries a pending call with the same identifier. The [episode](../roboaide/harness/episode.py) journals the command and simulation step.
3. The robot controller and devices update the world. For RGB, the [Lumen bridge](../roboaide/render/lumen.py) sends scene updates over a Unix socket. Pixel buffers use a shared mapping, first in shared memory and otherwise in a local temporary file. Live observations do not read back the Motion file.
4. A normal `look` renders the requested views. With `--realtime`, the three mounts share a scene update and retain the latest completed set. Requested images are copied into the agent workspace. Depth is a separate on-demand operation.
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

During a run the workspace, full replies and live recovery data remain available. After five minutes of wall time, the next idle step or completed call with simulation progress can atomically replace `resume.bin`. A long in-flight call can defer this boundary. The previous file stays in place until its replacement has been written and verified. This is separate from motion key frames.

For shorter recovery gaps, use `--set checkpoint_every_s=0`. Each eligible call that advances physics then replaces the single snapshot, even if it advances many steps. Reading state alone does not trigger a save. The journal and 20 Hz motion keep their full history. This setting adds synchronous work to each such call. The default interval is 300 seconds in both modes.

Continuous live recordings carry `clock=continuous`. The journal stores the exact control step and the number of physics steps during blocking operations. Replaying those gaps never executes agent Python again. Time since the last committed boundary can be lost. Re-observe the world after an interruption.

An idle save also commits the step number, charged model time and state hash to the journal. If the snapshot cannot be restored, recovery replays the committed calls and any remaining idle steps. A mismatch at that boundary stops recovery and preserves the records.

Debug checks camera paths against the delivered replies. A temporary checksum binds the list of captured files while the log is compacted. If the camera ZIP needs rebuilding, the recorder verifies the list and original inputs before deleting anything.

Only resume trusted local runs using the matching executable environment. Recovery restores simulator, robot, device and episode state, then processes the committed calls after the snapshot. A missing or rejected snapshot can require going back to the opening. Normal video review never uses this path. Finishing the run removes recovery files and the live workspace.

## Agent code and outputs

The action journal keeps the agent's Python source by hash, repeated references and eligible helper files. It retains execution status and available error type. A failed Python call can include up to 512 UTF-8 bytes from the last eligible stderr line. A failed tool call can retain a short error. Normal output, full replies, model sessions, intermediate images, third-party packages and working files are excluded from the final record. The reply hash cannot reconstruct a reply.

## Inspect a recording

```bash
python -m roboaide.harness review runs/kitchen
python tools/recording_size.py runs/kitchen
```

The first command accepts a completed directory or sealed tar. The second counts files, frame types and bytes in a directory. Use [video review](motion-preview.md) to see what happened.

## Compare timing across runs

`./ra review` reports `timing` using the existing journal. Each simulation step spans 1 ms. For a continuous run, `steps` splits that time into intervals between calls (including initial and final idle time), steps taken while a tool waits for blocking work such as an image, other steps inside calls, and any intervals with insufficient timing metadata. All four counts add up to `sim_steps`.

`model_s` reports charged model time. `loop_s` measures wall time in the simulator loop. These intervals overlap. A busy machine can advance fewer simulation steps during the same model delay. Match task, opening, clock mode, renderer, engine, CPU allocation and concurrent jobs when comparing runs. Record GPU assignments and report the observed step counts alongside the timing. A resumed episode can include replay costs in its loop time.

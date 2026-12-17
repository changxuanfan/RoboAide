# What to keep after a run

**Keep interrupted online runs intact.** Resume only from trusted local files. Keep the original folder or verified archive when finished. [Offline v2](offline.md) is a separate format.

| File | Online episode | Offline `record` (v2) |
| --- | --- | --- |
| `manifest.json` | Task, opening, robot, settings and versions | Also flags capture mode and indexes poses |
| `log.jsonl` | Calls, arguments, replies, timing, state hashes, events and image metadata | Arguments, timing, state hashes and **reply hashes**, not raw replies |
| `motion.bin` | Joint and motion-capture poses (default: compact) | Compact poses, including endpoints |
| `result.json` | Grade, diagnostics and hashes of the three files above | Absent |
| `recording.json` | Absent | Receipt with sizes and hashes of the first three files |
| `workspace/` | Agent configuration, generated files and requested observations | Not required for review; no RGB or depth capture |
| `model_session/` | May contain a Claude Code session copy; none created for Codex | Absent |

Online checkpoints rotate between `checkpoint.bin` and `checkpoint.prev.bin`. By default, the harness saves at startup, then at the first counted call ending at least five simulated seconds after each save. Finalization removes the checkpoints and moves the last 64 KiB of `process.log`, if present, into `log.jsonl`. V2 cannot resume.

## What did the robot see?

Online images are saved on request under `workspace/images/`:

- RGB: `0001_<camera>.jpg`. One call can request more than one camera.
- Depth: `depth_0001_<camera>.npy`. Values are float32 metres along the optical axis, with NaN for missing pixels.

The two counters start at 1 and advance independently across cameras. **Matching numbers do not mean matching views or times.** Match each file to its logged call, path and camera. RGB timestamps are relative to the episode; depth timestamps use the simulator clock, which can include initial settling. The CLI bridge can send JPEGs alongside replies. TIAGo's `laser_scan` returns angles and ranges in the reply, not a depth file.

Batch archives keep the raw NPY files by default. [Quantized depth archives](depth-archive.md) are optional for new development batches. They change storage at sealing, not live depth or LiDAR readings.

## What can I verify?

- **Online replay** uses the manifest, complete log and result with matching code, assets and dependencies. It reruns physics and compares state hashes and selected grade fields without calling the model or reading saved images. Check `scene_changed` separately. A match does not verify images, replies or task success.
- **V2 review** needs the manifest, log, motion and receipt. It checks integrity and inspects poses without scoring. Use `grade --replay` for physics and task evaluation.

Keep `motion.bin` for pose review. Compact motion samples at 10 Hz plus endpoints and stores changes between keyframes. Even the optional online `fine` setting (30 Hz) can miss brief contacts. Neither is video or a continuous force trace.

## Measure storage

On Linux, point `run` at one directory or archive. These commands only read disk usage:

```bash
run='runs/example'
du -sh -- "$run"                         # allocated space
du -sb -- "$run"                         # apparent bytes
du -ah --max-depth=1 -- "$run"           # breakdown for a directory
```

A batch uses `runs/<batch>/` by default. Keep `batch.json` (configuration), `index.jsonl` (episode results, archive sizes and SHA-256 hashes) and each original `.tar`.

Each episode starts in `<task>__<robot>__<model-key>__NN/` (`NN` starts at `00`). The harness appends to `log.jsonl` and `motion.bin` as it runs. Sealing creates a sibling `<task>__<robot>__<model-key>__NN.tar` with `log.jsonl.gz` and `motion.bin.gz` inside. There is no second compression pass over the tar. Allow space for both copies, including workspace files. The batch runner checks the archive before removing the episode directory.

**Keep records private.** Codex CLI manages its own session files. The harness does not copy them into new runs, but may log the session ID and usage. Existing archives are unchanged. Direct API runs may save `workspace/conversation.json`. Archive checks do not guarantee that private text or images have been removed.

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

Keep `workspace/images/` with the online log. Camera requests save JPEGs; depth requests save float32 NPY arrays in metres along the optical axis, with NaN for missing pixels. The log stores paths and metadata; the CLI bridge can also send JPEGs. TIAGo's `laser_scan` returns angles and ranges in the reply, not a depth file.

The [depth archive tool](depth-archive.md) makes separate, lossless copies by default. With `--quantize`, specify `--role head` for **1 cm** or `--role wrist` for **1 mm**. This manual step leaves live depth, LiDAR and originals unchanged.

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

Keep `batch.json`, `index.jsonl` and each original `.tar` in the batch folder (default `runs/<batch>/`). The index records archive sizes and SHA-256 hashes. Only the log and motion are gzipped. Workspace files and any Claude Code session copy also take space. Sealing creates a second copy; the batch runner verifies it before removing the episode directory.

**Keep records private.** Codex CLI manages its own session files. The harness does not copy them into new runs, but may log the session ID and usage. Existing archives are unchanged. Direct API runs may save `workspace/conversation.json`. Archive checks do not guarantee that private text or images have been removed.

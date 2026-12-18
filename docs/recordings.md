# What to keep after a run

**New production runs defer scoring until [offline replay](#score-a-production-recording).** The agent can read its RGB and depth observations during the run. A completed minimal episode keeps four core files. A batch packs them into one tar with compressed log and motion members. Standalone runs keep the four files in their directory.

**Keep interrupted online runs intact.** Resume only from trusted local files. Keep the original folder or verified archive when finished. [Offline v2](offline.md) is a separate format.

| File | Online episode | Offline `record` (v2) |
| --- | --- | --- |
| `manifest.json` | Task, opening, robot, settings and versions | Also flags capture mode and indexes poses |
| `log.jsonl` | Replay arguments, reply hashes, simulation timing, state hashes, visual changes, Agent Python and end reason. Debug also keeps events and scoring history | Arguments, timing, state hashes and **reply hashes**, not raw replies |
| `motion.bin` | 20 Hz joint and motion-capture poses, including endpoints | Same 20 Hz poses and endpoints |
| `resume.bin` | Temporary online recovery state, removed during finalization | Absent |
| `result.json` | Recording receipt or Debug grade, diagnostics and hashes of manifest, log and motion | Absent |
| `recording.json` | Absent | Receipt with sizes and hashes of the first three files |
| `workspace/` | Temporary agent configuration, generated files and requested observations | Not required for review; no RGB or depth capture |
| `model_session/` | Absent from minimal archives | Absent |

At completion the minimal writer replaces responses with SHA-256 digests, drops image rows, duplicate action payloads and recovery-only notes, and retains the visual timeline. It verifies the log and motion before cleanup. A failed batch seal or index write leaves the workspace for recovery.

## Production and Debug

The same two modes apply to MuJoCo and RM. The manifest stores `debug`. A batch's separate `formal` field records eligibility for benchmark result tables. Every formal run uses production recording.

| Contents | Production (default) | Debug (opt-in) |
| --- | --- | --- |
| While running | Call journal, motion, temporary observations, workspace, latest recovery state | Same, plus live scoring, attribution, safety checks and optional depth receipts |
| After completion | Four core files with compact log and deduplicated Agent Python | Core files with full tool replies and additional diagnostics, workspace and requested images |
| Recovery files in an archive | None | None |

Use `--debug` on a single `python -m roboaide.harness run` command, `dev.debug: true` in a batch, or `debug=True` with `run_inproc` or `run_task`. Explicit `dev.depth_archive` also selects Debug.

## Score a production recording

Run this on a trusted, finished episode directory, sealed tar or batch directory. Use the original code, Python, MuJoCo build and assets. The manifest selects the original engine and device dispatch automatically. See [engine installation](../accelerators/README.md).

```bash
python -m roboaide.harness grade runs/episode.tar --output scores.jsonl
```

The command writes one JSON object per recording to a new file or to stdout. For a batch it processes the archives listed in `index.jsonl`. Check the exit code before aggregation. A failure can leave partial output. The archive and index stay unchanged. A pending receipt has `recording.graded=false` in `result.json`. Its index row has `graded=false` and null score fields. Join the output by `run_id` and check `grade.valid`, `grade.success` and `grade.milestone_score`. The `verified` flag reports replay integrity.

Capture still enforces runtime limits and stops for simulation instability. Task rules cannot stop the live Agent. Offline replay evaluates the action journal in physics, including contacts, safety, attribution and terminal rules. It skips model calls, Python execution and image generation. A terminal rule ends credit at the triggering step, even during an action. The evaluator freezes the grade at that step and checks every remaining call boundary in the same pass. This verifies the uncredited `unused_steps` against the original action hashes. It does not independently reproduce a mid-action failure twice. Budget for replay separately from capture.

To inspect recorded facts without building a scene, or to resume a scoring batch with trusted prior results, run:

```bash
python -m roboaide.harness review runs/episode.tar --output facts.jsonl
python -m roboaide.harness grade runs/episode.tar --reuse scores.jsonl --output updated.jsonl
```

Both commands also accept an episode directory or batch. `review` checks the core file hashes and call clocks and reports Motion timing, direct contacts, efficiency and recorded instability. It produces no task or safety verdict. An empty contact list only means there are no such events in the log.

Use `--reuse` only with your own trusted score output from this version. It validates the prior score checksum, recording receipt and file hashes, task and runtime. Checksums cannot authenticate a score. Matching rows have `reused=true` and retain the original replay timings. Missing rows run normal grading. Omit the option for independent verification. Keep scores outside the recording.

The Python APIs return a recording receipt for production. Call `production_grade.grade(path)` for the score, or pass the completed episode object for an in-memory `run_inproc` recording.

## Review contact and instability diagnostics

Production samples motion every 50 physics steps. The 20 fps preview uses those poses directly.
The journal additionally stores a `direct_contact` event when a positive normal load
between the robot and a person's collision shapes ends, including at episode termination.
It records the person, body part, first and last loaded steps, and the earliest step
with the peak summed normal force in newtons. Steps start at one. Open intervals survive
recovery. These events omit indirect loads through objects and cannot establish safety.
Production skips the secondary tissue diagnosis during actions. Debug and physical
replay still run the complete evaluator. The offline report includes `penetration`
when the monitor was available.

For `sim_unstable`, inspect `recording.instability` in the receipt. It gives the physical
step and the engine warnings for position, velocity or acceleration, including index
and count. MuJoCo may reset its clock during a fault. A terminal reset with a matching
fault step is reported as an invalid episode with no score, `verified=false` and
`graded=false`. This lets the batch continue. Other clock reversals still fail verification.
Use the original checkout and runtime for older archives and interrupted runs.

## Recover an online run

Both modes save at the first completed counted tool call after **300 seconds on the monotonic wall clock**, provided physics has advanced since the last save and the episode is still active. No snapshot runs at startup, inside a physics step, during replay, or on a background timer while the agent is idle. A long tool call can exceed five minutes. The timer restarts after a save attempt or recovery. The development override `checkpoint_every_s` now measures real elapsed seconds.

The writer commits motion and the journal first. It reads state without waking the live scene. It saves shared MuJoCo state, device and controller memory, the sensor and force values the next control step will read, sleeping contacts, resident, task, Debug-only grader and attribution progress, camera counters, last reply, budget and file offsets. The file can grow with episode history. It writes uncompressed `resume.bin.tmp`, syncs and checks its CRC, then atomically replaces `resume.bin` and syncs the directory. Only one completed snapshot survives. Allow space for two during replacement. Finalization removes it and excludes it from both archive types.

Keep the interrupted online directory intact. Recovery requires the same code, engine, assets and settings. **Use only trusted local directories.** Recovery state uses Python pickle. Checksums detect damage but cannot authenticate a file. Never install a snapshot from an untrusted source. A finished archive uses its log for replay.

The server rebuilds the scene, restores the latest usable snapshot and replays the subsequent completed calls. A missing, corrupt or rejected snapshot falls back to the opening. If replay still fails a state hash check, recovery stops. Completed Agent Python calls use their logged results. The last unfinished call may run again and its external side effects cannot be rolled back.

Offline v2 capture and grading have no recovery files. Interrupted v2 captures cannot resume. Use the original checkout for earlier recordings.

## Review Agent Python

During an online run, each completed Python subprocess returns up to the last 6,000 characters **per stream**. The live log holds these replies for recovery. Minimal archives keep no stdout or successful stderr. On failure they keep up to the last 512 UTF-8 bytes of the final nonempty stderr line. Each `run_code` call has a `python` object with success status, exit code when available and a source digest. Timeout is reported as `TimeoutError`. Other exception names are inferred from stderr when recognizable. A plain nonzero exit may have no exception. Diagnostics are untrusted.

One `agent_python` log note maps SHA-256 digests to unique source bodies and final workspace helper paths to digests. Identical UTF-8 bytes share one entry within the episode. The replay argument `pass` is a placeholder. Review the actual text without running it.

```python
from roboaide.harness import records

run = "runs/example.tar"  # or the completed directory
table = next((n for n in records.records(run, "note") if n["what"] == "agent_python"), None)
if table:
    for call in records.records(run, "call"):
        if "python" in call:
            info = call["python"]
            print(call["call"], info, repr(table["sources"].get(info.get("source_sha256"))))
    for path, digest in table["files"].items():
        print(repr(path), repr(table["sources"][digest]))
```

Only final regular, unlinked `.py` files outside package, cache, environment and temporary directories are collected. The scanner uses paths, so a manually downloaded script placed among helpers can be included. Deleted or overwritten helper versions cannot be recovered from the final workspace. There is a 4 MiB limit per helper and a 4 MiB budget for additional unique helper bytes per episode. Oversized paths appear in `skipped`. Binary, non-UTF-8 and credential-pattern matches receive an omission marker in place of the source. Sensitive paths and stderr matching the credential scanner are excluded. This filter cannot detect every secret. Keep archives private.

The workspace, including packages, cached downloads, temporary arrays and derived images such as crops, masks and annotated previews, is disposable after verification. Network proxy logs are temporary too. Offline v2 does not offer `run_code`.

## What did the robot see?

Online images are saved on request under `workspace/images/`:

- RGB: `0001_<camera>.jpg`. One call can request more than one camera.
- Depth: `depth_0001_<camera>.npy`. Values are float32 metres along the optical axis, with NaN for missing pixels.

The two counters start at 1 and advance independently across cameras. **Matching numbers do not mean matching views or times.** Match each file to its logged call, path and camera. RGB timestamps are relative to the episode; depth timestamps use the simulator clock, which can include initial settling. The CLI bridge can send JPEGs alongside replies. Agents have no laser scan operation. The physical sensor mounts remain in the model.

Leave `dev.depth_archive` and `dev.debug` unset for temporary observations. Explicit `raw` and `quantized` settings enable development debug archives, which keep the workspace, RGB images and full replies. Choose [quantized depth](depth-archive.md) for smaller debug archives. Historical runs retain their original recording policy.

## What can I verify?

Production collects these facts during physics replay. Debug collects them during the run and can interrupt an action immediately.

| What do you want to know? | Use |
| --- | --- |
| How did a production batch score? | Read the [offline scores](#score-a-production-recording). |
| How did a Debug batch score? | Read its row in `index.jsonl` after sealing. For details, see `result.json`. |
| Which condition failed? | For a supported, trusted online development archive, run [the rule audit](rule-audit.md) (`tools/audit_rules.py`) with the tar’s SHA-256 saved separately at sealing. It checks logged predicates without physics or a new grade. |
| Does a Debug run reproduce? | Online replay reruns physics with the original manifest, complete log, result, matching code, assets and dependencies. It compares state hashes and selected grade fields. Check `scene_changed` separately. |
| What moved in a v2 recording? | [Offline `grade`](offline.md) checks integrity and inspects sampled poses without running physics or scoring. |
| Did the recorded script meet the task rules? | [Offline `grade --replay`](offline.md#optional-evaluate-the-task) rebuilds the scene and evaluates the v2 actions in simulation. |
| What would the head camera show? | [CPU Cycles preview](motion-preview.md) renders new views from supported TIAGo Dual compact poses, not the original observations. |

Online replay does not call the model or verify saved images or replies. A match does not imply task success. None of these checks establishes safety around real people.

Keep `motion.bin` for pose review. Production, Debug and offline recordings all sample at 20 Hz plus endpoints. Each sample stores float32 components that differ from their last recorded value by more than 0.0001, with periodic full keyframes. Omit `machine.motion` from batch configurations. The 20 fps video preview uses those poses directly. Brief contacts can fall between samples.

## Measure storage

On Linux, point `run` at one directory or archive. These commands only read disk usage:

```bash
run='runs/example'
du -sh -- "$run"                         # allocated space
du -sb -- "$run"                         # apparent bytes
du -ah --max-depth=1 -- "$run"           # breakdown for a directory
```

A batch uses `runs/<batch>/` by default. Keep `batch.json` (configuration), `index.jsonl` (receipts or Debug results, archive sizes and SHA-256 hashes) and each original `.tar`.

Each episode starts in `<task>__<robot>__<model-key>__NN/` (`NN` starts at `00`). The harness appends to `log.jsonl` and `motion.bin` as it runs. Sealing creates a sibling `<task>__<robot>__<model-key>__NN.tar` with `log.jsonl.gz` and `motion.bin.gz` inside. There is no second compression pass over the tar. Allow space for the temporary workspace and archive until the batch has verified the tar and synced the index.

**Keep records private.** Codex CLI manages its own session files. The harness does not copy them into new runs, but may log the session ID and usage. Existing archives are unchanged. Direct API runs may save `workspace/conversation.json`. Archive checks do not guarantee that private text or images have been removed.

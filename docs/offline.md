# Review a recording without rerunning physics

[Install RM](../accelerators/README.md) or add `--engine official` to the `record` command to use the stock engine. Replay reads the selection from the manifest.

`record` simulates a script once and saves a v2 recording. **`grade` checks the recording without running physics or awarding credit.** Only `grade --replay` rebuilds the scene and evaluates the task rules.

For Agent runs, [score a production recording](recordings.md#score-a-production-recording) or [check an existing Debug grade](recordings.md#what-can-i-verify). The commands below cover standalone v2 scripts.

Trusted local development only. There is no sandbox or formal score. Keep scripts, recordings and reports private: scene metadata, command arguments and free text remain visible. Checksums detect corruption, not authorship.

## Try it in the kitchen

In [D02-06](../benchmark/s02/tasks/d02-06/public.yaml), TIAGo Dual should close two fridge doors and two freezer drawers. Here it just waits 0.1 seconds. Complete the [occupied TIAGo setup](tiago-task.md) first: verified data82 assets, robot files, Anny and CPU PyTorch. From the same checkout root:

```bash
. .venv-tiago/bin/activate
export PYTHONPATH="$PWD" PYTHONSAFEPATH=1 PYTHONNOUSERSITE=1 TORCH_FORCE_WEIGHTS_ONLY_LOAD=1
export MUJOCO_GL=disable CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
work=$(mktemp -d)
printf '%s\n' '[{"tool":"wait","args":{"seconds":0.1}},{"tool":"done"}]' > "$work/calls.json"
python -m roboaide.harness.offline record D02-06 \
  --script "$work/calls.json" --runs "$work" --run-id fridge
python -m roboaide.harness.offline grade "$work/fridge" > "$work/motion.json"
python -m json.tool "$work/motion.json"
```

Expect `mode: motion_review`, `graded: false`, 100 steps and three sampled poses. `task_evidence.review_flags` highlights both doors and both drawers: all four are still open. Only D02-05, D02-06 and X01-01 have task-specific checks. For other requests, inspect `largest_excursions`.

**`verified: true` means recording integrity only.** Even a report with no flags cannot establish safety or success. Poses sampled at 20 Hz plus endpoints can miss brief motion and contact.

The default review needs only the Python package, the standard library and four files: `recording.json` (the `roboaide-recording-v2` receipt), `manifest.json`, `log.jsonl` and `motion.bin`. The log stores reply hashes, not raw replies or a force trace. Requested forces and user reports remain in the arguments. Use a fresh directory per run. No resumable checkpoints, v1 recordings, graded runs, videos or standalone motion files are accepted.

For TIAGo Dual, you can also [reconstruct a head-camera JPEG sequence](motion-preview.md) from the sampled poses. These are new CPU Cycles renders, not recorded images.

## Optional: evaluate the task

```bash
python -m roboaide.harness.offline grade "$work/fridge" --replay > "$work/replay.json"
python -m json.tool "$work/replay.json"
```

Keep the original checkout, assets, robot files and exact Python and MuJoCo versions. Expect `grade.valid: true` and `grade.success: false`. A terminal failure stops credit even mid-action. In that case a second replay verifies the remaining trace without awarding credit. Both review modes leave the recording unchanged.

**Timing example, not a throughput target.** In one CPU run, the 0.1 s wait took 0.52 s to capture (0.19× real time). The replay loop took 0.68 s (0.15×). Including startup, `record` took 27 s, `grade` 0.06 s and `grade --replay` 32 s. Use loop timings from the same scene and capture version for speed comparisons.

## Change the script

By default `record` uses the assigned robot and the [index](../benchmark/requests.json) entry’s primary `ordinal` (1 for D06-22 and X01-01, 0 otherwise). `--episode` explicitly selects a zero-based opening. Each task needs its own dependencies. The only scene override is `--threads` (1–32).

Use `wait`, `report`, `done` or [supported `robot` operations](../roboaide/harness/offline.py) with `op` and `data`. No `look`, depth capture or `run_code`.

For a custom `record_inproc` agent, `client.hello()["tools"]` lists the calls available during recording. The robot manual and camera list describe the hardware. You can query `camera_info` where supported, but cannot attach `cameras` to a call. Each `action_batch` entry must be a supported motion command.

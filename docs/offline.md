# Try a local run

After [full setup](install.md#install-the-full-simulator), activate the environment with `source .runtime/venv/bin/activate`. Use a matching [scene pack and robot inputs](assets.md) and [install the engine](../accelerators/README.md). This example needs the TIAGo Dual and resident dependencies. The local script turns the robot's head, waits, and ends the run. It makes no model calls and requests no camera images.

```bash
python -m robocare.harness.offline record S02-02 --script tests/fixtures/turn.json --runs runs --run-id kitchen --threads 4
python -m robocare.harness review runs/kitchen
```

Choose a fresh run ID each time. The command uses the primary opening unless you pass a zero-based `--episode`. Use `--engine official` for the stock MuJoCo runtime. The example requests three physics helpers in addition to the calling thread. See the [CPU plan](running.md#read-the-batch-resource-plan) when sharing a host.

The file check reports the time span, motion samples, display changes, sound count, available temperature nodes, termination and file sizes. A terminal call ends the episode. Inspect [the video](motion-preview.md) to judge the action. The recording keeps no automatic task verdict.

This local action-file interface accepts a limited set of robot commands and no rendering requests. For a camera-enabled agent use the [regular harness](running.md#choose-a-camera-view).

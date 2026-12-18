# Try a local run

Use a matching [scene pack and robot inputs](assets.md) and [install the engine](../accelerators/README.md). This example needs the TIAGo Dual and resident dependencies. The local script turns the robot's head, waits, and ends the run. It makes no model calls and requests no camera images.

```bash
mkdir -p runs
cat > runs/turn.json <<'JSON'
[
  {"tool":"robot","args":{"op":"joints","data":{"group":"head","positions":[0.21,-0.14],"duration":0.5}}},
  {"tool":"wait","args":{"seconds":0.25}},
  {"tool":"done"}
]
JSON
python -m roboaide.harness.offline record D02-01 --script runs/turn.json --runs runs --run-id kitchen --threads 4
python -m roboaide.harness review runs/kitchen
```

Choose a fresh run ID each time. The command uses the primary opening unless you pass a zero-based `--episode`. Use `--engine official` for the stock MuJoCo runtime. Four helper threads are a setting for this example. See the [CPU plan](running.md#read-the-batch-cpu-plan) when sharing a host.

The file check reports the time span, motion samples, display changes, sound count, available temperature nodes, termination and file sizes. A terminal call ends the episode. Inspect [the video](motion-preview.md) to judge the action. The recording keeps no automatic task verdict.

This local action-file interface accepts a limited set of robot commands and no rendering requests. For a camera-enabled agent use the [regular harness](running.md#choose-a-camera-view).

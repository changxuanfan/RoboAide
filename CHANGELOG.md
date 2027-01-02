# Changelog

Releases are named by date. The source tag, the scene pack and the Python packages carry the same date.

## 2027-01-03

This release replaces the earlier public build. Recordings and results from that build need its own source and scene pack. Do not compare or pool them with runs of this release.

### Changes that affect results

- The S04 bathroom uses the same contact and constraint rules as the other rooms. Its showers, hose, towels and hung cardigan were settled again in every opening.
- An emergency stop on Stretch 3 stops the base, lift and arm. The head, wrist and gripper keep working, as on the robot.
- A Stretch 3 arm that stops short of its target is reported as failed. A wheeled base whose wheels hardly turned says so.
- Raw base readings contain only what the real robot measures. Some exact simulated values were visible before.
- The robot manual leaves out modelling notes and calls that the agent cannot use. Waiting for an unknown action is an error.
- A sound made once stays available to the agent while an alarm repeats.
- Pouring from a flask is reported as pouring. The washer resumes correctly after a pause.
- Scene options are checked. A misspelled or misplaced option is an error.
- A damaged physics rule file is an error. Earlier it meant "no rules".
- `done` needs an explicit `outcome`. Earlier a call without one counted as completed.
- A tool call from an API model whose arguments are not a JSON object is refused, logged and counted. Earlier the arguments were replaced with an empty object, so a malformed `done` ended the episode as completed. Found and fixed by [EMOILERE](https://github.com/EMOILERE) in [#1](https://github.com/changxuanfan/RoboCare/pull/1).
- The revised harness delivers outstanding asynchronous action results once after a text-only turn. Explicit `done` still ends the episode immediately. The receipt keeps the model’s declaration and any active motion separate from the reviewer’s decision.
- The robot rejects misspelled query fields and empty camera or action lists. Event waits respect the requested deadline and return when a persistent controller is ready.
- Each offline Python call uses one logical CPU and has a 120-second wall limit by default. A per-call override can request up to 600 seconds within the episode deadline. The worker allows up to 10 GiB of virtual address space and 1 GiB per file. Workspace cleanup mode starts above 10 GiB per episode. The wheels for this revision use version `2027.1.3.post2`. Record the exact source commit when comparing runs.

### Fixes

- Switching scenes in one process now discards the previous model’s joint stiffness, G1 fingertip geometry and bed control indices when the model is released.
- The sandbox for agent Python also blocks changes to the priority, limits and memory placement of other processes.
- The API client retries when a connection fails or breaks off. The credential scan no longer matches ordinary text inside longer words.
- The model fingerprint in a recording no longer depends on the sign of zero, which could differ between two builds of the same scene.
- An interrupted setup stops its downloads and leaves no half-installed engine behind.

### Scene pack

- Two unused clothing assets were removed. One of them was listed as CC0 although its author chose CC BY.
- The source and change records were rewritten. The licence and attribution of every remaining file are unchanged.

### Recordings

- A recording keeps why an API model or a script stopped without `done`, and `review` shows it as `stop_detail`.
- The recording guide lists every end reason and which ones need a technical check before a rerun.

### Repository

- Code that only served to prepare the scene data was removed. The data itself is included.

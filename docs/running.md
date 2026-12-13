# Running the benchmark

This page covers how a batch of episodes is run, what an episode costs in time, what is written to disk, and how an interrupted
run goes on. The code is in `roboaide/harness/`.

## One episode

An episode is one task, one robot, one model. Three processes take part.

| Process | What it is | What it can reach |
|---|---|---|
| Simulation (`harness/server.py`) | The room, the resident, the robot, the grader, the task's private files | Everything |
| Model tool | Claude Code (`claude -p`) or Codex (`codex exec`), running its own agent loop | The task text, the robot's tools, an empty working folder |
| Tool server (`harness/agent/tool_server.py`) | Started by the model tool; passes each tool call to the simulation over a local socket | The socket and the workspace |

The model tool runs as it is: its own loop, its own session file, its own prompt cache. Its built-in tools (shell, file editing,
web search, sub-agents) are switched off, so the robot's tools are the only way it can act. The robot's tools reach it as one MCP
server. A tool result is the simulation's answer as JSON text, plus the images it lists as image content.

What each tool still offers the model besides the robot's tools, as seen in runs with Claude Code 2.1.316, 2.1.332 and 2.1.333 and
Codex 0.165.0 and 0.172.0 (the version that ran is in the log, in every `segment` note):

| Tool | Left on | Why |
|---|---|---|
| Claude Code | nothing | `--tools ""` removes every built-in tool |
| Codex | `exec`, `wait`, `request_user_input`, from 0.172 `send_message_to_user_async` | Current models use every tool in Codex through `exec`: JavaScript in a sandbox with no file system, no network and no process access, from which the robot's tools are called. Nobody reads or answers the messages. |

Codex offers sub-agent tools whenever its model catalog asks for them, whatever the feature flags say. Each run therefore uses a
copy of Codex's own catalog (`codex debug models`) in which that one field is cleared. The copy is made at the start of every
episode, so it follows the installed version. Which models a login can use depends on the Codex version: 0.165.0 refuses a model
that 0.172.0 runs. `machine.codex` and `machine.claude` name the commands to use.

The world stands still while the model thinks. Simulated time advances only inside a tool call that moves the robot or waits.

## Budget

One episode has **24 hours**. Two things count toward it:

- simulated time;
- the model's own time, measured from the moment a tool result is handed over to the moment the next tool call arrives.

The number of tool calls is not limited. These do not count: the wall time the machine needs to compute physics and images, time
during which the model tool is not running (a crash, a restart), and retry waits the model tool reports for an unavailable or
rate-limited service. Because wall time for computing is excluded, the result does not depend on how fast the machine is or how
many episodes run side by side.

Every tool result carries `budget.left_s`. When the budget is used up the episode ends with `terminated: budget_time` and is graded
as it stands. A separate wall-clock guard (`machine.wall_limit_h`, 96 hours by default) stops an episode that hangs; such an
episode is marked invalid, not failed.

Known limitation: retry waits inside Codex are not visible from outside and are charged as model time.

Token counts in the log (`note` records `usage` and `model_tool`) are the tool's own totals: Claude Code's final `result` line and
Codex's `turn.completed`. After an episode ends the runner waits up to 60 seconds for that last line. Claude Code's stream reports
a request's output tokens as they stood when the response began, so the per-request `usage` notes undercount output; the
`model_tool` note is correct.

## Running a batch

```
python -m roboaide.harness run batch.example.yaml --dry-run     # check the file, print the plan, check the model tools
python -m roboaide.harness run batch.example.yaml               # start the batch, or continue it
```

`batch.example.yaml` at the repository root is a commented example. Its sections:

| Section | Content | May change after the batch has started |
|---|---|---|
| `select` | tasks, robots, models, episodes per combination | No |
| `models` | for each model key: `harness` (`claude_code` or `codex`), `model`, optional `effort` | No |
| `machine` | parallel episodes, threads, GPU, folders, command names, resumes, motion tier, wall limit | Yes |
| `dev` | development settings (stand-in robot, other budget, constant overrides) | No |

Unknown keys are errors. What the benchmark is (physics, grading constants, image sizes, the budget, the tools) cannot be set in
this file. Any key under `dev` marks every episode of the batch `formal: false`.

**CPU.** An episode uses one core while the world runs. While the world stands still it may use more for a moment: the rays of a
depth picture are cast in up to four threads (the machine's cores divided by `machine.parallel`, at least one; the picture does not
depend on the number), and the model's own code may start threads of its own. The plan printed before a batch has a line for it.

**GPU memory.** Every episode keeps a render process that holds about 18 GB of GPU memory from its first image on (s01 care_room at
1280 x 720 with OptiX: 14 to 16.5 GB measured; pictures are 854 x 480 now, presets.AGENT). The plan printed before a batch says what the episodes running at a time take on
each GPU and how much is free; choosing `machine.parallel` is up to you (one 80 GB GPU takes four, leaving little for anything
else). A render process that does not get its memory ends its episode as a harness fault: the episode is not counted and resumes
at the next start of the batch. The code a model runs with `run_code` uses the same GPU and is never refused for memory; each of
its results reports how much was free (`usage.gpu_free_gb_before`), and the model is told so. Its share cannot be capped: with
several episodes on one GPU, one model's code can take memory another episode's renderer needs. For strict separation give every
episode its own GPU (`machine.gpu` as a list as long as `machine.parallel`).

Before the first episode the runner checks that the model tools are installed and logged in. By default each tool keeps its
login and sessions in its own folder under `machine.cache_dir` (`model_home: own`), apart from your personal Claude Code and
Codex history. Log in once per machine with the command the check prints, for example:

```
CLAUDE_CONFIG_DIR=.cache/model_tools/claude_code claude auth login
CODEX_HOME=.cache/model_tools/codex codex login
```

Set `model_home: user` to use your own login instead. An API key in the environment is not passed to a model tool; billing
therefore follows the login.

When a batch starts (not with `--dry-run`), every model of the selection is first asked one short question through its tool,
without the robot's tools. A model name the login does not offer, or a tool that refuses the flags, shows there in seconds and
not after the first room is built. It costs the few thousand tokens of the tool's own prompt.

The tools change often, and which models a login can use depends on the tool's version. For results that can be compared, install
fixed versions next to the repository instead of using whatever is on `PATH`, and name them in `machine`:

```
npm install --prefix .cache/model_tools/npm @anthropic-ai/claude-code@2.1.333 @openai/codex@0.172.0
```

```yaml
machine:
  claude: .cache/model_tools/npm/node_modules/.bin/claude
  codex: .cache/model_tools/npm/node_modules/.bin/codex
```

Both commands are Node programs (run here on Node 22.12 and 26.14): `node` must be on `PATH` when the batch is started, or the check before the first episode
reports that the command does not run. The version that ran is written into the log at every start of the tool.

## What is written

```
runs/<batch>/
    batch.json                          the effective configuration, frozen at the first start; one entry per start in `segments`
    index.jsonl                         one line per finished episode
    <task>__<robot>__<model>__NN.tar    a finished episode, sealed into one file
    <task>__<robot>__<model>__NN/       an episode that is running or was interrupted
```

An episode folder while it runs:

| File | Content | Written |
|---|---|---|
| `manifest.json` | task and its hashes, scene options, code version, model, seed and randomisation, constants, `formal` | once, at the start |
| `log.jsonl` | every tool call with its result, events, images taken, what the room shows, probes, resumes, usage | appended |
| `motion.bin` | the motion of everything in the room | appended |
| `checkpoint.bin`, `checkpoint.prev.bin` | the two newest complete states | overwritten at the end of a tool call, five simulated seconds apart |
| `process.log` | stderr of the processes; folded into the log when a process exits | appended |
| `workspace/` | the model's own files and the images it was shown | by the simulation and the model |

When the episode ends `result.json` is written (the grade, and size and SHA-256 of manifest, log and motion), the checkpoints are
removed, and the model tool's session file is copied into `model_session/`. The folder is then sealed into `<name>.tar`, an
uncompressed tar whose `log.jsonl` and `motion.bin` members are gzip-compressed. The seal refuses a folder that holds login
material or anything that looks like a key.

A sealed episode is meant to be published, so it should not say who ran it. Claude Code adds to what the model reads a few lines
about its surroundings (working folder, platform, date, model name) and the e-mail address of the account it is logged in with;
these are in its session file. In the copy under `model_session/` the account's e-mail address, organisation name and
organisation id are replaced by `<account>`, the home folder by `~` and the repository's folder by `<repository>`; the same
replacement of folders is applied to `process_output`. Pictures that devices draw at run time are named by paths relative to the
repository. The tool's own session file, in its own folder, is left as it is.

### log.jsonl

One record per line: `{"crc": "<8 hex digits>", "rec": {...}}`. The CRC-32 covers the bytes of the record as written. A process
killed in the middle of a write leaves a torn last line; it is cut off when the file is next opened, and readers stop before it.
Every record has a kind `k`:

| `k` | Record |
|---|---|
| `call` | a tool call: `tool`, `args`, `response` (what the model got), `t0`, `t1` (simulated), `wall_s`, `model_s`, `calls`, `steps`, `state_hash` |
| `event` | something that happened: contacts, stages started and completed, rule violations, device events, the end |
| `image` | an image taken for the model: camera, path in the workspace, size, render time; `unresolved` when the render process could not show something |
| `visual` | what the room shows (screens, lamps, displays), whenever it changes |
| `note` | `start`, `probe`, `segment`, `resume`, `crash`, `process_output`, `model_session`, `usage`, `model_paused`, `model_tool`, `grading_history`, `timeline` |

`grading_history` holds every predicate's value over time; with it an episode can be graded again without the simulation.

### motion.bin

A header frame, then data frames: `b"GRMF" | kind u8 | length u32 | payload | crc32 u32`.

| Kind | Payload |
|---|---|
| 0 header | JSON: vector length, tier, frame rate, threshold, dtype, layout |
| 1 key | time `f64`, the whole vector |
| 2 delta | time `f64`, count `u32`, indices `u32[count]`, values `[count]` |

The vector is every joint position, then the mocap positions and orientations. Two tiers:

| Tier | Frames per simulated second | Kept | Values |
|---|---|---|---|
| `compact` (default) | 10 | what moved by more than 1e-4 (0.1 mm, 0.006 degree) since it was last written | `float32` |
| `fine` | 30 | everything, lossless | `float64` |

A value is compared with the last value written for it, so the error of a reconstructed frame never exceeds the threshold and does
not accumulate. A key frame is written at the start and every 600 simulated seconds. With the `visual` records of the log, any
frame of the episode can be rendered afterwards.

### Reading

```python
from roboaide.harness import records
src = "runs/pilot-01/fetch-cup-right-hand__g1__opus__00.tar"     # or an episode folder
grade = records.read_result(src)["grade"]
calls = list(records.records(src, "call"))
header, frames = records.read_motion(src)                          # frames yields (time, vector)
```

`python -m roboaide.harness replay <folder or tar>` runs the episode again from its log, without a model, and compares the grade
and the state hash after every call.

## Other commands

All are `python -m roboaide.harness <command>`.

| Command | Use |
|---|---|
| `validate [--deep] <task dir ...>` | checks task files; `--deep` also builds the room and evaluates every predicate once |
| `synthetic <task dir ...>` | runs each task's hand-written traces (`synthetic.yaml`) through its grader |
| `describe <task dir>` | prints how a task is graded, generated from its files |
| `catalog` | lists the predicates, metrics and constants a task file can use |
| `run <task dir> --script calls.json` | one episode from a list of tool calls, without a model; `--robot stretch3`, `--images mujoco`, `--budget-s 600` and `--set name=value` change the robot, the image backend, the budget and a constant, and are written to the manifest |
| `run <task dir> --robot-model <id>` | one episode with a plain tool-calling loop over the Anthropic Messages API, or with `--robot-api chat` over a chat-completions API (`--robot-url`, `--robot-key-env`). For models without a command-line tool; results from it are not comparable with the model-tool route |
| `replay <episode>` | reruns an episode from its log and compares the grade and the state hashes |
| `resume <episode folder>` | continues an interrupted episode |
| `sandbox` | reports which means of isolation this machine has |
| `fetch [--check]` | downloads the robot models and checks them, the asset pack and the `run_code` environment |

## Interruptions

A checkpoint is taken when the episode begins, and at the end of a tool call when five simulated seconds have passed since the
last one (the constant `checkpoint_every_s`). It is the complete state: the engine, every device, the resident's body, the robot's
drivers, the grader. Taking it wakes every sleeping body in the room, and the whole room is computed for some steps afterwards;
for that reason the moments at which checkpoints are taken follow from the simulated time alone, and are the same in a run, in its
replay and after an interruption.

| What died | What happens |
|---|---|
| The simulation | The state is loaded from the newest checkpoint, and the tool calls that finished after it was taken (less than five simulated seconds of them) are done again from the log, without being recorded twice; the state hash after each is compared with the recorded one. Log and motion are cut back to the end of the last finished call. If the newest checkpoint is damaged the one before is used; with none the episode starts over. |
| The model tool | It is continued by its own session resume and told what the last finished tool call returned. |
| The simulation, with a call finished but not yet answered | The tool server waits for the simulation to come back and sends the same call again; the simulation returns the stored answer and does not run the call twice. |

Both kinds together are retried `machine.max_resumes` times (default 3), waiting `machine.resume_wait_s` before each. After that
the episode is left in its folder, not graded as failed; starting the batch again resumes it.

## Render process options

The render process (`roboaide/render/blender_worker.py`) takes these options in the look.

| Key | Meaning |
|---|---|
| `machine.cache_dir` | where the render process stores converted models (default `out/runtime/render-cache` in the checkout) |
| `machine.cache_keys` | `"path"` (default): a model file is known by its path, modification time and size; `"content"`: by the SHA-1 of its bytes (remembered per path, inode, mtime and size), so one cache folder serves every checkout that holds the same files. Models read back from such a cache have their external images pointed at this checkout's asset pack |
| `machine.cache_gb` | how much the shard libraries in the cache may take (default 80); beyond it the ones used longest ago are removed |
| `thin_glass` | thin transmissive meshes (panes, screens, glazed doors, glass shelves) are refracting glass for camera and glossy rays and a tinted transparent sheet for diffuse and shadow rays; with refractive caustics off, light behind a pane is otherwise lost (a shower screen between the lamps and the shower read 25-30 % too dark) |


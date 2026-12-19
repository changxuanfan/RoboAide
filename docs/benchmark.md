# Reading a RoboAide request

The [request index](../benchmark/requests.json) lists one record per task. Each record pairs the resident’s **instruction** with an **opening**, a short description of the situation at the start. The opening tells you what is there. It does not grant permission to use everything in the room.

## Download the request table

The [Hugging Face table](https://huggingface.co/datasets/fanchangxuan/roboaide-assets/blob/fa37b3858b942ff719ba3a338e651e9c4dfecbb9/__benchmark__/requests-v1/requests.jsonl) has one JSON object per line. It contains all 240 public requests, not the grading examples or scene files. Each row has `id`, `robot`, `scene`, `instruction`, `opening`, `file` and `sha256`. The last two fields describe the YAML at the time of export. [Join by `id`](#work-with-the-index) for current paths, opening counts and primary openings.

To download just the table from a fixed revision, use a new directory with `curl` and `sha256sum`:

```bash
curl -fL 'https://huggingface.co/datasets/fanchangxuan/roboaide-assets/resolve/fa37b3858b942ff719ba3a338e651e9c4dfecbb9/__benchmark__/requests-v1/requests.jsonl' -o requests.jsonl
printf '%s  requests.jsonl\n' 'defc2a87e0e876a930d3ffef94635676f72b05600948086d542fbfeaee669822' | sha256sum -c -
```

## Room guide

Choose a task to read its original request. `D` identifies a single-room task and `X` a cross-room task. The next two digits identify the room associated with the request. For example, `X06-03` belongs to the nursery group but takes place in the connected `home` scene.

| Room | Single room · 30 per room | Cross-room · 10 per room |
| --- | --- | --- |
| 01 · Care room | [D01-01 · The beanie](../benchmark/s01/tasks/d01-01/public.yaml) | [X01-02 · A call-button test](../benchmark/home/tasks/x01-02/public.yaml) |
| 02 · Kitchen | [D02-10 · A spoon within reach](../benchmark/s02/tasks/d02-10/public.yaml) | [X02-03 · Breakfast notes and supplies](../benchmark/home/tasks/x02-03/public.yaml) |
| 03 · Living room and entry | [D03-20 · The porch mailbox](../benchmark/s03/tasks/d03-20/public.yaml) | [X03-03 · A handbell at lunch](../benchmark/home/tasks/x03-03/public.yaml) |
| 04 · Accessible bathroom | [D04-12 · Hearing and glasses cases](../benchmark/s04/tasks/d04-12/public.yaml) | [X04-07 · A purse and a brush](../benchmark/home/tasks/x04-07/public.yaml) |
| 05 · Child’s room | [D05-12 · Access to a basketball](../benchmark/s05/tasks/d05-12/public.yaml) | [X05-07 · A tangerine and a dinosaur](../benchmark/home/tasks/x05-07/public.yaml) |
| 06 · Nursery | [D06-10 · The changing pad](../benchmark/s06/tasks/d06-10/public.yaml) | [X06-03 · Nap time](../benchmark/home/tasks/x06-03/public.yaml) |

The development set contains 240 distinct requests. Two tasks have a second opening, giving 242 declared starts. The main assignment uses one opening per task.

## How openings are defined

A task's `private.yaml` supplies its starting pose, scene options, initial state and randomization. Each room has one `openings/__init__.py` registry for its own tasks and the full-home tasks that start there. For example, the [care room registry](../benchmark/s01/openings/__init__.py) covers D01 and X01. Four openings use the adapter directly and have no service key.

An empty `Opening()` needs only the YAML settings. A `prepare` hook can place objects or configure a physical mechanism before settling. A `begin_capture` hook connects live devices after settling. The [shared dispatcher](../roboaide/harness/service.py) sets up those hooks. Keep common placement routines in the room's shared modules so one task never imports another task's setup.

## Compare two requests

```bash
python3 -m roboaide.catalog --show D01-01
python3 -m roboaide.catalog --show D01-15
```

Both openings mention a beanie, a rolling table and a bedside lamp. Read the two instructions before deciding whether it would be helpful to remove the hat. In the first request the resident gives permission. In the second he explicitly withholds it. These are two tasks, not two stages of an episode.

## Work with the index

Join the pinned Hugging Face v1 table to [requests.json](../benchmark/requests.json) by `id`, not `file`. Open the **repository** row’s `file` relative to `benchmark/`. Its `sha256` checks the YAML bytes, not the path or JSON line.

Four directories now use the lowercase task ID. The pinned table retains their earlier names:

| Task | v1 directory | Current directory |
| --- | --- | --- |
| D03-20 | `file-parcel-notice` | [d03-20](../benchmark/s03/tasks/d03-20/public.yaml) |
| D05-16 | `find-helicopter` | [d05-16](../benchmark/s05/tasks/d05-16/public.yaml) |
| D06-22 | `pass-the-pacifier` | [d06-22](../benchmark/s06/tasks/d06-22/public.yaml) |
| X03-01 | `clear-trolley-and-park` | [x03-01](../benchmark/home/tasks/x03-01/public.yaml) |

Use the matching checkout and assets to resume or replay older runs. Do not rename archived episodes or edit their manifests. Use a fresh batch name with the new paths.

`robot` is the primary assignment. Each robot has 60 single-room and 20 cross-room tasks. The 240 tasks are not a grid of 240 requests times three robots. To inspect the distribution directly from the JSON output, run this from the repository root:

```bash
python3 -m roboaide.catalog --json | python3 -c '
import collections, json, sys
rows = json.load(sys.stdin)
counts = collections.Counter((row["robot"], row["id"][0]) for row in rows)
for robot in sorted({row["robot"] for row in rows}):
    print(robot, counts[robot, "D"], counts[robot, "X"])
'
```

```text
g1 60 20
rby1a 60 20
tiago_dual 60 20
```

## Reviewing a trial

Read the request and watch the [recorded motion](motion-preview.md) from the start. Note which parts the robot completed, what limits the resident set and anything that the camera missed. When an object is occluded, render the same motion from a second angle. A call to `done` ends the attempt. The reviewer decides the outcome. Report the robot, opening and viewpoint alongside that judgment.

[Install and verify](install.md) · [Return to RoboAide](../README.md)

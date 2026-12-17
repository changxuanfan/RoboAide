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

The development set contains 240 distinct requests. Two tasks have a second opening, giving 242 declared starts. The main assignment uses one opening per task. The 741 written examples exercise grading logic and do not add task IDs.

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

## Interpreting a result

A file check answers whether the expected requests are present. A grader check compares written examples with expected decisions. Neither demonstrates that a robot can reach a particular shelf or complete a handoff. A robot trial must also account for the initial state, actions, time and contact history. Report incomplete attempts and safety violations separately; do not compare robots on different requests as if they faced identical conditions.

`success` reports whether the request passed. `milestone_score` measures task progress, not who caused it. On 236 of the 240 requests, the only stage has no separate milestones, so its progress is the stage success flag. An episode can still fail, for example if the agent does not call `done`.

**Do not use `robot_part_score` to compare agents on this set.** The outcome signals used for automatic credit are not linked to the motion ledger. An unassigned result (`success_credit.robot` or a milestone’s `credit.robot` is `null`) adds zero to the numeric score. This does not show that the robot did nothing. Conversely, movement of an object alone does not establish that the robot completed a request.

The summary omits robot credit when there is no progress to attribute. For earned progress, it says `robot attribution unavailable` if no credit is assigned, or `incomplete attribution` if only some components are assigned. A recorded zero with an identified non-robot cause is different from missing attribution. When reading older results, check the nested credit fields rather than relying on the summary or the numeric score alone.

[Install and verify](install.md) · [Return to RoboAide](../README.md)

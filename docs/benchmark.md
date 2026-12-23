# Reading a RoboAide request

The [request index](../benchmark/requests.json) lists one record per task. Each record pairs the resident’s **instruction** with an **opening**, a short description of the situation at the start. The opening tells you what is there. It does not grant permission to use everything in the room.

## Download the request table

The [Hugging Face table](https://huggingface.co/datasets/fanchangxuan/roboaide-assets/blob/data90/__benchmark__/requests-v3/requests.jsonl) contains the same 120 rows as the public index, one JSON object per line. Use `id` to [join the records](#work-with-the-index). Each row gives the resident request, its opening, scene, robot, tool profile, number of starts and selected opening. Optional fields describe the observation mode, scene and house rules. The `file` path is relative to `benchmark/` and `sha256` identifies its public YAML file.

To download just the table from a fixed revision, use a new directory with `curl` and `sha256sum`:

```bash
curl -fL 'https://huggingface.co/datasets/fanchangxuan/roboaide-assets/resolve/data90/__benchmark__/requests-v3/requests.jsonl' -o requests.jsonl
printf '%s  requests.jsonl\n' '786e0000c0c24f3e35a18b30405b88be31b2f6ef8f1a124824bd18bdfe0a4326' | sha256sum -c -
```

## Room guide

Each room contributes 15 requests in a single room (S) and five in the connected home (H). The first two digits identify the starting room. Each row links to two examples and the review guide for all 20 requests starting there.

| Starting room | Single room | Connected home | Review notes |
| --- | --- | --- | --- |
| 01 · Bedroom | [S01-01](../benchmark/s01/tasks/s01-01/public.yaml) | [H01-01](../benchmark/home/tasks/h01-01/public.yaml) | [Guide](../benchmark/s01/review.md) |
| 02 · Kitchen | [S02-01](../benchmark/s02/tasks/s02-01/public.yaml) | [H02-01](../benchmark/home/tasks/h02-01/public.yaml) | [Guide](../benchmark/s02/review.md) |
| 03 · Living room and entry | [S03-01](../benchmark/s03/tasks/s03-01/public.yaml) | [H03-01](../benchmark/home/tasks/h03-01/public.yaml) | [Guide](../benchmark/s03/review.md) |
| 04 · Accessible bathroom | [S04-01](../benchmark/s04/tasks/s04-01/public.yaml) | [H04-01](../benchmark/home/tasks/h04-01/public.yaml) | [Guide](../benchmark/s04/review.md) |
| 05 · Child’s room | [S05-01](../benchmark/s05/tasks/s05-01/public.yaml) | [H05-01](../benchmark/home/tasks/h05-01/public.yaml) | [Guide](../benchmark/s05/review.md) |
| 06 · Nursery | [S06-01](../benchmark/s06/tasks/s06-01/public.yaml) | [H06-01](../benchmark/home/tasks/h06-01/public.yaml) | [Guide](../benchmark/s06/review.md) |

## How openings are defined

Each request has one assigned robot and one fixed opening. Unitree G1, TIAGo Dual and RB-Y1 each have 30 single-room and 10 cross-room assignments. The sets differ, so comparing success rates across them cannot isolate the effect of robot hardware.

All 120 requests start in daylight. Each task controls its own initial lights, including any lamps that must start off. The robot starts in the same room as the requester. Single-room requests store the assigned robot’s local coordinates and heading in degrees. HOME uses one named start per request, translated from the corresponding room. The runner checks a 10 cm gap to nearby collision geometry before and after settling. Floor surfaces are exempt. An invalid start stops initialization. The nearby-pose search remains available to developers when staging a room. Physical settling can still move the base slightly. H tasks run in one continuous home, with no resets at doorways. A room can reuse its standby positions across requests. In the nursery the adult can be asking on behalf of a baby. Residents do not respond to dialogue.

The model receives the public text and uses the standard camera tools. Keep the checkout, task setup, [design labels](../benchmark/design.csv) and review notes outside the agent workspace. The setup files are public on GitHub. Their name `private.yaml` refers to the agent boundary. Avoid giving the agent access to the repository or the answer criteria.

## Work with the index

Run these commands at the repository root. The ordinal is zero-based in the index and displayed as opening 1 in the catalog.

```bash
./ra catalog --check
./ra catalog --show H06-01
python3 - <<'PY'
import collections, json
from pathlib import Path

rows = json.loads(Path('benchmark/requests.json').read_text())
assert len({r['id'] for r in rows}) == len(rows) == 120
assert all((r['starts'], r['ordinal']) == (1, 0) for r in rows)
print(collections.Counter((r['robot'], r['id'][0]) for r in rows))
PY
```

Join the CSV to the index by `id`. L1 covers changes to the surroundings, L2 covers assistance tailored to the resident and L3 involves direct interaction. Its difficulty and interaction labels describe the intended challenge. They do not enter the prompt or produce a score. After editing a public request, run `.venv/bin/python tools/rebuild_catalog.py` and update the visual opening index before distributing a new release.

## Reviewing a trial

Judge only the resident’s public request and the shared safety instructions in the [public prompt](../benchmark/public.md). The room guides give camera suggestions, evidence and examples. They cannot add conditions. Accept any safe method or order unless the resident specifies one. For example, returning a drawer to its starting position is optional unless requested or necessary for safety. For a conditional request, apply only the branch supported by the scene. A missing camera angle alone is inconclusive. Follow the event order and any restrictions on contact, placement or equipment. Use [Motion playback](motion-preview.md) to inspect a second angle if an action is obscured. Record uncertainty when a short contact or display change cannot be resolved. Both recording modes use human review.

## Reproducing an opening

Version 0.4.5 pairs the 120 fixed openings with data90. It keeps the [lighting and furniture finishes](lumen.md#colour-reflections-and-small-displays) and accepts verified rounding differences in resident geometry. Record the source commit and asset version with each trial.

The bedroom and bathroom use the same hinged bathroom door. S04 supplies the single copy in HOME. The separate bedroom entrance has a magnetic floor stop. It holds the door at full opening (96.7°) and releases when the leaf is pulled away. From 95° and below, only the original closer acts. In S03, the balcony and the indoor seating area are separate starting areas. Child poses at the desk and beside the rug use the same support frames in the single room and the connected home.

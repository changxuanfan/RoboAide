# Changelog

## 0.2.0

- Six scenes instead of one: the care room (S01) is joined by the kitchen and dining room, the living room and foyer, the
  accessible bathroom, the child's room and the nursery, with 20 tasks in all (`benchmark/scenes.yaml`). The rooms also build
  together as one home with its shell and garden.
- More people: besides the S01 resident, a mother, a child and a baby, with published openings (poses) per scene.
- Asset pack 0.2.0: one folder per object (`object.json`, `collision.npz`, its looks), released as five checked shards
  (objects, library, prints, resident, wear) on Hugging Face. `python -m roboaide.harness fetch` downloads, checks and unpacks
  them; `assets/manifest.json` gives the SPDX licence and attribution of every file.
- Camera images are rendered from per-shard Blender libraries that are built once per machine and reused.
- Tests run under pytest (`tests/unit`, `tests/scenes`, `tests/system`, `tests/stress`).
- `NOTICE` gives the licence of every part (code MIT; data CC0-1.0, CC-BY-4.0 and some CC-BY-NC-4.0).
- A contributing guide (`.github/CONTRIBUTING.md`).

## 0.1.0

Initial release: S01, a care room with 12 tasks and four robots.

# Assets

The repository holds code, task files and small scene data. Everything large is in two places outside it.

| What | Where it comes from | Where it goes | Size |
|---|---|---|---|
| Robot models (four folders of MuJoCo Menagerie) and the G1 walking controller (three files of NVIDIA GR00T Whole-Body Control) | their own repositories, at fixed commits: `python -m roboaide.harness fetch` | `third_party/` | 0.3 GB |
| The asset pack: objects, prints, the resident, shared textures | five shards on the project's dataset page: `python -m roboaide.harness fetch` | `assets/` | 5.44 GB (4.48 GB packed) |

`python -m roboaide.harness fetch --check` compares every file of both with its SHA-256 (`roboaide/robots/sources.json`,
`assets/manifest.json`) and says what is missing.

## The asset pack

The pack is released as five shards, zstd-compressed tar files listed with their sizes and SHA-256 in
`roboaide/data/asset_release.json`. `fetch` downloads them (once, into `.cache/assets/`), checks them, unpacks them into `assets/`
with their file times, and checks every file against `assets/manifest.json`. To fetch from a mirror or a local copy of the shards,
or into another folder:

```
python -m roboaide.harness fetch --assets-only --assets-from <URL or folder> [--assets-dir <folder>]
```

| Shard | Content | Files | Packed |
|---|---|---|---|
| `objects.tar.zst` | `objects/`, `objects_index.json`, `manifest.json`, `licences.json`, `CHANGES-0.3.0.md` | 5,620 | 1.65 GB |
| `library.tar.zst` | `library/`: shared textures and materials, Poly Haven and ambientCG textures, the MakeHuman base mesh and clothes, fonts | 4,388 | 2.58 GB |
| `prints.tar.zst` | `prints/`: labels, packaging, book covers, device faces | 922 | 0.23 GB |
| `resident.tar.zst` | `resident/`: the resident's skin texture, his clothes fitted to his body, the layering of the clothes | 60 | 0.02 GB |
| `wear.tar.zst` | `wear/`: wear-mark decals | 77 | 0.01 GB |

Each object is one self-contained folder, `objects/<name>/`:

| File | Content |
|---|---|
| `object.json` | the source of truth: bodies, joints, masses, named frames, binding tables, and under `about` the catalogue entry (kind, feature, number, SPDX licence, whom to credit, and where there is one the source file or the prompt it was made from) |
| `collision.npz` | all convex collision pieces of the object in one file (format `roboaide-collision/1`, `roboaide/physics/collision_pack.py`): per piece its vertices, faces and name |
| `look.blend`, `look.glb` or `look.<part>.glb` | the look, one file per visible part |

`objects_index.json` (name: path, category, licence, digest of the folder's files) is generated from the folders by
`python -m roboaide.physics.asset_index write` and never edited by hand; `tests/system/test_assets.py` checks that it matches them.

There are 1,804 objects, every one used by a room. An object's name says what the thing is: its kind, then a feature when there are several of a kind
(`towel_blue`, `slipper_left`), then a number when they are otherwise alike (`apple_2`); `tests/system/test_assets.py` checks that
every name is put together from its catalogue entry, that every folder holds exactly what the loader reads, and that every
object is used by the room. The single part of an object taken from a library is called `body`; objects with several parts keep
the part names of their source files.

`manifest.json` lists every file with its size, SHA-256, SPDX licence and attribution; `licences.json` sums them up:

| Licence | Files | Size |
|---|---|---|
| CC-BY-4.0 | 7,884 | 2.47 GB |
| CC0-1.0 | 2,406 | 2.69 GB |
| CC-BY-NC-4.0 | 742 | 0.25 GB |
| Apache-2.0 | 32 | 0.00 GB |
| OFL-1.1 | 2 | 0.02 GB |

By object: 1,598 CC-BY-4.0, 130 CC-BY-NC-4.0, 68 CC0-1.0, 8 Apache-2.0. Objects made with generative models (80) say so in
`about` (`made_with`, with the models and their licences in `note` and the prompt in `prompt`); those made with Qwen models are
CC-BY-NC-4.0 ("Built with Qwen"). A shared texture takes the most restrictive licence of the objects that use it; every texture of
the pack is used by an object.

What is in Chinese in the descriptions is text shown in the room: the day labels of the pill organiser, printed lines. Builders'
notes, source scans and intermediate files are not in the pack.

## What a machine makes for itself

The collision pieces are read by MuJoCo as files: the first build writes each object's `collision.npz` once as OBJ files into
`out/runtime/collision/` (about 0.1 GB) and later builds reuse it. The first image of the first episode builds the room's external
models (852 in most openings, up to 939) into shard libraries in `out/runtime/render-cache/`, several in parallel
(`machine.render_cache` in the batch file moves the folder, `machine.render_cache_gb` limits it). Each library holds a part of
the room's models; every later episode links the libraries it needs, whatever its robot and task, and builds only the few models
that change during the episode as its own objects. Device screens
drawn at run time are kept under `out/runtime/screens/`. Batches write to `runs/`, the model tools' logins to `.cache/`. None of
these is part of a release.

# Assets

The repository holds code, task files and small scene data. Everything large is in two places outside it.

| What | Where it comes from | Where it goes | Size |
|---|---|---|---|
| Robot models (four folders of MuJoCo Menagerie) and the G1 walking controller (three files of NVIDIA GR00T Whole-Body Control) | their own repositories, at fixed commits: `python -m roboaide.harness fetch` | `third_party/` | 0.3 GB |
| The asset pack: objects, prints, the resident, shared textures | one download (see below) | `assets/` | 2.03 GB |

`python -m roboaide.harness fetch --check` compares every file of both with its SHA-256 (`roboaide/robots/sources.json`,
`assets/manifest.json`) and says what is missing.

## The asset pack

The pack is one file, `assets.tar`, on the project's dataset page on Hugging Face (linked from the repository's release page).
Unpack it in the root of the repository, so that `assets/manifest.json` exists:

```
tar -xf assets.tar
python -m roboaide.harness fetch --check
```

Layout:

| Path | Content | Files | Size |
|---|---|---|---|
| `objects.json` | the catalogue: one row per object with its kind, feature, number, licence, attribution and, where there is one, the source file or the prompt it was made from | 1 | |
| `objects/<name>/` | one folder per object: `object.json` (bodies, joints, masses, named frames, binding tables), `collision.zip` (the convex collision pieces), and the look: `look.blend`, or `look.glb`, or `look.<part>.glb` when several parts are visible | 1,259 | 1.60 GB |
| `prints/` | labels, packaging, book covers, device faces | 219 | 0.09 GB |
| `wear/` | wear-mark decals | 77 | 0.01 GB |
| `resident/` | the resident's skin texture, his clothes fitted to his body, the layering of the clothes | 16 | 0.01 GB |
| `library/` | files used as they are from their sources: Poly Haven textures and two environment maps, two ambientCG textures, the MakeHuman base mesh and clothes, two fonts | 92 | 0.33 GB |

There are 376 objects. An object's name says what the thing is: its kind, then a feature when there are several of a kind
(`towel_blue`, `slipper_left`), then a number when they are otherwise alike (`apple_2`); `tests/test_assets.py` checks that every
name is put together from its catalogue row, that every folder has a row and holds exactly what the loader reads, and that every
object is used by the room. The single part of an object taken from a library is called `body`; objects with several parts keep
the part names of their source files.

`manifest.json` lists every file with its size, SHA-256, licence and attribution:

| Licence | Whom to credit | Files | Size |
|---|---|---|---|
| CC BY 4.0 | The RoboAide Authors | 1,021 | 0.77 GB |
| CC BY 4.0 | NVIDIA SimReady Assets, NVIDIA | 218 | 0.44 GB |
| CC0 1.0 | Poly Haven, polyhaven.com | 78 | 0.38 GB |
| CC BY 4.0 | Amazon Berkeley Objects, Amazon.com | 18 | 0.11 GB |
| CC BY 4.0 | ALLSIDES simready-scanned-objects | 14 | 0.10 GB |
| CC BY 4.0 | projectsim SimReady | 138 | 0.09 GB |
| CC BY 4.0 | OmniObject3D (Wu et al., CVPR 2023) | 93 | 0.08 GB |
| CC BY 4.0 | Google Scanned Objects, Google Research | 33 | 0.02 GB |
| OFL 1.1 | Noto Sans SC, Google Fonts | 1 | 0.02 GB |
| CC BY 4.0 | ForgeCAD SimReady | 3 | 0.02 GB |
| CC0 1.0 | MakeHuman community assets | 27 | 0.01 GB |
| CC0 1.0 | ambientCG, ambientcg.com | 2 | 0.00 GB |
| Apache 2.0 | ArtVIP, X-Humanoid | 17 | 0.00 GB |
| OFL 1.1 | DSEG by Keshikan, github.com/keshikan/DSEG | 1 | 0.00 GB |

Of the objects credited to the project, 63 small ones were made with generative models; their catalogue rows say so
(`made_with`, with the models and their licences in `note` and the text prompt in `prompt`).

What is in Chinese in the descriptions is text shown in the room: the day labels of the pill organiser, printed lines. Builders'
notes, source scans and intermediate files are not in the pack.

## What a machine makes for itself

The collision pieces are read by MuJoCo as files: the first build unpacks each `collision.zip` once into
`out/runtime/collision/` (about 0.1 GB) and later builds reuse it. The first image of the first episode loads the room's external
models into the renderer (852 in most openings, up to 939) and keeps them as one file in `out/runtime/render-cache/` (3.5 GB with
the converted glTF files beside it; `machine.render_cache` in the batch file moves the folder, `machine.render_cache_gb` limits
it). That takes about four minutes once. Every later episode opens a stored file, whatever its robot and task: the four robots
have the same models, and the 12 tasks have seven different lists that share 840 of them. What differs is removed and
loaded on the spot (under a second for the 87 parts of the worn oxygen cannula); when that takes more than 15 s, as it does the
first time a task brings models not yet converted, the result is stored as a second file. The first image of an episode then
comes after a little over two minutes (one to open the file, one for the renderer's own preparation). Device screens
drawn at run time are kept under `out/runtime/screens/`. Batches write to `runs/`, the model tools' logins to `.cache/`. None of
these is part of a release.

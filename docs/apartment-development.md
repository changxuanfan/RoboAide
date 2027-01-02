# Running fixed room requests in HOME

Both [RM and stock MuJoCo](../accelerators/README.md) use version 4.2.0. Keep native extensions and recordings with their matching checkout.

New runs load the connected home for all 120 catalog requests. The 90 S requests still start in their assigned rooms. The 30 H requests keep their original household layouts. These are development requests. Changing the scene does not change their split or evaluation rules.

```bash
./robocare.sh plan --tasks all
./robocare.sh plan --tasks all --single-room
./robocare.sh prepare-lumen --tasks S02-02
./robocare.sh prepare-lumen --tasks S02-02 --single-room
```

For the standalone variant, pass `--single-room` consistently to the suite, including preparation and review. It also works with `python -m robocare.harness run` on a task directory and `python -m robocare.harness.offline record`. H requests always load the connected home. Standalone rooms retain the authored openings, including the kitchen and dining connections. A custom batch can request the standalone variant with

```yaml
dev:
  full_home: false
  images: lumen
```

Use distinct batch names when comparing modes. The suite gives standalone selections a separate default name. When rendering a single archive with `--recording`, the suite selects the library from the recorded scene options. Omit `--single-room` in that case. Older S recordings without a `full_home` flag retain their standalone layout.
Only fixed room services with no random placement, distractors or jitter are supported.
Report results separately from historical room scores. Opening checks cannot establish equal difficulty or success.

## Rehearsal

Run each request in a fresh process with the engine selected before importing MuJoCo.

```bash
python tools/home_layout.py S01-06 --visual
python tools/home_layout.py S03-05 --stage
python tools/home_layout.py S04-13 --stage --engine official
```

Without a flag, the command checks the layout only.
The stage probe checks the authored robot start before and after settling and advances another 100 steps.
The visual probe also composes the opening bindings. It does not start Unreal or exercise all device actions.

## Scope and costs

Each request initializes the selected model directly. In HOME, the room view resolves local names and converts absolute positions to home coordinates. Relative moves and joint angles are unchanged. The shared bathroom call circuit and the damp garment use apartment-specific bindings.
In a standalone room, interior doors lead to simplified spaces with floors, walls and ceilings. The kitchen retains its sliding panels. Only the task room contains the full set of devices.
The wet jersey is represented by its simulated two-sided 88-vertex cloth with a blue fabric material.

The installed scene pack contains the rigid geometry and resident bindings for both modes. The live opening supplies the geometry signature, actor variants and device state. A changed switch or lamp colour cannot select a stale layout. Use the matching checkout and pack for older recordings.

Measure elapsed time with `accelerators.measure --profile`. Each integration step still advances 1 ms of simulated time. A pacing target only delays faster steps. It cannot shorten a slow one.

## Reviewing transparent surfaces

The development renderer adds the two visible ends of the entry-door viewer.
The original metal caps occlude the source glass. The external trim uses a 17 mm
outer radius, 5 mm optical radius and a 6 mm stand-off from the caps. It attaches
to the moving leaf in the render packet. It does not make an optical hole, change
the door collision profile or let a camera see through a closed door.
These presentation changes require new recordings for comparisons.

The label `full_home` applies to the current fixed task catalog. Full apartment
physics does not imply identical success rates to the standalone scene. A
simulator smoke test makes no claim about the actions of an evaluated agent.

## Prepare the correct visual library

Each S request in `assets/visual/openings.json` has a standalone `layout` and a connected `full_home` layout. H requests always use their connected `layout`. The installer reads these bindings directly. At startup the renderer independently resolves the live opening, including residents and initial display state.

Run `./robocare.sh prepare-lumen --tasks all --native` to prepare the default suite. Add `--single-room` in a second invocation if both modes are needed. Automatic discovery uses `out/lumen-library` for HOME and `out/lumen-rooms` for standalone selections. Start with one worker when RAM is limited.

Check one newly built library using both observation modes before spending model credits.

```bash
.runtime/venv/bin/python tools/verify_lumen.py S02-02 --threads 4 --lumen-assets out/lumen-library --all-cameras
.runtime/venv/bin/python tools/verify_lumen.py S02-02 --threads 4 --lumen-assets out/lumen-library --realtime
```

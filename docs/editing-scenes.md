# Edit a Lumen scene

Use the [placement guide](portable-objects.md) to add an object to a room or to HOME. Keep its mesh, device and collision definitions in the [object directory](assets.md). A new placement needs a unique instance name. HOME also needs a room ID. Run with a fresh world after changing the composition.

| Edit | Change | What to verify |
| --- | --- | --- |
| Move a prop | Placement coordinates or a physical joint | First frame and a second frame after motion |
| Replace an object | The placement's object ID and any connections to other devices | The new local bodies, switches, displays and contact geometry |
| Edit appearance | [Body-local GLB](gltf.md) and optional `visual.json` | Mesh names, material slots, local transforms and selectors |
| Remove a device | Its placement and any references to it in light parents, control bindings and initial state | No live channel addresses a removed body |
| Change a fixture | Room light declaration or an added fixture's rated light rows | Off and on states, tint, cone and position after its parent moves |
| Change a room or robot mesh outside the object library | Source mesh and matching visual layout | Rebuild the affected layout before using it |

## Placement and attachment

The visual layout connects geometry to named physical bodies. The exporter resolves their numeric indices when constructing a world. Adding, deleting, reordering or swapping props can change those indices. The loader moves body attachments, visibility channels and joint selectors together. When two objects share a mesh, removing one keeps the other visible.

Edit lights in the room builder before the look is exported. For example, to attach a new area light to an existing body, use its full name in `parent`. The local position and the two dimensions are in metres.

```python
look.setdefault("lights", []).append(dict(
    name="desk_reading", type="AREA", parent="desk_lamp_head",
    pos=[0, 0, -0.025], dir=[0, 0, -1], size=[0.12, 0.04],
    color=[1.0, 0.9, 0.75], power=3.0,
))
```

Omit `parent` for world coordinates. Use the room's photometric presets when converting lumens to rated power. A newly authored `SPOT` uses `spot` for the full cone angle in degrees and `blend` for the soft edge fraction. A portable fixture with a rated source follows its local body and turns on through its emission channel. An ordinary glowing indicator needs only its material channel.

A target can reuse an existing bound surface by copying its declaration under another channel name. A new surface needs a named mesh and an object-local binding. Preserve the order of material slots or update the binding at the same time. Validate each device in both states. Check any newly attached plumbing, switches or remotes separately in physics.

## Reindex layouts after editing collision shapes

Adding or removing an invisible collision piece can renumber later MuJoCo geoms. The exported vertex and face arrays use those slot numbers. An unchanged visual layout may then lose its published key.

Use `tools.reindex_layouts` in a development checkout with the matching source pack and the edited collision shapes. Keep all visual GLBs, object bindings, resident inputs and task definitions unchanged. The installed layouts must still describe those visuals. The tool requires the simulator and the corresponding robots. It builds openings on the CPU without launching Unreal.

Use `--plan` to list the tasks first. Repeat `--asset` for every changed object, or omit it to cover the full catalog. The selection includes every opening that shares a visual rig with a selected object.

```bash
.venv/bin/python -m tools.reindex_layouts work/new-visual --asset apple --plan
.venv/bin/python -m tools.reindex_layouts work/new-visual --asset apple --workers 2 --changes work/visual-changes.json
```

The tool checks the exported geometry digest, ordered body bindings, object sidecars, resident and support variants, and initial visual channels against the published layouts. It stops if a shared layout would split or distinct layouts would merge. It assumes the GLB files are unchanged. Review visual edits separately.

If a container moves or a basin fills during settling, inspect the new position and level first. Re-run with `--liquid-columns` to save the new centers, axes and heights of the liquid columns. The flag only affects asset preparation. It preserves the exact recorded coordinates and checks that the column radii, target bindings, flows and other initial channels are unchanged. Existing resident variants may receive separate keys if their liquid columns settle differently. Each recipe must still have one unambiguous key.

The output directory must be new. In a separate copy of the asset pack, replace the entire `visual/layouts` directory and the four generated files in `visual/`. Keep the other subdirectories. The optional changes file records renamed layout files and edited indexes for `tools.stage_assets`. Merge it with the entries for the object edits before updating the staged manifest. Check the complete pack and regenerate the native library as described below.

## Validate and package

Use a working copy of the source assets for development. Keep the pinned public pack intact. The [Lumen guide](lumen.md) explains local preparation and how to build a native library. Use `--no-lumen-cache` for custom scenes. A published library entry represents a specific opening.

The loader rejects incompatible resident data, support panels, static geometry, joint selectors and environment presets. It also rejects ambiguous layouts and unknown targets. Check the named body, the selected object variant and the matching asset release first. Changing only an index cannot create missing geometry.

Run the focused tests after an edit.

```bash
.venv/bin/python -m pytest -q tests/test_visual_layouts.py tests/test_lumen_library.py
.venv/bin/python tools/check_visual_assets.py assets
```

Release authors can regenerate the task and visual binding indexes from installed compatible layouts and their opening scenes. Write into a separate staging directory.

```bash
.venv/bin/python tools/bulk_prepare.py staging/visual --rigs --workers 2
```

Package `visual/openings.json` and `visual/rigs.json.zst` together with the source layouts and their matching sidecars. Check the complete staged asset root with `tools/check_visual_assets.py --release` before publishing. Regenerate the native library for the new source release.

## Build layouts for new task openings

Edit the public request, private setup and room hook together. Keep robot poses in the room coordinate system. Connected-home openings use the room transforms in the home layout. Include a human review entry in the guide of the starting room and update the design table. The public index checks assignments, source hashes and seeds.

For a full rebuild, choose a new working directory and run the following from the checkout root.

```bash
.venv/bin/python tools/rebuild_catalog.py
mkdir -p work
cp -a assets work/candidate
.venv/bin/python tools/compile_layouts.py work/candidate/visual --workers 4
```

The compiler replaces the opening indexes and layouts in the copy. It can reuse existing body meshes, residents, lighting presets and device bindings. A new mesh topology or incompatible environment may require a new source rig. Keep a complete set of records when using incremental builds. An incomplete set produces an incomplete index. Review the changes and [prepare the asset release](assets.md#prepare-a-new-asset-revision) before rebuilding the native library.

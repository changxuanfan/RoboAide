# Experimental online camera with Unreal Engine

The Lumen camera is an opt-in development backend for Linux. The default observation preset still uses Blender Cycles. Use a separate batch for Lumen because the images and timing can change an agent's decisions. The agent sees the usual mounted camera tools. No images are sent without a request.

## Local setup

1. Install the [simulator](install.md) and run `./ra verify`.
2. Provide a local Unreal Engine 5.9 Linux editor, a working Vulkan SM6 driver, the engine's build tools and its runtime libraries. The project under `accelerators/lumen/RaFrame` contains only the observation bridge. Obtain the editor and its dependencies separately. RoboAide does not download or redistribute Unreal Engine. Use a GPU with enough free VRAM for the scene. The full house can take tens of minutes to import and requires much more memory than a single room. Startup allows up to an hour for a multi-chunk UE import. The normal 30 second response limit applies after the opening. Each process uses a temporary UE project with editor autosave disabled. This setting has no effect on benchmark recovery or the user's editor projects.
3. Run the following from the checkout root. The build uses a checkout-local copy of the project. It requires an editor installation that can compile a project without rebuilding the engine.

```bash
./ra setup-lumen /path/to/UE/Engine/Binaries/Linux/UnrealEditor
./ra login
./ra check --renderer lumen --tasks pilot
```

If you already compiled these sources against the same editor, pass `--prebuilt /path/to/RaFrame/RaFrame.uproject` to setup-lumen. It checks the source and module build IDs. For a private library installation, supply additional runtime paths with repeated `--lib` and a Vulkan data directory with `--share`. A machine may need the Mesa device selection layer to honor GPU placement. Verify the actual adapter on a multi-GPU host. Keep the local installation in place while using the checkout.

Check validates installation paths, the plan and the model login. It does not start an editor. A successful check alone cannot establish that shaders compile, the GPU fits or the materials look correct.

## Try one kitchen task

```bash
CUDA_VISIBLE_DEVICES=0 ./ra run --renderer lumen --tasks pilot --live
./ra status --renderer lumen --tasks pilot
./ra render --renderer lumen --tasks pilot --tail 2
```

Live runs consume model credits. Include `--debug` when comparing the original requested RGB and depth with the offline video. Use the same options on resume. The default batch name has a separate `-lumen` prefix before the scene or pilot suffix. Select a different room with `--tasks s01` through `--tasks s06`, the connected house with `--tasks home` or one public ID with `--tasks D02-06`. Use `dev.images: lumen` for custom batch YAML. Cycles sampling options apply only to Cycles.

## Timing and storage

- Before Codex connects, the scene is assembled from the same physics and appearance assets as the Cycles backend. The Blender worker converts them to temporary glTF chunks, reusing identical static materials within each chunk while keeping device channels separate, then synchronizes poses, device visuals and deforming surfaces. The UE worker imports those chunks, uses software Lumen, warms up the head view and locks exposure for each camera at its first use. Shader and editor startup can be expensive.
- Every 200 simulated milliseconds the producer copies a pose and its visual state. It also requests the final pose of each action. A background worker renders one frame at a time and replaces obsolete pending work. MuJoCo advances on the simulation thread. The consumer uses a private model and data buffers for geometry queries and clothing fits. This adds memory overhead. Lumen uses bone-driven clothing for indirect light and shadows when all skin vertices lie at least 25 cm outside a common view plane. Within that margin, detailed clothing fits resume, and a changing human pose can delay rendering by seconds. For the private online copy, tiny settling motions can reuse a previous clothing fit. The check compares transforms, support gaps and contact membership with the last solved state. A skin upload can also be reused if every vertex coordinate is within 10 micrometres of the last upload. These thresholds apply only to appearance. Offline review retains detailed fits everywhere. Preparing the snapshot still costs CPU time. The perceived rate depends on both physics and rendering throughput.
- The head stream retains at most 50 JPEGs from the last 10 **simulation** seconds, including action endpoints and any other requested views. Extra views can shorten that history. There is no history tool. A look uses a cached image only for the same simulation step, camera and resolution. It waits for the exact frame if necessary. A slow renderer never causes a physics step or a Motion sample to be skipped.
- Thinking does not advance the benchmark clock for physics. Sound remains in the simulation and event log. Heat drives observable device changes. Internal temperatures remain outside the RGB interface. No automatic scoring is enabled.
- Raw RGB exchange, geometry and pending pose files are transient. The batch retains the normal 20 Hz Motion and device timeline. Only Debug retains requested sensor frames. The offline exporter can use either Cycles or Lumen on the same sealed recording. Each reconstruction can differ from the original appearance.
- The episode's image performance summary reports observed tool delays separately from stream work. The stream counts completed renders including the opening, plus discarded pending requests. Its total and maximum render times and late count exclude opening setup. Snapshot cost is measured separately. Those times do not include model inference.

## Memory during import

The asset worker groups placements by actor and exports one actor at a time. A GLB chunk closes after roughly 96 MiB of geometry or 384 actors. A single actor can exceed this target, and the file also includes its textures. The worker can release linked static geometry after export. Device bindings, poses, deforming surfaces and the canonical asset files are preserved.

Rigid placements with the same materials, texture coordinates and triangle indices can share a mesh. To account for float32 transforms the exporter accepts up to 10 micrometres per local position component and 0.00001 per normal component. The editor still updates each actor's transform and visibility independently. Skin, liquid and independently controlled materials stay separate. This affects the UE display only. Physics, Motion and Cycles use their original data.

The temporary UE project imports each chunk with collision generation disabled and waits for compilation before collecting garbage. MuJoCo owns contact physics. On Linux, compare peak summed PSS across the episode process tree with PSS during camera use. Count GPU memory separately. A cold asset build, the import peak and the steady scene can have different memory requirements.

## Render one recording in both engines

Keep one sealed `.tar` for the whole episode. For example, to render an individual Motion archive twice, run

```bash
./ra render --recording recording.tar --video-renderer both
```

The archive contains the complete 20 Hz pose track, the initial appearance, changes to lights, displays and liquids, and supporting metadata. The pose track and visual changes are stored separately inside this one file to avoid duplicating unchanged values. Both renderers read them together. The live 10 second camera history and the recovery file are independent of the archive. The latest snapshot is replaced at an eligible action boundary after five minutes of wall time. It is excluded from the sealed file.

For a batch, use `--renderer` to identify the online batch. Independently select the video backend with `--video-renderer cycles` (default), `lumen` or `both`. Leave out `--renderer lumen` for a batch recorded with Blender. The two videos are stored under different settings directories.

```bash
CUDA_VISIBLE_DEVICES=0 ./ra render --tasks pilot --renderer lumen --video-renderer both
```

You can also render one sealed archive directly. Supply a new output directory each time.

```bash
.venv/bin/python tools/motion_preview.py recording.tar out/cycles --renderer cycles --device cuda --mp4
CUDA_VISIBLE_DEVICES=0 .venv/bin/python tools/motion_preview.py recording.tar out/lumen-review --renderer lumen --mp4
```

Both paths verify the recording, scene and runtime. Use the source and assets matching the recording. Both renderers apply the same samples and terminal pose at 20 fps, use the same captions, and support external, mounted and follow cameras. No robot actions are replayed. Offline Lumen renders every requested frame in order with full garment fitting and waits for readback. Its rate is independent of the online 5 Hz sampling interval. Lumen needs a configured Vulkan editor. Cycles sample and compute settings only apply to Cycles.

## Limits

Cycles shader networks are approximated by glTF surfaces, textures and dynamic material parameters. Projected textures, glass, glossy reflections, displays, hair, steam, liquids and indirect lighting can differ. Narrow pilot lights use a geometry cut at the midpoint of each Blender mask ramp and a fixed brightness conversion for indoor exposure. Their edges and brightness can differ. Temporal accumulation can leave artifacts after movement. Compare task-critical views before relying on them. Startup, GPU memory, room coverage and frame deadlines must be validated on the target machine. A 5 Hz sampling schedule alone provides no guarantee of 5 Hz wall-clock delivery. The runner reports errors instead of silently substituting a different camera.

## Local physics comparison without model calls

After building the project, use the checkout's Python environment and select a visible GPU.

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python tools/verify_lumen.py D02-06
CUDA_VISIBLE_DEVICES=0 .venv/bin/python tools/verify_lumen.py D06-22 --wait 10.2
CUDA_VISIBLE_DEVICES=0 .venv/bin/python tools/verify_lumen.py all
```

The last command checks one opening per room and one in HOME. Each check compares the final state digest, step count and exact Motion bytes against an unrendered control. The test reads the real head camera at the start and after moves or waits, then checks the newest image and history limits. The JSON summary includes skipped requests and late renders. Inspect those counts separately from the physics comparison. The test uses temporary recordings, removes them on exit and never starts Codex.

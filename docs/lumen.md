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
- Every 200 simulated milliseconds the producer copies a pose and its visual state. It also requests the final pose of each action. A background worker renders one frame at a time and replaces obsolete pending work. MuJoCo advances on the simulation thread. The consumer uses a private model and data buffers for geometry queries and clothing fits. This adds memory overhead. Lumen uses bone-driven clothing for indirect light and shadows when all skin vertices lie at least 25 cm outside a common view plane. Within that margin, detailed clothing fits resume, and a changing human pose can delay rendering by seconds. Offline review retains detailed fits everywhere. Preparing the snapshot still costs CPU time. The perceived rate depends on both physics and rendering throughput.
- The head stream retains at most 50 JPEGs from the last 10 **simulation** seconds, including action endpoints and any other requested views. Extra views can shorten that history. There is no history tool. A look uses a cached image only for the same simulation step, camera and resolution. It waits for the exact frame if necessary. A slow renderer never causes a physics step or a Motion sample to be skipped.
- Thinking does not advance the benchmark clock for physics. Sound remains in the simulation and event log. Heat drives observable device changes. Internal temperatures remain outside the RGB interface. No automatic scoring is enabled.
- Raw RGB exchange, geometry and pending pose files are transient. The batch retains the normal 20 Hz Motion and device timeline. Only Debug retains requested sensor frames. The existing offline exporter reconstructs a Cycles video even if the online camera used Lumen. It can differ from the original appearance.
- The episode's image performance summary reports observed tool delays separately from stream work. The stream counts completed renders including the opening, plus discarded pending requests. Its total and maximum render times and late count exclude opening setup. Snapshot cost is measured separately. Those times do not include model inference.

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

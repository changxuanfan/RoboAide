# Lumen for live observations and offline review

Live RGB observations and offline video both default to Unreal Lumen. The live camera renders on demand. Add `--realtime` for the continuous three-camera Lumen stream. Select `--renderer cycles` for legacy Cycles. The mounted camera tools are identical. Images are returned only on request.

## Local setup

Rebuild the bundled bridge with `./ra setup-lumen` when updating from earlier releases. The path tracing controls and sample checks require matching Python and RaFrame code. Ensure the editor does not discover an older project named RaFrame in the engine tree. Prepare the selected openings again after replacing the bridge. Existing recordings require their original checkout.

1. Install the [simulator](install.md) and run `./ra verify`.
2. Provide a local Unreal Engine 5.9 Linux editor, a working Vulkan SM6 driver, the engine's build tools and its runtime libraries. The project under `accelerators/lumen/RaFrame` contains only the observation bridge. Obtain the editor and its dependencies separately. RoboAide does not download or redistribute Unreal Engine. Use a GPU with enough free VRAM for the scene. The full house can take tens of minutes to import and requires much more memory than a single room. Startup allows up to an hour for a multi-chunk UE import. The normal 30 second response limit applies after the opening. Each process uses a temporary UE project with editor autosave disabled. This setting has no effect on benchmark recovery or the user's editor projects.
3. Run the following from the checkout root. The build uses a checkout-local copy of the project. It requires an editor installation that can compile a project without rebuilding the engine.

```bash
./ra setup-lumen /path/to/UE/Engine/Binaries/Linux/UnrealEditor
./ra prepare-lumen --tasks pilot
./ra login
./ra check --tasks pilot
```

If you already compiled these sources against the same editor, pass `--prebuilt /path/to/RaFrame/RaFrame.uproject` to setup-lumen. It checks the source and module build IDs. For a private library installation, supply additional runtime paths with repeated `--lib` and a Vulkan data directory with `--share`. A machine may need the Mesa device selection layer to honor GPU placement. Verify the actual adapter on a multi-GPU host. Keep the local installation in place while using the checkout.

Check validates installation paths, the plan and the model login. It does not start an editor. A successful check alone cannot establish that shaders compile, the GPU fits or the materials look correct.

## Try one kitchen task

```bash
CUDA_VISIBLE_DEVICES=0 ./ra run --renderer lumen --tasks pilot --live
./ra status --renderer lumen --tasks pilot
./ra render --renderer lumen --tasks pilot --tail 2
```

Live runs consume model credits. Include `--debug` when comparing the original requested RGB and depth with the offline video. Use the same options on resume. Automatic batch names use `-lumen` for on-demand runs and `-lumen-stream` for streaming. Use `--realtime` throughout the lifecycle of a streaming batch, including status, review and batch render. With a custom `--name`, choose separate names. To render a standalone archive select `--video-renderer` independently. Select a different room with `--tasks s01` through `--tasks s06`, the connected house with `--tasks home` or one public ID with `--tasks D02-06`. For custom batch YAML use `dev.images` set to `lumen` and optionally set `dev.realtime` to `true`. Cycles sampling options apply only to Cycles.

## Choose how to load the scene

| Approach | Asset host | Machine running the episode | Cross-run Lumen storage |
| --- | --- | --- | --- |
| [Shared native library](#shared-native-library) | Export on CPU, then compile once with UE | Matching UE build and Lumen-only setup | Shared Unreal meshes and opening metadata |
| Local preparation (without an installed library) | Full setup and UE | Prepared local pack and UE | GLB and native UE assets |
| Portable release | Full setup, CPU only | Lumen-only setup and UE | Read-only published inputs |
| Disposable build | None | Full setup and UE | No RoboAide Lumen pack |

### Shared native library

The shortest authoring workflow uses one command after the full setup and bridge installation.

```bash
./ra prepare-lumen --tasks pilot --native
./ra check --tasks pilot
./ra render --recording recording.tar
```

This builds a library for the requested openings under `out/lumen-library`. Supply a directory after `--native` to select another destination. Replace `pilot` with `all` before running the complete catalog. The portable transfer directory is temporary in this workflow. The underlying authoring tools can reuse local caches. If another machine already built a matching library, copy that library and skip conversion. See [asset ownership and updating](assets.md#visual-asset-ownership).


For repeated launches, build native assets once from trusted portable exports. The physics process can then start alongside Unreal without building Blender inputs, importing GLBs, or loading a saved map. Each episode still has a private working directory, a fresh editor and a fresh world. The local UE installation and driver may have their own derived data.

On a full authoring machine with the matching Unreal installation, try the kitchen first.

```bash
./ra prepare-lumen --tasks pilot --lumen-assets out/portable
./ra build-lumen out/portable out/kitchen-library
./ra check --tasks pilot --lumen-assets out/kitchen-library
./ra run --tasks pilot --lumen-assets out/kitchen-library --live
./ra render --tasks pilot --video-renderer lumen --lumen-assets out/kitchen-library
```

Use `--tasks all` for the complete catalog. A separate CPU host can do the first step. The second step requires Unreal and a GPU and can run without bpy. The authoring cost is separate from episode startup. Keep the portable inputs for incremental builds and upgrades. The build command accepts a separate destination for each Unreal build.

For automatic selection, omit the destination when building a complete library, or install it at `out/lumen-library`. The suite detects its `library.json` for Lumen check, run, resume and offline video. Explicit `--lumen-assets` and `--no-lumen-cache` take precedence. Keep partial libraries under distinct names. The suite checks engine compatibility before running. Opening identity and asset integrity are checked when the world is constructed. A failed check does not silently invoke Blender. A machine without a native library can still use the local preparation path.

**Moving to another machine.** Copy the library's `Online/`, `files/`, `library.json`, `preload.json` and opening indexes (64 hexadecimal characters followed by `.json`). Keep the same engine build ID and platform. Use the installation steps below with `./ra setup --lumen-only`. The builder's hidden catalog and lock are unnecessary on a read-only runtime host. Each opening stores mesh references and material bindings. Paths such as `/Game/Online` are Unreal package names. The importer uses project-relative input names with fixed source timestamps. The library contains editor assets and requires a trusted source. It is not a packaged standalone game.

**Updating assets.** Run the same two preparation commands on the changed selection. Keep previous portable blobs in place to allow comparisons with earlier revisions. Unchanged indexes skip native compilation. The builder compares topology, UVs, materials and texture bytes, and permits at most 10 micrometres of component-wise position roundoff and 1e-5 in normal components. New meshes are batched for import. A separate binding table maps reused material slots to the current device channels. Moving a rigid object in MuJoCo only updates its transform. A structural scene change or changed baked appearance can require a new portable export and binding table. The initial Blender export still works at opening granularity.

The renderer preloads static meshes predicted by room and robot while physics starts. The actual opening fingerprint determines the final layout. Movable objects, skin, visibility, lighting, screens and liquids still follow the live packet or recorded timeline. The native library is append-only. Build into a fresh directory to retire obsolete objects.

### Run without Blender on the UE machine

On the asset host, create a release for your selection. This command uses the authored Blender materials and mesh modifiers. It does not start Unreal or Codex. If you want a full release, substitute `all` for `pilot` and plan for substantial storage.

```bash
./ra setup
./ra prepare-lumen --tasks pilot --lumen-assets out/lumen-release
```

Copy the whole release directory to a trusted location on the UE machine. The examples below use `out/house-inputs`. Directory names can differ between machines. Use the same source revision, data release and openings. The export contains a manifest per opening and a shared directory of content-addressed files. Identical files are stored once. The loader checks their hashes before use. The manifest itself must come from a trusted source. A missing or mismatched opening fails before connecting the model.

On a fresh UE machine, follow the normal Linux host prerequisites and use the following commands.

```bash
./ra setup --lumen-only
./ra setup-lumen /path/to/UE/Engine/Binaries/Linux/UnrealEditor
./ra login
./ra check --tasks pilot --lumen-assets out/house-inputs
./ra run --tasks pilot --lumen-assets out/house-inputs --live
./ra render --tasks pilot --video-renderer lumen --lumen-assets out/house-inputs
```

Pass the same input option on `resume`. Live runs use model credits. The Lumen-only installation skips bpy. The current upstream archives still contain authoring sources. A new installation verifies them during unpacking and omits the .blend files from the installed asset pack. An existing full installation is left intact. A .blend source tracked in the checkout is not needed by this rendering path. Assets such as physics data, fonts and device images are still required. Use the full setup to edit/export the original scene or run Cycles.

The portable key uses release identity, relative asset names and content digests. File modification times and checkout locations only affect local cache management. Copy the published directory, never the private cache or an editor workspace.

The portable GLB export contains no native UE packages. Each new editor imports their GLB geometry and creates the scene. This is useful for read-only hosts. For repeated launches build the shared native library above. The public data download does not include these optional exports.

### Build once per process without retaining a scene pack

```bash
./ra check --tasks pilot --no-lumen-cache
./ra run --tasks pilot --no-lumen-cache --live
./ra render --tasks pilot --video-renderer lumen --no-lumen-cache
```

This option needs the full installation with bpy. The CPU asset compiler and UE start together. The editor imports closed files while the compiler builds later chunks. It waits for the complete file list before placing actors. Temporary Blender libraries are removed after export and GLBs are removed after the first successful image. The CPU compiler exits before the agent connects. Engine and driver caches, source downloads, simulation data and episode recordings have independent lifetimes.

### Prepare a reusable local pack

Use `./ra prepare-lumen --tasks D02-06` for one opening, or replace the ID with a room, `home` or `all`. On a cache miss a CPU Blender process produces the geometry, textures and visual bindings. UE imports static mesh assets before creating any level actors. RaFrame places the meshes and shared instances in one native call. Lighting, screens, liquid layers, individual poses and visibility remain live. To prepare an archive use `./ra prepare-lumen --recording recording.tar`. The default live and offline paths require a prepared scene and never start Blender for missing assets.

Packs default to `$XDG_CACHE_HOME/roboaide/lumen` or `~/.cache/roboaide/lumen`. Set `XDG_CACHE_HOME` to move the user cache. Use the same path for preparation and rendering. Keep it on a trusted local filesystem with file locks. Preparing a single task or a room defaults to a 64 GiB disk budget. Cleanup skips active packs and the most recent build. Preparing many openings may evict older ones. Preparing all 240 tasks defaults to no eviction. Provision enough space first, use smaller batches or pass `--cache-gib N` to preparation. Zero disables eviction. A new scene layout, asset revision or exporter can require preparation again. Never put user files in the generated cache.

## Timing and storage

- Cycles preloads the world and primes the settled head camera before Codex connects. A repeated unchanged mounted view can reuse the latest JPEG and its exposure history. Moving a camera or changing a display invalidates the still.
- Lumen warms the head and both wrists before the agent connects. In default mode no image producer runs on physics steps. A look freezes one pose and visual state, prepares the scene once and renders only the requested cameras in order. Each mount keeps its exposure and temporal history. When no readback is pending the editor waits on the socket for up to 150 ms. New requests wake it immediately. The loaded scene continues to occupy RAM and VRAM. Motion recording remains independent at 20 Hz.
- With `--realtime` all three cameras stream together. At most two groups can overlap. One pending snapshot is replaceable. The editor receives ordered messages over a private Unix socket and writes RGB to two reusable shared slots (11.87 MiB for both). The worker streams as quickly as the world and renderer allow. No fixed FPS cap is imposed.
- In streaming mode the latest complete set of three JPEGs replaces the last set atomically. A caller keeps references to its requested images until written. A set up to one simulated second old can be used when camera and body drift are below the motion thresholds and device channels still match. Otherwise the tool waits for a new set from a frozen snapshot. The images share one capture timestamp. A failed renderer raises an error.
- Depth is computed with MuJoCo rays on demand. The RGB pass exposes opaque scene depth only in the diagnostic. A different sensor origin, field of view, near plane, housing exclusions and differences between drawn and physical surfaces all affect correspondence.
- The online consumer owns a private physics copy for visual queries and clothing. Detailed garment fitting runs when the resident is near any rendered camera frustum. Reflections can use the bone-driven pose outside that margin. Offline rendering fits each sampled pose, including those outside the frustum.
- Online physics continues during model inference, RGB and depth work and agent Python. The simulator owns all mutable world state. Cameras use frozen snapshots. Explicit model suspension, initialization and recovery are excluded. Scripts and deterministic renderer controls retain step-driven execution. Debug keeps requested RGB and depth images. Unrequested images are never archived.
- For single-frame latency use the stream timings. Several frames can overlap, so divide completed groups by wall seconds for per-camera FPS. Simulation time is independent of real time. The faster of the two episode clocks (model and simulated) sets the budget used.

## On-demand timing and startup

A short diagnostic on an A100 40 GB used the normal look tool with physics advancing, no model calls and a prepared asset pack. Each view selection was sampled 12 times. The power samples cover the whole card in separate six-second windows. They depend on GPU clocks and other activity. The worker never unloaded the scene.

| Opening | Ready from process start | Median head look | Median three-view look | Idle power | Streaming power |
| --- | ---: | ---: | ---: | ---: | ---: |
| D02-06 | 66 s | 76 ms | 175 ms | 69 W | 122 W |
| X01-02 | 186 s | 122 ms | 265 ms | 71 W | 132 W |

In a second check, both modes covered the six rooms and HOME. Nine on-demand openings and seven streaming openings each ran a paired short control and 24 live look calls. All controls matched the final state, step count and Motion bytes. In X01-02 the same 1,580 simulated steps produced zero unrequested RGB images on demand and 180 in streaming mode. For the three HOME robots, median head-only requests took 112–169 ms on demand and simultaneous three-camera requests took 254–277 ms. The first head request after movement took 437–509 ms. A valid stream cache hit can be much faster, while stale frames may still require a wait.

A separate instrumented X01-02 startup took 187 s. About 79 s went to building and settling the simulation. The renderer then spent about 27 s resolving the pack and starting the editor, 69 s loading meshes and setting up 5,008 actors, and 12 s completing camera initialization. These are wall intervals. Some CPU work overlaps editor startup. Prepared packs reuse assets, while each episode still creates its own scene and editor process. A first import of G1 and RB-Y1A HOME openings took about 21 minutes on the test host.

## Shared library measurements

On a Linux host with A100 40 GB GPUs, the three HOME trials reached the first three views in 94.6 s (G1), 104.8 s (TIAGo Dual) and 96.2 s (RB-Y1A, streaming). The kitchen D02-06 trial took 47.9 s. These single observations include physics initialization and overlap with other CPU jobs. Each started with a new private UE working directory using the installed native library. The conversion and one-time library build are excluded. No editor was shared between episodes.

A test library for 21 selected openings used about 2.4 GiB. In a separate kitchen copy, changing one mesh caused one new import batch. All other 589 mesh addresses stayed unchanged. A repeated build with unchanged inputs launched no editor. These trials do not establish coverage for other openings.

## Cold-start measurements

On the same Linux host with A100 40 GB GPUs, one G1 HOME opening (X01-03) took 1,291 seconds including saving the original native cache. With saving disabled the earlier scene importer took 1,018 seconds. The asset-only importer and native actor placement took 556 seconds with the same existing Blender libraries. The disposable path, including building temporary Blender libraries, took 506 seconds. These timings include physics startup and three camera warmups. The disposable TIAGo and RB-Y1A HOME runs took 499 and 482 seconds. These are individual observations with concurrent CPU jobs and the engine's ordinary derived-data cache. A first installation with cold engine shaders may take longer.

Asset-only import avoids creating and updating thousands of level actors during each successive import. In a separate prepared G1 test, startup with the original native meshes and batched placement took 123 seconds. A separate checkout without bpy or .blend files loaded the published G1 opening in 351 seconds, including the UE mesh import. This excludes the one-time export on the authoring host.

## Memory during import

The asset worker groups placements by actor and exports one actor at a time. A GLB chunk closes after roughly 96 MiB of geometry or 384 actors. A single actor can exceed this target, and the file also includes its textures. The worker can release linked static geometry after export. Device bindings, poses, deforming surfaces and the canonical asset files are preserved.

Rigid placements with the same materials, texture coordinates and triangle indices can share a mesh. To account for float32 transforms the exporter accepts up to 10 micrometres per local position component and 0.00001 per normal component. The editor still updates each actor's transform and visibility independently. Skin, liquid and independently controlled materials stay separate. This affects the UE display only. MuJoCo and Motion keep their original data. Both renderers simplify large decorative outdoor tree and shrub meshes in the derived asset libraries. The source assets are unchanged.

The temporary UE project imports each chunk with collision generation disabled and waits for compilation before collecting garbage. MuJoCo owns contact physics. On Linux, compare peak summed PSS across the episode process tree with PSS during camera use. Count GPU memory separately. A cold asset build, the import peak and the steady scene can have different memory requirements.

## Experimental offline path tracing

```bash
./ra render --recording recording.tar --video-renderer path-tracing --samples 32
```

This optional offline mode uses the same Unreal scene and Motion playback. It enables ray tracing only in its private project, requests eight bounces and denoising, and starts a new accumulation for each pose. The default is 32 samples per pixel, adjustable from 2 to 1024. The bridge checks the first and final path sample indices before publishing a frame. A failed capability or sample check aborts the export. Request Lumen explicitly to retry with raster lighting.

The Linux Vulkan driver and UE build must support the engine's hardware ray tracing profile. On the A100 test host the driver lacked `VK_KHR_ray_query` and `VK_KHR_ray_tracing_position_fetch`. Only compilation and rejection were tested here. Validate the resulting images on a supported host before using this mode in a study. See Epic's [Path Tracer guide](https://dev.epicgames.com/documentation/en-us/unreal-engine/path-tracer-in-unreal-engine).

## Lighting settings

The live renderer uses a screen probe downsample factor of 8 and a temporal AA current-frame weight of 0.45. Offline Lumen uses 4 and 0.2. Both disable motion blur for inspection. A Linux A100 sweep used fixed views and a 9-degree pan in D02-06, D03-20, D04-08 and X01-03 with a head and a wrist camera. Relative to repeated baseline passes at 16 and 0.45, median mean absolute RGB differences between adjacent stationary frames fell about 6.5% live and 12% offline. Median per-frame capture times rose about 1.6% and 7.2%. These measure temporal stability in eight views. Image detail and exposure can still vary.

## Render one recording in both engines

Keep one sealed `.tar` for the whole episode. For example, to render an individual Motion archive twice, run

```bash
./ra prepare-lumen --recording recording.tar
./ra render --recording recording.tar --video-renderer both
```

The archive contains the complete 20 Hz pose track, the initial appearance, changes to lights, displays and liquids, and supporting metadata. The pose track and visual changes are stored separately inside this one file to avoid duplicating unchanged values. Both renderers read them together. The single completed camera image and the rolling recovery file are independent of the archive. The next eligible idle step or call replaces the snapshot after five minutes of wall time. It is excluded from the sealed file.

For a batch, use `--renderer` to identify the online batch. Independently select the video backend with `--video-renderer lumen` (default), `path-tracing`, `cycles` or `both`. Use `--renderer cycles` for a batch recorded with Blender. The two videos are stored under different settings directories.

```bash
CUDA_VISIBLE_DEVICES=0 ./ra render --tasks pilot --renderer lumen --video-renderer both
```

You can also render one sealed archive directly. Supply a new output directory each time.

```bash
.venv/bin/python tools/motion_preview.py recording.tar out/cycles --renderer cycles --device cuda --mp4
CUDA_VISIBLE_DEVICES=0 .venv/bin/python tools/motion_preview.py recording.tar out/lumen-review --renderer lumen --mp4
```

Both paths verify the recording, scene and runtime. Use the source and assets matching the recording. Both renderers apply the same samples and terminal pose at 20 fps, use the same captions, and support external, mounted and follow cameras. No robot actions are replayed. Offline Lumen renders every requested frame in order with full garment fitting and waits for readback. Its rate is independent of online frame delivery. Lumen needs a configured Vulkan editor. Cycles sample and compute settings only apply to Cycles.

## Limits

Cycles shader networks are approximated by glTF surfaces, textures and dynamic material parameters. Projected textures, glass, glossy reflections, displays, hair, steam, liquids and indirect lighting can differ. Narrow pilot lights use a geometry cut at the midpoint of each Blender mask ramp and a fixed brightness conversion for indoor exposure. Their edges and brightness can differ. Temporal accumulation can leave artifacts after movement. Compare task-critical views before relying on them. Startup, GPU memory, room coverage and frame deadlines must be validated on the target machine. Frame service time and the number of distinct simulated states delivered per wall-clock second can differ. The runner reports errors instead of silently substituting a different camera.

## Local physics comparison without model calls

Prepare the selected opening first. Use the checkout's Python environment and select a visible GPU.

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python tools/verify_lumen.py all --prepare
CUDA_VISIBLE_DEVICES=0 .venv/bin/python tools/verify_lumen.py D02-06
CUDA_VISIBLE_DEVICES=0 .venv/bin/python tools/verify_lumen.py D06-22 --wait 10.2
CUDA_VISIBLE_DEVICES=0 .venv/bin/python tools/verify_lumen.py all
```

The last command checks one opening per room and one in HOME. Each check compares the final state digest, step count and exact Motion bytes against an unrendered control. The test reads the head camera at the start and after moves or waits. It checks image age and counts completed requests. With `--realtime` it checks the three JPEGs of the most recent complete group instead. The JSON summary includes skipped requests and late renders. Inspect those counts separately from the physics comparison. The test uses temporary recordings, removes them on exit and never starts Codex.

## Reproducible comparisons

Run `python tools/verify_lumen.py D02-06 --realtime --wait 2.1 --readback pipeline`. Repeat with `serial` and `async` on the same GPU. Divide `delivered` by `wall_s` for wall-clock throughput. The control deliberately advances the same number of steps in each run. The serial diagnostic uses one request. The default pipeline overlaps requests with synchronous pixel readback. The async trial also stages the GPU copy on the render thread.

To inspect matching camera views without a model, run `python tools/verify_views.py all out/angles` and repeat with `--renderer cycles`. Both runs turn the camera in four forward directions at three pitches around the settled head. Choose a new output path for a new comparison.

## Five streaming configurations

Run `CUDA_VISIBLE_DEVICES=0 .venv/bin/python tools/benchmark_cameras.py D02-06 out/camera-study` on a prepared opening. Use a fresh output directory for another run of the same opening. Add `--prepare` to allow an initial asset build. This diagnostic does not start a model. It saves trial Motion files, logs, final camera JPEGs, RGB and depth probes, and a result.json file. These files are local diagnostics outside normal episode archives.

The test reserves four slots and limits the number in use for each trial. A and B use only the head with two or three slots. C, D and E render all three views with two, three or four slots. Each slot holds one RGB image. A matched control advances without submitting frames. Trials compare exact final state hashes, step counts and Motion bytes. FPS includes draining the last in-flight group. Loop time excludes that drain. Memory reports sample the simulator and editor PSS and the selected card at the end of each trial. They include warmed resources and do not measure peak allocations.

The depth probe reads a copy of the existing GPU depth buffer, converts device Z to optical metres and reprojects sampled, noiseless physical hits into the RGB camera. The comparison uses every fifth pixel along each axis. The fraction of valid physical hits within 2 cm includes out-of-view hits in the denominator. This test uses known physical points for reprojection, so it cannot establish that depth could be reconstructed from RGB depth alone.

### Three-camera results

Each of the 21 openings ran one control and all five profiles on Linux with RM, four physics helpers and an A100 40 GB. The runs shared a CPU host. Measurements below used one actively rendering episode per card. The wait after the base command was 1.4 simulated seconds for HOME, 4.5 for D02-06 and D06-04, and 3.4 elsewhere. The short clips exercise rendering and physics, with no agent or task scoring. All 105 profiles matched their controls on step count, final state digest and Motion bytes.

Per-camera FPS is the mean of the individual opening rates. Latency is the median of opening P95 times, measured from the start of rendering until the complete group is available. It excludes tool delivery. The slowest opening column reports the lowest average rate.

| Profile | Views | Slots | FPS per camera | Slowest opening | P95 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 1 | 2 | 18.30 | 13.08 | 117 |
| B | 1 | 3 | 18.45 | 13.13 | 179 |
| C | 3 | 2 | 6.31 | 4.37 | 276 |
| D | 3 | 3 | 6.36 | 4.42 | 314 |
| E | 3 | 4 | 6.31 | 4.39 | 329 |

The optional stream uses C. It delivers similar throughput to D and E with lower group latency. Its two RGB slots use 11.87 MiB total. The median ratio of C's simulation loop time to A's was 0.90, and to the idle-renderer control it was 0.97. In HOME, C took 2.2–3.6% longer than the control and 12–15% less time than A. Host contention affects short timings. The single-view profiles use the same warmed editor as the three-view profiles. These trials do not measure the extra memory over starting a head-only editor.

| Scene | TIAGo Dual (FPS) | G1 (FPS) | RB-Y1A (FPS) |
| --- | --- | --- | --- |
| Care room | D01-01 (8.04) | D01-20 (7.44) | D01-02 (7.77) |
| Kitchen | D02-06 (6.12) | D02-03 (5.02) | D02-04 (6.17) |
| Living room | D03-04 (6.26) | D03-01 (6.79) | D03-20 (6.81) |
| Bathroom | D04-08 (5.77) | D04-05 (5.31) | D04-01 (5.22) |
| Child room | D05-02 (7.08) | D05-16 (6.66) | D05-09 (6.70) |
| Nursery | D06-04 (7.48) | D06-22 (6.89) | D06-02 (7.05) |
| HOME | X01-02 (4.52) | X01-03 (4.37) | X01-04 (4.96) |

For image checks we compared C with the other profiles at the same final pose, using all common views. Median luminance correlation across 168 pairs was 0.998. Exposure and indirect light can vary even with similar image structure.

Across 63 final views, 149,193 of 245,223 valid sampled physical hits (60.8%) agreed with GPU depth within 2 cm. The normal depth tool therefore retains the physical sensor model.

Use one active Lumen process per GPU when latency matters. Two concurrent tests on the same card dropped to 1.60 and 1.79 FPS per camera for C. Those runs are excluded above. The table uses the dedicated reruns of both openings.

## Earlier single-camera measurements

The same Linux EPYC 7V12 host and A100 40 GB cards ran 4,060 steps per trial with a prepared opening. This test holds action timing fixed. It covers two movements and one 2.1 second simulated wait, followed by camera requests. Timing excludes startup. The last state and the Motion hash matched the control for every trial. These are short samples with different CPU affinities, not a minimum FPS guarantee.

| Opening | Method | New frames | Wall s | Delivered FPS | Slowest frame ms |
| --- | --- | ---: | ---: | ---: | ---: |
| D02-06 | Serial | 97 | 9.84 | 9.86 | 179 |
| D02-06 | Pipeline | 176 | 10.23 | 17.20 | 210 |
| D02-06 | Async GPU copy | 156 | 10.68 | 14.61 | 164 |
| X01-02 | Pipeline | 522 | 36.44 | 14.33 | 428 |
| X01-02 | Async GPU copy | 345 | 35.76 | 9.65 | 472 |

The product of FPS and individual frame latency may exceed one because work overlaps. For HOME the default produced more frames, while the async GPU copy completed the same amount of simulation slightly sooner. The simulation ran well below real time in both cases. The two shared RGB slots reserve 11.87 MiB total, including room for up to 1920 by 1080 pixels. The editor retains at most three mounted view histories. The rest of the working set depends on assets, camera activity, physics and GPU drivers.

## Earlier baseline before pipelining

One short run per opening on Linux x86-64, EPYC 7V12 and A100 40 GB, using UE 5.9 software Lumen with prepared assets. The camera observed the start and two base moves or waits. The median includes the simulator, offscreen editor and worker processes during motion, with shared RAM apportioned by Linux PSS. The VRAM column covers the entire card, including background usage. Samples can miss brief peaks. Varying cache warmth, CPU affinity and concurrent jobs affect these results.

| Opening | Ready (s) | Median RAM (GiB) | Peak card VRAM (GiB) | Delivered FPS | Service FPS | P95 render (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| D01-20 | 71.8 | 6.14 | 3.38 | 9.51 | 10.05 | 122 |
| D02-06 | 66.8 | 5.20 | 3.20 | 9.11 | 9.48 | 124 |
| D03-20 | 71.9 | 5.56 | 3.62 | 10.58 | 11.29 | 101 |
| D04-08 | 67.6 | 5.04 | 3.25 | 7.50 | 7.74 | 153 |
| D05-16 | 60.6 | 5.13 | 3.19 | 11.00 | 11.50 | 98 |
| D06-22 | 61.4 | 4.94 | 3.01 | 11.62 | 12.05 | 79 |
| X01-02 | 187.8 | 16.53 | 4.96 | 5.42 | 5.90 | 321 |

Ready time includes physics initialization. Delivered FPS counts new frames completed from camera readiness through the third observation divided by that wall time. Service FPS uses only active rendering time for those frames. In the HOME trial 1.96 simulated seconds took 15.19 wall seconds in the physics loop. Thinking remained paused. First use of the two kitchen wrist cameras in a separate trial took 3.03 and 2.75 seconds including exposure and lighting warmup.

On the same host, a separate cold HOME run starting from converted GLBs took 1,173 seconds to reach the first camera and peaked at 43.51 GiB PSS while importing and saving UE assets. Building those GLBs from the original scene took another 266 seconds in a separate test. Loading prepared assets peaked at 17.36 GiB. Plan memory for preparation separately. These measurements apply to the tested openings and cannot establish minimum hardware for all 240 tasks.

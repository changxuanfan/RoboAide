# Lumen for live observations and offline review

Lumen supplies live RGB on demand and offline review at 20 fps. Add `--realtime` for a continuous three-camera stream. Offline path tracing is experimental. All modes read the same [source assets](assets.md).

## Local setup

Rebuild the bundled bridge with `./ra setup-lumen` when updating from earlier releases. The path tracing controls and sample checks require matching Python and RaFrame code. Ensure the editor does not discover an older project named RaFrame in the engine tree. Prepare the selected openings again after replacing the bridge. Existing recordings require their original checkout.

1. Install the [simulator](install.md) and run `./ra verify`.
2. Provide a local Unreal Engine 5.9 Linux editor, a working Vulkan SM6 driver, the engine's build tools and its runtime libraries. The project under `accelerators/lumen/RaFrame` contains only the observation bridge. Obtain the editor and its dependencies separately. RoboAide does not download or redistribute Unreal Engine. Use a GPU with enough free VRAM for the scene. The full house can take tens of minutes to import and requires much more memory than a single room. Startup allows up to an hour for a multi-chunk UE import. The normal 30 second response limit applies after the opening. Each process uses a temporary UE project with editor autosave disabled. This setting has no effect on benchmark recovery or the user's editor projects.
3. Run the following from the checkout root. The build uses a private temporary project, then installs its verified binaries and source under `.cache/unreal`. Allow space for compilation in the system temporary directory. It requires an editor installation that can compile a project without rebuilding the engine.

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

Live runs consume model credits. Use `--debug` to retain requested RGB and depth for comparison. Use the same batch options on resume.

## Colour, reflections and small displays

The RaFrame project disables hardware occlusion queries. When a robot turns between two requests, visibility from the previous view can otherwise hide a drawer front on the first image of the new view. To check for this regression, point the camera above a closed drawer, tilt down until the drawer fills the frame, and compare the first image with a second capture at the same pose. Both should show the front and handle. Time the first request after the turn as well as stationary views.

The head and wrist cameras share a film curve, colour gains and exposure compensation across all rooms. The outdoor panorama emits its own light. Its shell neither casts shadows nor receives direct lighting. This lets sunlight pass through real openings and keeps a second specular highlight off the painted sky. Opaque walls and blinds still intercept the sun. Interior displays and unlit openings keep their own emission. Each camera retains its own exposure and temporal history. Lumen traces reflections at the internal render resolution. On-demand RGB uses temporal filtering and up to 1.25× the requested width and height. Offline Lumen review uses denser indirect lighting probes and up to 1.5×, within the same 1920 × 1080 readback bounds. The readback worker checks each full RGB buffer before Lanczos downsampling to the requested dimensions. Continuous streams keep the native camera dimensions to limit GPU load. Software reflections may still blur text and objects outside the current view. Check the display directly when the reading matters.

Lumen gently lifts shadows and restores some colour saturation in all camera modes. At scene setup, the renderer shares a material instance for each affected source and logical finish. It boosts dark coloured paint and rough dark metals in linear RGB. Brass retains a diffuse component so thin wires remain visible when they reflect a dark wall. The shared `ab_brass` finish uses warm brass in place of its nearly black source tint. These paint and metal adjustments skip textured surfaces.

Starting in 0.4.4, the compiler also identifies unmodified kit finishes by the exact diffuse image digest. It records the finish for each material slot, including reused mesh groups. At scene setup Lumen applies a linear colour gain to selected walnut, oak, teak, leather, wool and linen finishes. Grain, UVs, normal maps and roughness maps stay intact. A new texture, custom tint, emissive surface or conflicting slot keeps its authored appearance. Device colours and glass keep their own rendering paths.

The sun contributes more indirect light indoors at the same direct intensity. The living area downlights, cove and pendant, the kitchen shelf light and the bathroom mirror lights have independent output adjustments. Each still follows its own switch and dimmer in either scene. Exposure, the source pack, Motion data and the experimental path tracer are unchanged.

**Upgrading a native library from 0.4.3** requires updating the opening metadata. Run `./ra prepare-lumen --tasks all --native --jobs auto` with the same library destination. Matching compiled mesh groups can be reused. Local and portable caches also need their usual preparation command. Use the original checkout for earlier recordings.

When an agent requests multiple cameras, the renderer takes one snapshot. Up to three distinct mounted cameras can render it in the same Unreal tick. Each completed readback can be encoded while the next view renders. The agent receives the complete group in request order.

The GLB compiler flags thin graphics, their backing meshes and closely spaced textured shells for conventional rasterization. It computes this once from object-local dimensions and propagates it to instances. Dense meshes retain Nanite detail. For cylindrical labels the compiler separates the print from the container by a small visual offset. Collision shapes, source assets and Motion stay unchanged.

Garden trees use a rougher leaf finish and a green tint to moderate bright highlights. Fine silhouettes and repeated patterns can still shimmer in motion. Motion previews use the timestamps in the recording. Exporting a video at a higher frame rate cannot recover missing motion samples.

### Mirror views

Nearby mirrors can use a second view to show objects outside the observer's field of view. For a flat mirror the editor reflects the eye behind the glass, clips geometry behind the mirror and projects the visible face into a square HDR target. Flat mirrors use 320, 640 or 896 pixels per side depending on projected size. A curved magnifier approximates the reflected rays from one viewpoint using 256 or 384 pixels per side. The size thresholds differ when approaching and leaving a mirror to limit flicker. Reflections can differ in brightness from the direct view. Use the direct view for fine text.

| Mode | Extra reflection renders |
| --- | --- |
| On-demand RGB | Up to one flat and one curved mirror in the first requested view. Put the camera you want to inspect first. |
| Continuous stream | Up to one flat and one curved mirror in the primary camera. |
| Offline Lumen | Eligible flat and curved mirrors in each view. |
| Experimental path tracing | Uses the original materials and the path tracer. |

Other surfaces retain ordinary Lumen reflections. The view test uses orientation, bounds, a 3.4 m range and a projected size threshold of 48 internal pixels. A wall may occlude a candidate that passes these tests. Live views prioritise the largest projected area inside the frame. A second mirror must be of the other kind and cover at least 1.2% of the frame. Live flat mirrors share a camera and a pool of HDR targets. The 640-pixel target is primed before observation. Offline targets are allocated per mirror on first use. No reflection images are written to Motion.

The editor identifies reflective materials by their logical names and classifies the actual mesh section in local centimetres. This also handles a shared material alias between a curved magnifier and a flat door. Keep a mirror face in its own material section with a thin local axis and outward normal toward the front. The extra view uses the editor's CPU mesh buffers. A cooked runtime would need CPU mesh access on those assets.

Re-run `./ra prepare-lumen --tasks all --native` when upgrading a prepared library. The compiler includes the pairing table and the [surface texture inputs](gltf.md#surface-texture-inputs) in its versioned build. Use the matching source pack when upgrading to a new asset version.

TIAGo Dual, RB-Y1 and G1 use the D435 head optics in the benchmark. The head and both D405 wrists each deliver 1280 × 720 colour at JPEG quality 90 and 424 × 240 depth. Wrist images rotate upright with the hand, so portrait frames are 720 × 1280 for colour and 240 × 424 for depth. Use the intrinsics and pose returned for that frame. TIAGo retains its moving head and the `head_front_camera` colour name. Request `head_depth` for depth. The depth tool also accepts the old TIAGo name. Query `camera_info` for each stream before projecting between them. The depth lens is 15 mm to the right of the colour lens and has a wider field of view.

For TIAGo recordings made with the previous head sensor, use the recorded revision for offline rendering. Camera calibration is part of the Motion binding.

Each mounted RGB reply includes the exposure-time `intrinsics`, `T_base_cam`, `frame`, `turned_quarters` and `up_in_picture_deg`. The transform maps the delivered camera coordinates into the base (G1 pelvis), with +x right, +y up and −z forward. A cached stream frame keeps its own calibration. A separate `camera_info` query reports the current pose, which can change during readback. The TIAGo diagnostic depth helper uses the same physical rays as the depth tool. Supply the episode seed to reproduce the same noise.

The renderer rotates wrist pixels before the only JPEG encode. Agent JPEGs retain colour at full resolution (4:4:4), including after wrist rotation. This helps small coloured indicators at the cost of some extra temporary storage. Use Debug to inspect the actual returned JPEG. A Motion preview re-renders the recorded state with its own camera history.

For an object with glass and liquid, give the liquid its own material and bind it to the fill channel. Keep the authored colour of that material in sync with the initial display state. Set opacity on each mesh in the object GLB. A shared material name in the compiled scene can refer to unrelated surfaces in different layouts. Check both views of the object after moving it between a room and the full home.

## Daylight, people and moving water

The data90 build takes the 8K residential garden EXR and the older resident’s 2K skin texture from the installed pack. It uses the bundled FFmpeg during preparation. Rebuild the native library after upgrading. Use a fresh destination to measure the new library size, since incremental preparation can leave older compiled groups in place. Older recordings require their original source revision for playback.

The simulation timestamp drives the rendered tap, shower droplets and splashes. The on-demand and offline cameras use the same time input. Changing the order of camera requests at a given simulation time leaves the water geometry unchanged. The animation adds no Motion channels. Water quantity, temperature, valves and impact locations still come from the device and liquid fields. Droplet paths are visual approximations.

When testing a new camera, submit the full scene packet before sending camera-only updates. Advancing a renderer's scene state without passing those updates to the editor can leave the previous view's clothes or head attachments in the image. Use the normal camera interface for benchmark observations.

## Choose how to load the scene

| Approach | Asset host | Machine running the episode | Cross-run Lumen storage |
| --- | --- | --- | --- |
| [Shared native library](#shared-native-library) | Export on CPU, then compile once with UE | Matching UE build and standard setup | Shared Unreal meshes and opening metadata |
| Local preparation (without an installed library) | Full setup and UE | Prepared local pack and UE | GLB and native UE assets |
| Portable release | Full setup, CPU only | standard setup and UE | Read-only published inputs |
| Disposable build | None | Full setup and UE | No RoboAide Lumen pack |

### Shared native library

The shortest authoring workflow uses one command after the full setup and bridge installation.

```bash
./ra prepare-lumen --tasks pilot --native
./ra check --tasks pilot
./ra render --recording recording.tar
```

This builds a library for the requested openings under `out/lumen-library`. Supply a directory after `--native` to select another destination. Replace `pilot` with `all` before running the complete catalog. The portable transfer directory is temporary in this workflow. For bulk preparation the launcher selects unique layouts first. It assembles shared chunks once where possible and hands only missing mesh groups to Unreal. Use `--jobs auto` to spread native import across available GPUs, or `--jobs N` to set the worker count. Bulk portable export with `--lumen-assets` uses CPU workers. The `--cache-gib` limit applies to local cache preparation only. If another machine already built a matching library, copy that library and skip conversion. See [asset ownership and updating](assets.md#visual-asset-ownership).

Unreal imports a mesh only when the local library has no matching geometry, texture and material binding. Later sessions can prefetch the native assets while building physics.

On a package save failure, the builder keeps groups with completed save receipts. It retries pending groups in a fresh editor up to twice. The library's `.save-errors.jsonl` records the attempt, GPU, reason and pending group names. Other errors stop the build. Check the editor log excerpt for details. Ctrl+C cancels active imports. Repeat the same preparation command with the same destination to resume. An opening becomes available only after its groups pass validation. Local preparation also checks that the editor saved its mesh index and every referenced mesh package before reporting success.

### Measure one camera request

After preparing the opening, run a local test without a model.

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python tools/verify_lumen.py H01-02 --single-samples 10 --limit-ms 500 --lumen-assets out/lumen-library
```

The example makes 30 calls after warmup, rotating through the head and both wrists while physics advances. This is a smoke test. For a larger sample across six rooms and HOME, prepare the full library and run

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python tools/verify_lumen.py all --single-samples 100 --lumen-assets out/lumen-library
```

Here `all` covers seven representative openings and collects 2,100 calls. The final `single_camera` JSON pools the individual wall-clock durations across the selected openings. Each opening also reports its samples, robot, thread count and camera preparation time (`ready_s`, excluding earlier scene loading). Frame age uses simulation seconds.

The default release target is **P99 at most 500 ms and approximately 99.9% of calls within 500 ms**. The tool compares the unrounded P99 and requires at least 99.90% coverage after rounding the percentage to two decimal places. It retains the maximum, count over the threshold and every sample. In the 30-call smoke test even one slow call falls short of the coverage target. Use `--limit-ms` with `--single-samples` to change the latency threshold for both metrics.

A missing, stale or wrong-camera response or unstable physics fails the test immediately. Check the images for visual defects and the sequence for sustained stalls under the intended load. Run `--all-cameras` separately to compare grouped requests with a no-camera physics control.

For 0.4.0 we measured the seven sample openings with one process per A100 and 334 calls per camera. This run covered the three robot models, with one assigned model per opening. The pooled P99 was 230.4 ms. Of 7,014 calls, 7,012 completed within 500 ms. The two slower calls took 509.6 and 567.6 ms. Cold startup is separate. One editor needed an automatic restart during warmup. These results describe this workload on this machine.

On a full authoring machine with the matching Unreal installation, try the kitchen first.

```bash
./ra prepare-lumen --tasks pilot --lumen-assets out/portable
./ra build-lumen out/portable out/kitchen-library
./ra check --tasks pilot --lumen-assets out/kitchen-library
./ra run --tasks pilot --lumen-assets out/kitchen-library --live
./ra render --tasks pilot --video-renderer lumen --lumen-assets out/kitchen-library
```

Use `--tasks all` for the complete catalog. A CPU host can assemble the portable inputs. Unreal and a GPU are required to compile the native library. Keep the portable directory for incremental builds.

For automatic selection, omit the destination when building a complete library, or install it at `out/lumen-library`. The suite detects its `library.json` for Lumen check, run, resume and offline video. Explicit `--lumen-assets` and `--no-lumen-cache` take precedence. Keep partial libraries under distinct names. The suite checks library coverage, source hashes, native files and engine compatibility before starting a live client. It checks the actual resolved opening again at runtime. If a pilot-only library blocks a full run, extend it with `./ra prepare-lumen --tasks all --native --jobs auto` and repeat `./ra check`. Retry the same preparation command after an interruption to reuse validated groups. A machine without a native library can still use the local preparation path.

**Moving to another machine.** Copy the library's `Online/`, `files/`, `library.json`, `source.json`, `preload.json` and opening indexes (64 hexadecimal characters followed by `.json`). Keep the same engine build ID and platform. Use `./ra setup` with the matching release. The builder's hidden catalog and lock are unnecessary on a read-only runtime host. Each opening stores mesh references and material bindings. Paths such as `/Game/Online` are Unreal package names. The importer uses project-relative input names with fixed source timestamps. The library contains editor assets and requires a trusted source. It is not a packaged standalone game.

**Updating assets.** For local edits use a development copy and `--no-lumen-cache`. Rebuild the shared library for a new verified source release. Preserve the names and material slots used by device channels. Keep a separate native directory for each engine build and approved source release.

The renderer preloads static meshes predicted by room and robot while physics starts. It creates actors only after the opening packet identifies their meshes and placements. This avoids drawing temporary objects stacked at the origin during warmup. The actual opening fingerprint determines the final layout. Movable objects, skin, visibility, lighting, screens and liquids still follow the live packet or recorded timeline. The native library is append-only. Build into a fresh directory to retire obsolete objects.

### Portable inputs

A CPU-only authoring machine can run the first command below. Copy the generated directory to the machine with the matching data release and local Unreal installation. Use a fresh directory when changing releases.

```bash
./ra prepare-lumen --tasks pilot --lumen-assets out/portable
./ra build-lumen out/portable out/kitchen-library
./ra check --tasks pilot --lumen-assets out/kitchen-library
```

The source pack, portable import files and native library serve different purposes. A machine with the native library still needs the source pack for physics, resident deformation, displays and release checks. It can omit the intermediate portable directory.

### Build once per process without retaining a scene pack

`./ra run --tasks pilot --live --no-lumen-cache` assembles the selected GLB chunks in a private workspace. The Unreal importer consumes completed chunks while Python prepares the next ones. The editor still has startup, shader and import costs. Engine caches are separate from the RoboAide scene cache.

### Prepare a reusable local pack

Run `./ra prepare-lumen --tasks S02-02` for one opening, or select a room, `home` or `all`. Preparation assembles the standard meshes, binds the current opening and warms the cameras. For a shared native library add `--native`. Native files must match the engine build.

Packs default to `$XDG_CACHE_HOME/roboaide/lumen` or `~/.cache/roboaide/lumen`. Set `XDG_CACHE_HOME` to move the user cache. Use the same path for preparation and rendering. Keep it on a trusted local filesystem with file locks. Preparing a single task or a room defaults to a 64 GiB disk budget. Cleanup skips active packs and the most recent build. Preparing many openings may evict older ones. Preparing all 120 tasks defaults to no eviction. Provision enough space first, use smaller batches or pass `--cache-gib N` to preparation. Zero disables eviction. A new scene layout, asset revision or exporter can require preparation again. Never put user files in the generated cache.

## Timing and storage

On a fresh host, run `./ra prepare-lumen --tasks all --native --jobs auto` with the full CPU allocation for the experiment **before** pinning individual episodes to smaller CPU sets. Keep the same user, editor build and cache location for preparation and runs. The first editor sizes its shader compiler pool using the CPU affinity it inherits. On a 96-CPU host it used 48 workers. With affinity limited to 12 CPUs, it used six and cold editor initialization alone took about 21 minutes. Raising the number of episode workers does not speed up that shared first compilation.

To move a prepared library to another checkout, use the same UE build and source pack. Copy the complete library, including the indexes and receipts. Run the preparation command again to check coverage. A prebuilt scene library and an editor's local shader cache serve different purposes, so the first editor on the destination can still take time to start.

- Unreal stores shared derived data under `$XDG_CACHE_HOME/roboaide/unreal-ddc` (by default `~/.cache/roboaide/unreal-ddc`). Use a writable local disk with file locking. The first editor for a new build and configuration compiles global shaders. Concurrent launches can wait up to 30 minutes at this stage. A reference run used about 15 GiB here. Budget additional space for the scene library, editor installation and individual runs. `--no-lumen-cache` bypasses reuse of prepared scenes. It still allows the engine to use its shader cache.
- For NVIDIA multi-GPU runs the launcher maps the selected card to a Vulkan adapter by UUID. Check actual placement and available VRAM with `nvidia-smi` during a pilot. GPU numbering can differ between the two APIs.
- Lumen primes the mounted cameras before the model connects. Physics continues between calls. Streaming keeps the newest completed views. A multi-camera request freezes one common pose.
- Unreal advances its temporal effects by a fixed 50 ms per rendered tick. This makes automatic exposure less sensitive to scheduling delays. Camera throughput remains hardware dependent. MuJoCo advances on its own clock.
- Expect some variation in brightness between editor launches, especially on wrist cameras close to a wall or furniture. Check more than one view when reviewing small lights or displays. To compare two installations, first [verify the physical openings](assets.md) and check frame counts and timestamps. Identical poses can produce different RGB values. Separately compiled UE packages can also have different file hashes.
- Live observations fit clothing during warmup. For a single wearer settling in place, the camera can move the last fit with the bones. It checks the last full solve, allows at most 0.75 mm of weighted vertex motion, and checks support gaps and nearby obstacles. This is a visual approximation. The threshold bounds the input motion, not the final difference from recalculating garment folds. Replay retains the full fit for changed poses. Both paths skip a new fit when only distant meshes move outside the previous contact query.
- In a continuous episode the returned `t` marks the sampled pose. The `age_s` field measures simulated time since that pose at delivery. The streaming reuse limit of one simulated second is checked at selection. Rendering a fresh set can itself take longer. Use elapsed wall time to measure tool latency and `age_s` to assess whether the view is still useful.
- In the default on-demand mode, the ready editor sleeps for up to one second between idle checks. An incoming request wakes it immediately. Continuous streaming keeps polling pending readbacks.
- During Lumen warmup the renderer can restart once if the editor disconnects or stalls. The first transfer counts as stalled after two minutes with unchanged logs and worker processes and less than two CPU seconds across the editor and its workers. This check needs Linux process statistics. An active import keeps its normal timeout. The replacement receives the full opening pose. Scene errors, unsupported path tracing and failures after warmup surface to the caller.
- A prepared local pack contains assembled GLBs and derived editor files. The shared library deduplicates geometry across openings. An empty Unreal cache still requires a real import.
- The source package contains 1,796 independent object directories. The scene bindings select their mesh parts and connect lights, screens, liquid surfaces and joint selectors. No task scoring takes place during assembly.

## Experimental offline path tracing

```bash
./ra render --recording recording.tar --video-renderer path-tracing --samples 32
```

This optional offline mode uses the same Unreal scene and Motion playback. It enables ray tracing only in its private project, requests eight bounces and denoising, and starts a new accumulation for each pose. The default is 32 samples per pixel, adjustable from 2 to 1024. The bridge checks the first and final path sample indices before publishing a frame. A failed capability or sample check aborts the export. Request Lumen explicitly to retry with raster lighting.

The Linux Vulkan driver and UE build must support the engine's hardware ray tracing profile. On the A100 test host the driver lacked `VK_KHR_ray_query` and `VK_KHR_ray_tracing_position_fetch`. Only compilation and rejection were tested here. Validate the resulting images on a supported host before using this mode in a study. See Epic's [Path Tracer guide](https://dev.epicgames.com/documentation/en-us/unreal-engine/path-tracer-in-unreal-engine).

## Lighting settings

At startup, each mounted RGB camera settles for 60 render frames when its target is created. This gives both wrists the same exposure warmup as the head. The warmup precedes model interaction. Requests at the same resolution reuse that history. Exposure history depends on the camera path and can differ between live and offline views. Debug retains the JPEGs that reached the agent.

The renderer compares the camera pose with the last request on the same mount. Switching between warmed cameras preserves each view’s exposure and reflection history. A translation over 22 cm, a rotation over 16° or a vertical field-of-view change over 7° triggers extra lighting work. The larger thresholds are 65 cm, 45° and 18°. Live Lumen temporarily updates more lighting tiles and probes and uses a shorter history on the affected view. A large change can still leave the first image darker than a settled image, particularly after jumping to a different part of the home.

Offline Lumen gives a new view or a large cut 80 internal draws. It meters the first retained pose in 48 regions, checking both local change and overall drift for up to 48 extra reads. Resuming a video uses up to eight earlier Motion poses to reconstruct camera history. The extra draws reuse the same pose. They do not advance physics, issue observations to the agent or add video frames.

Lamp controls and their moving light sources use the same visual bindings in both paths. A fixture exposes its diffuser and light through its own body and visual channel. Older layouts can lack a local attachment. The renderer supplies model-specific offsets and brightness calibration when opening the scene. The lamp’s power follows its recorded state. Its source follows its current body transform even while the switch is unchanged. Static sun and architectural lighting remain in scene coordinates.

Live and offline Lumen use Unreal histogram metering before tone mapping. Each mounted camera keeps its own exposure history and adapts to changes in lighting and viewpoint. The private project limits exposure using linear luminance bounds of 0.45 and 8.32. Since 0.4.3, Lumen uses +0.565 EV compensation, up 0.32 EV from 0.4.2. A softer film curve and a small shadow lift bring out indoor detail while limiting the change near bright windows. This adjustment runs in the existing camera pass. Lamp output, switch positions and the experimental path tracer retain their previous settings. Dark rooms can remain dark, and highlights can clip. The renderer does not encode a separate JPEG to set exposure.

Continuous streaming uses a screen probe downsample factor of 8 and a temporal AA current-frame weight of 0.32. On-demand observations use 8 and 0.14. Offline Lumen review uses 4 and 0.14. Both use 0.30 sharpening. Motion blur stays disabled. The renderer requests 16× anisotropic filtering, reduces direct sun intensity and compresses bright highlights on the shared film curve.

## Render one recording

```bash
./ra render --recording recording.tar
./ra render --recording recording.tar --video-renderer path-tracing --samples 32
```

Use the checkout, assets and robot models matching the recording. Both modes apply recorded poses and visual changes without a second physics simulation. For interrupted renders see [segmented video export](motion-preview.md#resume-long-mp4-exports).

## Limits

Glass, reflections, exposure and motion histories can differ between modes. Check task-relevant indicators and displays from actual camera poses. Use the original checkout for recordings made with earlier asset releases.

## Local physics comparison without model calls

Prepare the selected opening first. Use the checkout's Python environment and select a visible GPU.

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python tools/verify_lumen.py all --prepare
CUDA_VISIBLE_DEVICES=0 .venv/bin/python tools/verify_lumen.py S02-02
CUDA_VISIBLE_DEVICES=0 .venv/bin/python tools/verify_lumen.py S06-04 --wait 10.2
CUDA_VISIBLE_DEVICES=0 .venv/bin/python tools/verify_lumen.py H01-02 --all-cameras
CUDA_VISIBLE_DEVICES=0 .venv/bin/python tools/verify_lumen.py all
```

The last command checks one opening per room and one in HOME. Each check compares the final state digest, step count and exact Motion bytes against an unrendered control. The test reads the head camera at the start and after moves or waits. Add `--all-cameras` to request all mounted views in one call and check their order and common timestamp. The `look_call_ms` list measures each tool call after setup. The opening call may reuse a primed frame. Fixed simulation steps make physics comparisons reproducible. Timing with continuous physics may differ. The test checks image age and counts completed requests. With `--realtime` it checks the three JPEGs of the most recent complete group instead. The JSON summary includes skipped requests and late renders. Inspect those counts separately from the physics comparison. The test uses temporary recordings, removes them on exit and never starts Codex.

## Reproducible comparisons

Run `python tools/verify_lumen.py S02-02 --realtime --wait 2.1 --readback pipeline`. Repeat with `serial` and `async` on the same GPU. Divide `delivered` by `wall_s` for wall-clock throughput. The control deliberately advances the same number of steps in each run. The serial diagnostic uses one request. The default pipeline overlaps requests with synchronous pixel readback. The async trial also stages the GPU copy on the render thread.

To inspect twelve angles per opening without a model, run `python tools/verify_views.py all out/angles`. The measurements below describe previous tests of the GPU pipeline. They do not include the new source assembly.

## Five streaming configurations

Run `CUDA_VISIBLE_DEVICES=0 .venv/bin/python tools/benchmark_cameras.py S02-02 out/camera-study` on a prepared opening. Use a fresh output directory for another run of the same opening. Add `--prepare` to allow an initial asset build. This diagnostic does not start a model. It saves trial Motion files, logs, final camera JPEGs, RGB and depth probes, and a result.json file. These files are local diagnostics outside normal episode archives.

The test reserves four slots and limits the number in use for each trial. A and B use only the head with two or three slots. C, D and E render all three views with two, three or four slots. Each slot holds one RGB image. A matched control advances without submitting frames. Trials compare exact final state hashes, step counts and Motion bytes. FPS includes draining the last in-flight group. Loop time excludes that drain. Memory reports sample the simulator and editor PSS and the selected card at the end of each trial. They include warmed resources and do not measure peak allocations.

The depth probe reads a copy of the existing GPU depth buffer, converts device Z to optical metres and reprojects sampled, noiseless physical hits into the RGB camera. The comparison uses every fifth pixel along each axis. The fraction of valid physical hits within 2 cm includes out-of-view hits in the denominator. This test uses known physical points for reprojection, so it cannot establish that depth could be reconstructed from RGB depth alone.

Use one active Lumen process per GPU for latency measurements.

# Review a recorded episode at 20 fps

Use a trusted recording from the [local example](offline.md) or a completed agent run. Run from the **same source and runtime** with the scene pack, robot inputs and the matching [Unreal library or prepared scene](lumen.md). The MP4 option requires FFmpeg with libx264 on PATH or the `imageio-ffmpeg` package.

```bash
python -m robocare.harness review runs/kitchen
python tools/motion_preview.py runs/kitchen head-view --mp4 --lumen-assets out/lumen-library
```

Open `head-view/review.mp4`. A second file, `preview.json`, identifies the camera, renderer, dimensions, capture frequency and frame count. Without `--mp4` the tool writes numbered JPEGs. The output directory must be new and outside the recording. A sealed tar works in place of the run directory.

The [suite launcher](codex.md#review) reuses a completed MP4 only after checking its SHA-256 digest, the metadata checksum, the source recording and the requested camera, time range and renderer settings. The recording digest covers the entire sealed archive. For a run directory it covers `result.json`, which lists the verified members. If an existing export is incomplete, corrupted or from an earlier format, move it aside and repeat the command. The launcher leaves that directory unchanged.

Mounted views use the same upright quarter turns as live observations. A wrist can roll from landscape to portrait during a clip. Wrist exports center each turned image on a fixed square canvas without scaling or cropping, with captions below it. The manifest lists the original sensor dimensions and the canvas area above the caption. A nearby 20 Hz sample can fall on the other side of a quarter-turn boundary. Use the Debug archive to see exactly what the agent received.

## Check a different installation

The default export checks the original runtime and code. For read-only review after a rebuild, use `--compatible`. If you need to prepare a local scene cache first, use the same flag with the recording. Skip this preparation when using a matching native library.

```bash
./robocare.sh prepare-lumen --recording recording.tar --compatible
./robocare.sh render --recording recording.tar --compatible
# Or export a completed directory to a new destination
.runtime/venv/bin/python tools/motion_preview.py runs/kitchen other-view --mp4 --compatible --lumen-assets out/lumen-library
```

This allows a different build fingerprint. The recording must pass integrity checks and agree on engine, core, dispatch, task, opening, assets, model, initial pose and display channels. New recordings also identify the joint, mocap and camera layout. For older files lacking those bindings, cross-build review is limited to two tested earlier source fingerprints. If checks fail, return to the original installation. Resume always requires strict verification.

Video reuse includes a digest of the rendering source and export options. At the opening Lumen may read up to 24 extra images at the same pose to settle exposure. These reads add no time to the movie. Lighting and temporal history can vary between renders.

## Resume long MP4 exports

Repeat the same command with the same recording, destination and options. Lumen streams RGB through shared memory. The encoder consumes frames as they arrive.

The encoder closes a segment at a frame boundary after about four minutes of render work. A hidden sibling folder holds the committed parts. At restart, the exporter checks the saved frame counts against the progress checksum and verifies each part by SHA-256. Keep this folder alongside the destination until export succeeds.

Allow space for the parts and the assembled movie during finalization. A failure can cost the current segment. The next run reads the timeline from the opening, renders the first frame of the requested clip and up to eight preceding frames to rebuild camera history, and resumes at the first missing frame. Temporal lighting can differ slightly across a restart. FFmpeg joins the segments without transcoding and decodes the result to check the frame count before publication. Successful publication removes the parts. Numbered JPEG exports do not use this mechanism.


## Default and experimental Unreal exports

Run `./robocare.sh render --recording recording.tar` for Lumen. Add `--video-renderer path-tracing --samples 32` for [experimental offline path tracing](lumen.md#experimental-offline-path-tracing). Both modes require the local Unreal bridge. A path tracing request fails if Unreal cannot confirm hardware ray tracing and the requested sample count. Select Lumen explicitly to retry on unsupported hardware. Prepare the corresponding opening first if using a shared library.

## Choose a view

| Option | Effect |
| --- | --- |
| `--camera follow` | Place a third-person view behind the robot. The camera moves closer when walls or furniture block the view. |
| `--camera head_front_camera` | Select a named TIAGo camera. The default follows an available head camera. |
| `--view 1.6 3.4 2.1 3.2 2.1 1.0` | Place an external camera at the first XYZ position aimed at the second, in metres. Choose a position clear of walls and furniture. |
| `--temperature airpot` | Show one heat node below the image. Use a name listed by the file check. Full-home names include the room. |
| `--limit 3` | Check three frames before committing to a long render. |
| `--start 0.5 --limit 4` | Render four samples starting half a second into the run. The clock shows the original episode time. |

The tool checks the source and asset identities, builds the opening once and applies the saved poses using forward kinematics. It does not execute the agent's commands or integrate the recorded episode again. A strip outside the camera image shows the time, view, recent sound captions and any selected temperature. The video has no synthesized audio track.

Each sample represents 50 ms. A final off-grid pose gets its own frame labelled with its actual time. The final frame remains visible for one display interval. Use another angle to inspect occlusions. Very brief contacts can be missing from every view. To inspect the exact images that reached an agent, use the [Debug archive](recordings.md).


### Checking an obstructed view

Follow mode checks five rays from above the head camera against the collision geometry at each recorded pose. A nearby surface shortens the camera offset immediately. The offset can grow back to full length over eight frames. This leaves the live robot cameras and recorded motion unchanged.

Thin edges, transparent surfaces, or differences between the collision and visible meshes can still obstruct the subject. If the robot fills the frame, compare its head view or use `--view` to place a fixed camera inside the room. Keep the rendering checkout with any unfinished export. Changing the rendering source changes the segment identity.

# Review a recorded episode at 20 fps

Use a trusted recording from the [local example](offline.md) or a completed agent run. Run from the **same source and runtime** with the scene pack, robot inputs and [Blender dependencies](running.md#choose-a-camera-view). The MP4 option requires FFmpeg with libx264 on PATH or the `imageio-ffmpeg` package.

```bash
python -m roboaide.harness review runs/kitchen
python tools/motion_preview.py runs/kitchen head-view --mp4
```

Open `head-view/review.mp4`. A second file, `preview.json`, identifies the camera, renderer, dimensions, capture frequency and frame count. Without `--mp4` the tool writes numbered JPEGs. The output directory must be new and outside the recording. A sealed tar works in place of the run directory.

For batch export and resume, see [the suite launcher](codex.md#review). The low-level command also accepts `--samples 1` through `--samples 6` to override the recorded sample count, and `--cache DIR` to reuse a local library of prepared assets. Neither option changes the recording.

## Reuse one recording with two renderers

Cycles works without Unreal. To add Lumen, first [configure the local Unreal bridge](lumen.md). Prepare the recording's opening once and export both videos from the same archive.

```bash
./ra prepare-lumen --recording recording.tar
./ra render --recording recording.tar --video-renderer both
```

Use `--video-renderer lumen` for Unreal alone. The original online camera choice does not constrain the output. The renderer reads the recorded poses and device timeline. It does not rerun the agent or integrate a second physics trajectory.

## Choose a view

| Option | Effect |
| --- | --- |
| `--camera follow` | Place a third-person view behind the robot. Check for occlusion. |
| `--camera head_front_camera` | Select a named TIAGo camera. The default follows an available head camera. |
| `--view 1.6 3.4 2.1 3.2 2.1 1.0` | Place an external camera at the first XYZ position aimed at the second, in metres. Choose a position clear of walls and furniture. |
| `--temperature airpot` | Show one heat node below the image. Use a name listed by the file check. Full-home names include the room. |
| `--device optix` or `--device cuda` | Use a configured NVIDIA device. The default is CPU. |
| `--limit 3` | Check three frames before committing to a long render. |
| `--start 0.5 --limit 4` | Render four samples starting half a second into the run. The clock shows the original episode time. |

The tool checks the source and asset identities, builds the opening once and applies the saved poses using forward kinematics. It does not execute the agent's commands or integrate the recorded episode again. A strip outside the camera image shows the time, view, recent sound captions and any selected temperature. The video has no synthesized audio track.

Each sample represents 50 ms. A final off-grid pose gets its own frame labelled with its actual time. The final frame remains visible for one display interval. Use another angle to inspect occlusions. Very brief contacts can be missing from every view. To inspect the exact images that reached an agent, use the [Debug archive](recordings.md).

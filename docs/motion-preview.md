# Reconstruct TIAGo’s head-camera motion

A [compact v2 recording](offline.md) stores poses, **not video**. The optional [source tool](../tools/motion_preview.py) rebuilds the occupied opening and uses CPU Cycles to render a new view from the simulated head camera at 20 fps. It does not replay the actions, run an agent, compute a grade or change the recording.

Use only your own trusted, completed recording. Keep the input and output private: the images may show a resident or the inside of a home. Checksums detect damage, not authorship. Do not load someone else’s run, cache or Blender files.

The same tool accepts a finished production run directory or its sealed tar before or after offline scoring. Use the matching checkout and engine. The manifest selects the original engine and device dispatch. The renderer uses sampled display states from the online log for lamps and screens. Original camera observations are unnecessary.

```bash
python -IB tools/motion_preview.py runs/episode.tar preview --renderer cycles --limit 1
```

## Render the first two frames

Continue the [kitchen example](offline.md#try-it-in-the-kitchen) from the checkout root, with the original environment active and the [CPU Cycles dependencies](tiago-smoke.md#see-the-kitchen-through-tiagos-head-camera) installed:

```bash
python -IB tools/motion_preview.py "$work/fridge" "$work/materials" --renderer cycles --limit 2
```

Open `materials/000000.jpg`. That example is a 100 ms wait, so expect two similar images. Each invocation needs a **new output directory outside the recording**, with an existing parent. Check for a successful exit and `preview.json`, written last. Discard partial output after a failure. The tool does not switch to a proxy or another device.

Omit `--limit` to render the entire sequence. Even one frame requires the full opening, the Blender worker and temporary scene libraries. Rendering can take much longer than the simulated motion. The limit caps output frames, not validation of the input.

## Read the images and timing

- Each JPEG uses quality 85. The upper 854 × 640 pixels show the material render. A separate 32-pixel strip labels it as a reconstruction and shows seconds since the opening. `preview.json` identifies the motion digest, task, episode, frame count and camera crop.
- Compact motion supplies 20 Hz samples plus the final pose. The tool uses each scheduled pose directly. Only legacy 10 Hz recordings need intermediate poses. For free and ball joints it uses MuJoCo’s relative rotation and position integration, not a linear blend of quaternion components. The camera follows the reconstructed head pose.
- Frame `i` is at `i / 20` seconds, strictly before `recording_s`. No pose is extrapolated. For example, 220 ms gives five frames at 0 through 200 ms. At constant 20 fps they display for 250 ms, including the final frame’s hold.
- **V2 captures lack a visual or force history.** Lighting, displays, liquids and other state not encoded in the poses may differ from the original simulation. Brief movements and impacts can be missed. These images cannot establish contact, force, safety or task success.

## Optional: make a movie separately

Import `000000.jpg`, `000001.jpg`, … as one numbered image sequence into a trusted local editor. Set the source rate to **20 fps** and disable frame blending and optical flow. Keep the labels for review. For camera-only output, crop from the top left at `(0, 0)` to width 854 and height 640, without resizing. Keep the reconstruction notice with any cropped copy. Export separately; the tool does not include a movie encoder.

## If the recording is rejected

Use a nonempty compact TIAGo Dual run in S02, S06 or HOME without mocap channels. Keep the v2 recording or the complete minimal scored run. A standalone `motion.bin` lacks the opening and version information. Use the matching engine and benchmark checkout, task files, assets, robot inputs and exact Python and MuJoCo versions. The tool checks the recording seals, motion layout, rebuilt opening, model fingerprint and first compact pose.

**Version matching also applies across v2 captures.** A different revision may pass lightweight integrity review but fail the preview’s code check. Do not edit the manifest to force a match. Online RGB settings do not affect offline `record`, which never acquires RGB.

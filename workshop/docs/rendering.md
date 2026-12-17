# Rendering a moving shot

Start with a short sequence. In a 30 fps interior we used three runs of 15 consecutive frames: a dark reflective surface, a slow hand moving past a cup, and a quick turn past a flat wall. The three shots expose different problems. A still can hide all of them.

## Separate the causes

Keep camera transforms, field of view, motion, display events, light rig, color transform and exposure identical across variants. Check that a still object actually stays still in world space. Track the render frame index independently of the scene clock if a worker resets the scene for each frame.

| Compare | Change only | What to inspect |
| --- | --- | --- |
| Adaptive vs fixed | Keep the cap and seed, disable early stopping | Crawling patches in flat shadows. A cap is not the number of samples every pixel received. |
| Fixed vs higher fixed | Raise the path count, e.g. 96 to 192 | Grain and reflection stability against measured frame time. |
| Fixed vs changing seed | Keep resolution, sample count and denoiser | Patterns stuck to the screen versus fresh grain. A fixed seed does not freeze moving ray intersections. |
| Denoisers | Feed each the **same** noisy linear image, albedo and normals | Edge loss and detail that appears or vanishes as the subject moves. A per-frame denoiser has no motion history. |
| Source vs delivery | Keep frame numbers and display transform | Ringing, banding and periodic changes near keyframes. |

These are isolated comparisons, not a grid. Stop after the first useful change and check another shot. In one Cycles study we used 1280×720, a fixed seed of 37 and fixed budgets of 96 or 128 samples as controls. We also tested 2560×1440 at 256 samples. Reducing that image to 720p combines four source pixels per output pixel: 1,024 samples per output footprint before overhead. Do not call it a cost-matched alternative to 512 native samples.

For a cutaway view, hide the roof from the presentation camera while keeping its light blocking. Compare that with a genuinely open roof using fixed exposure. Inspect contact shadows, window spill, glass and the darkest room. Adjust the light rig only after verifying the intended geometry. A brighter preview can conceal clipped windows or missing walls. After removing a prop, rerender even frames where it lay outside the field of view if its shadow or reflection could still affect the image.

## Measure a stationary patch

`flicker.py` consumes one contiguous shot of tightly packed grayscale bytes. This three-frame probe has values 10, 30, 10. Its center differs from the mean of its neighbors by 20 gray levels.

```sh
python -c 'import sys; sys.stdout.buffer.write(bytes([10,30,10]))' | python tools/flicker.py --width 1 --height 1 --frames 3
```

For your own local shot, an optional FFmpeg example extracts 45 frames from a fixed 32×32 patch. Change the coordinates to land on a static surface and avoid cuts.

```sh
ffmpeg -v error -i shot.mp4 -vf 'crop=32:32:160:96,format=gray' -frames:v 45 -f rawvideo -pix_fmt gray pipe:1 | python tools/flicker.py --width 32 --height 32 --frames 45
```

The tool reports adjacent mean absolute differences, the range of frame means, and the 95th percentile of per-center mean absolute deviations from the two neighboring frames' average. Units are 8-bit gray levels. Frame indices start at zero. A smooth brightness ramp can have **zero** center deviation but a large range. An exactly repeated crop could mean a stable surface or a stalled stream. Compare source and decoded frames in the same grayscale range.

For moving shots, align both neighbors to the center, reject inconsistent correspondences and newly exposed areas, and report how many pixels remain. Never score a three-frame window across a cut. In an earlier 55-shot edit, 4,448 frames gave 4,338 eligible three-frame centers. The decoded flat regions showed a recurring increase around internal keyframes. The same locations changed less before encoding. That prompted an encoder comparison rather than a more expensive lighting pass. The simple fixed-crop tool does not implement motion compensation.

Keep lossless plates for measurement. For review, play the actual delivery at speed and step through the worst windows. Check thin rails, fingers, reflections, subsurface shadows and labels. Reject any apparent improvement that smears a moving edge or leaves a second silhouette behind it.

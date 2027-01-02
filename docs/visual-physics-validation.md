# Validating observations and physical events

Use a new batch when comparing agents. These changes affect their observations and liquid dynamics. Keep archived episodes, their renderer and their original model binding together. An old radius-only recording can still draw a disc but cannot recover the missing wet-cell geometry or event sequence.

## What to check

* Pour repeatedly onto a stool, move the stool, and inspect both the film and the floor. Elevated films are capped by a sampled support radius. Excess is transferred down, with composition and volume. This approximates runoff. A blocked impact can resolve to an open grid cell within 35 cm or stay confined. The floor mesh uses runs of wet cells and preserves dry gaps. Compare the field and rendered state as well as the volume before evaporation or absorption.
* Check the aquarium diffuser against its device state in both directions. Check that the feeder's contents remain readable through the acrylic. The transparent material changes are per actor and slot because the native library can share glass with unrelated objects. Compare white surfaces and brushed metal with a fixed camera and identical warm-up.
* Compare near and far depth returns with the calibrated range. Invalid axial depth is NaN, including out-of-range disparity perturbations. TIAGo wrist colour and depth share an offset virtual optical frame. Its offset in the camera housing frame is (0, 55, −20) mm, aimed at the previous optical axis 140 mm ahead. The physical housing, mass, collision geometry and exterior mesh are unchanged.
* Inspect recorder events of type `device_state`. The feeder is sampled after each physics step. The remaining monitored devices use ten-step samples and a final sample. Each device gets an initial state and subsequent changes. A press, a gate stroke, passage and arrival have different meanings. Event counters cannot recover exact times for changes between samples. Events are for review and do not instruct the agent or assign a score.
* For a call, check activation and reset on the line. For a radio transfer, compare band, station and playback on both sets. Use the knob in Motion to check volume. For kettle, bottle warmer, sterilizer, dispenser, wipes warmer, pail and humidifier, check transitions alongside the actual vessel, lid or stream. A lit lamp alone cannot prove what a device delivered. Inspect the ball exit, basket spin and handoffs in Motion or video.
* Check failed calls in the retained log. A missing diagnostic is labelled explicitly. Raw Python standard output and tracebacks are excluded from the projected failure reason.

## Development timing

For continuous Lumen development batches, a shared target in microseconds per simulation step can be supplied in the batch YAML.

```yaml
dev:
  images: lumen
  step_wall_us: 2500
```

Continuous runs default to 1000 µs per 1 ms physics step, including formal submissions. Only development runs can override the period, from 1000 to 100000 µs. A 2500 µs target gives at most 0.4 simulated seconds per wall second. The loop offsets up to 100 µs of sleep jitter. A slow step clears the schedule. No integration steps are skipped. Recovery replay, scripted physics and offline rendering run without this limit. Streaming changes how often images are delivered and leaves the clock unchanged.

## Layout and video checks

```sh
python tools/home_layout.py S02-10
python tools/home_layout.py S03-13 --offset-m 0 -0.50
python tools/trim_views.py review head.mp4 follow.mp4 --remove 3 6
```

The layout probe translates room-local starts into the furnished apartment, places occupants and settles for 600 ms. It does not port room-specific service setup, object references or scoring. It never searches for an alternate start automatically. S03-13 is a useful negative control where the movable foyer rug can prevent G1 from acquiring load on the fixed floor. The explicit offset checks an alternate pose only.

The trimming tool accepts silent constant-rate videos with matching frame counts, rates and zero starts. Supply paired views of the same timeline. Removal ranges are half-open playback seconds even for sped-up movies. The tool checks both outputs, writes a shared frame manifest and requires a new directory. It performs no automatic stillness detection.

Run `python -m pytest -q tests/render/test_visual_physics.py tests/behaviors/test_local_dispatch.py` after rebuilding the device accelerator. Also run the normal suite and the render and stress tests with each engine. A passing layout or opening smoke test alone cannot certify task completion or score equivalence.

# Validation examples

These are the checks we use when a shelf looks solid but drops objects, a clean still flickers in motion, or a camera meets its average frame rate and still misses the action. The command-line examples use invented measurements. You can run them without a simulator, models, assets or a GPU.

| Question | Field notes | Tool |
| --- | --- | --- |
| Did the right assets make it into the house? | [From a room to a home](docs/assembly.md) | [Check the pack](tools/verify_pack.py) |
| Which contacts should I test first? | [Drops, seams and thin panels](docs/physics.md) | [Plan drops](tools/plan_drops.py) · [Find crossings](tools/panel_crossings.py) |
| Did the shimmer appear before or after encoding? | [Rendering a moving shot](docs/rendering.md) | [Measure a static crop](tools/flicker.py) |
| Was a new observation ready in time? | [A camera that can see the action](docs/observation.md) | [Check cadence](tools/cadence.py) |

**Why can a ball stop above an empty cup?** A single convex collision shape can seal the opening even when the rendered rim looks perfect. [Compare the visible surface and the contact model](docs/collision-and-timing.md), then use paired drops to distinguish an alignment error from a seam or a timing regression.

**Did compression fail after a restart?** [Recover a batch after an interruption](docs/recording-recovery.md) explains when a depth file becomes an archive member and why a working directory may still be present.

## Try it

From `tools/validation/`, use Python 3.11 or newer. Only the standard library is needed. Each tool reads local inputs and prints JSON. The tests use a temporary directory.

```sh
python tests/test_tools.py
python tools/cadence.py examples/observations.csv --hz 5 --slots 6
```

The second command catches two different failures. Slot 2 finished **222 ms** after release even though its camera state was only **182 ms** old. Slot 4 was skipped. Four of six observations met the 200 ms budget. The longest gap between usable observations was **410 ms**. Add `--strict` to make misses fail a build.

For a change you expect to keep, save the input, command, tool revision and output together. Repeat on an unchanged baseline first. Most of the mistakes below survived a single attractive screenshot.

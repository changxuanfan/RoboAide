# Why a cup can look right and still fail a drop test

A single convex hull around a cup can match the rim and outside walls while closing the opening. The renderer will still show an empty cup. A small ball dropped into it will stop in midair. Start with two questions: where does the simulated shape disagree with the visible object, and does that disagreement change the intended interaction?

## Measure both directions

Put the visible triangles and the collision vertices in the **same frame, at the same pose, in metres**. Evaluate the visual object's transforms before sampling. For a moving part, apply its body transform once. For the final check, read back the geometry the simulator compiled: a vertex cap can change a hull even if the source mesh never changed.

| Measurement | What a large value suggests | A useful control |
| --- | --- | --- |
| Fraction of sampled visual points outside every hull by more than a tolerance | Objects can sink into the surface. | Plot the worst points on the support and grasp faces separately. |
| Distance from sampled collision faces to the visible solid, outside only | A hand may stop before touching the visible handle. | Report the 99th percentile and the maximum in millimetres. |
| Fraction of sampled collision volume outside the visible solid | A cavity may be partly blocked. | Drop a probe through the opening at several offsets. |

**A check with known geometry.** Use the eight corners of a 10 mm cube as the hull and its twelve outward-facing triangles as the visual surface. With both centred together, all three errors should be zero to numerical precision. Then move just the hull by 3 mm on each axis. In a small CPU check with 512 samples on each surface, 56.05% of the visual samples missed the hull by more than 2 mm, and the 99th-percentile protrusion was 4.31 mm. The volume score still read **0%** at a 5 mm threshold. A single green number would have hidden a large alignment error. The percentages are sample estimates, not acceptance limits.

For an open vessel, try a floor slab and a ring of separate convex wall sectors. Check that every sector survived the hull build. A missing wall can let the probe escape; merging opposite walls can fill the opening. A positive test should enter the vessel and settle below the rim. A negative control should land on solid material outside the opening. Check several sizes and approach angles before accepting the fit.

## Diagnose a jump before changing contact parameters

Log kinetic **plus gravitational potential** energy for the moving assembly at consistent step boundaries. Looking only at kinetic energy can make an ordinary fall look like an unexplained gain. Compare the signed distance used by the contact solver with a separate geometric distance for the same pair and instant. A strong predicted contact across a gap calls for a different investigation than a real initial overlap.

For a sharp rise near first impact, inspect the contacting piece IDs and orient both normals into the moving object. Two distinct pieces of one supporting body can produce conflicting normals along a seam. Replay the same drop away from that seam, then with the neighbouring pieces replaced by a single flat support. A result that follows the seam points to a geometry problem. Preserve the original trace and the negative control, including cases that do not reproduce.

## Separate a timing regression from a busy machine

1. Freeze both builds. After a geometry edit, refresh self-contact exclusions and settle each model again. Check the number of awake bodies and active contacts before comparing step costs.
2. Warm up the real application step, not a handwritten copy. Restore both simulator state and any controller state at the start of each repetition. Keep sleep settings, thread count and CPU placement fixed.
3. Interleave baseline and candidate measurements. Save each paired difference, the median and the range. Measure thread CPU time for compute and elapsed time for user-visible latency. A long wall-clock delay with little CPU use warrants a quiet rerun.
4. Record worker sequence and host load. A slow first round during oversubscription is a reason to repeat the case, not a reason to discard it. If the delay persists late in a quiet run, isolate the modified object and its collision neighbours before changing the whole model.

## Why a faster collision check may barely change a whole-house run

A turn in an occupied kitchen and dining room exposed a cost that a quiet house hid. Many candidate pairs shared the same moving shape. Even a short wait after the turn was expensive: a stationary robot command does not mean that nearby objects have settled. Count candidate pairs, awake bodies and final contacts separately. A small contact list can still be expensive to produce.

In an **engine experiment, not part of the distributed runtime**, we reused each shape's displacement and sweep bound within one collision pass. Rotation still contributed to the bound. We applied the thickness test separately for each partner: the same movement can matter against a thin wall but not a thick one. We discarded the cache after the pass, even if the next pass had the same simulation timestamp. Clearing a large temporary table on quiet steps cost enough to matter, so we initialized only the validity flags and filled entries on demand.

### Use two baselines

- **Official package vs. candidate:** measures the net change a user would see, including differences in the build.
- **Unmodified source vs. modified source, built alike:** isolates the edit. Match the source revision, compiler, floating-point flags, vector instructions, link-time optimization, thread pool and dependencies. An unmodified rebuild can itself be slower than the official package.

Check binary compatibility before timing. A native contact test once passed even though the Python bindings and the engine used incompatible C++ string layouts. In an isolated environment, verify which library loaded, round-trip short and long names and vectors through `MjSpec`, compile a scene and compare its initial state. Stop at the first mismatch.

### Time the path the user waits for

Use a frozen state to locate a cost, then replay a continuous sequence without resetting between actions. Include a quiet interval, a loaded movement and its settling period. Compare the actual room and the whole house separately. In the kitchen case, the main gain came from filtering candidate pairs during the turn and subsequent wait. The same change barely affected the quiet whole-house loop.

For an edit intended to preserve results, compare the ordered contact pairs, positions, distances, frames, constraint forces, sleep state and integrated motion after every step. Check responses, warnings and scores as well. Keep safety and sampling rates unchanged. Matching the final pose alone can hide a transient impact.

**Example with invented numbers.** A 1 ms simulation step needs at most 10 ms of wall time on average to sustain 0.1×. Suppose the measured loop takes 17 ms, of which the application step takes 15 ms, including 4 ms of collision work. Halving collision time saves 2 ms on that path: the loop now takes 15 ms, not 8.5 ms. Do not add the three nested timers. Even eliminating all 4 ms would miss the target. Profile the remaining step work before trying more collision settings.

Report simulated seconds divided by elapsed seconds for each boundary: application step, loop including monitoring, and complete calls including response handling. Report initialization separately. Say whether rendering, model inference and verification were timed. A physics-only rate is not a camera frame rate or an end-to-end agent result.

[Plan a drop test](physics.md) · [Schedule device updates](behavior-scheduling.md) · [Back to the workshop](../README.md)

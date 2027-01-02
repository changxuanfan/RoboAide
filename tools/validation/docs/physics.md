# Drops, seams and thin panels

A dropped part can end up resting on **the same chair** even after passing through the seat. A final check of the support name misses the crossing. Record the path through the panel, not just the resting pose.

## Cover the inventory first

```sh
python tools/plan_drops.py examples/inventory.json --budget 6 --seed 7
```

[The inventory](../examples/inventory.json) defines three objects, four named support points and two heights. The first four probes cover all three lists. Two more probe distinct combinations. The full product has 24 entries. The planner shuffles each axis independently, then samples integer indices for the extras without building the product. A budget too small for marginal coverage is rejected rather than silently dropping an object.

Use one inventory per group of compatible choices. Include a center, edge or seam as separate support points where relevant; use physically possible release heights. Save the generated JSON. The exact list matters more than the seed. Keep replays of known failures separately. If a release intersects geometry, mark it skipped and choose a new partner. Count what actually dropped and what it hit. The planner alone cannot know either.

## Catch a crossing

```sh
python tools/panel_crossings.py examples/panel.csv --thickness-mm 9
```

[The trace](../examples/panel.csv) describes an invented 4 mm part falling through a horizontal 9 mm panel. The part is wholly buried at 2 ms. The last sample wholly above and the first wholly below bracket the crossing at **1–3 ms**.

To generate a trace for a moving shelf, use the shelf's frame at **each physics step**. Pick a point `p` on the top face and an outward unit normal `n`. For each world-space vertex `v` of one rigid convex piece, compute `dot(v - p, n)` in millimeters. Record the minimum and maximum as `low_mm` and `high_mm`. The top is zero and the bottom is negative thickness. Set `inside=1` only while the entire projected footprint lies over solid panel material. A hole, seam or edge exit breaks the continuous track. Check pieces separately for compound shapes.

These are sampled intervals, not exact impact times. A thin part can cross between two samples. A large part can intersect without ever becoming fully buried. A clean report does not certify edge cases, rotations between steps or deformable surfaces.

## Compare the contact surface with the visible surface

Use the same pose, units and part-local frame. Sample both surfaces by triangle area, with a second set of samples on handles, lips, openings, switches and support patches. Keep the two directions separate:

- A look sample outside the collision volume can be reached visually before contact. Measure how deeply a probe enters the visible part before it stops.
- A collision sample beyond the visible surface can stop a probe in empty space. Measure that gap separately. A broad tabletop can dominate an average and hide a bad handle.

Report the median, upper tail, worst patch and sample coverage in millimeters or percent as appropriate. Flag missing shapes separately. For a non-watertight surface, compare first hits along the intended approach instead of assigning an unreliable inside/outside sign. For openings, compare a swept insert against the free space: matching the outer silhouette alone tells you very little.

## When a small net force hides a squeeze

In a drop test, a calculator sank into a washer top. The underside of the cover pushed down while the backing pushed up. Both pieces belonged to the same rigid body. Their forces nearly canceled, and the trapped part barely moved. Neither a small net force nor a quiet energy trace ruled out the jam.

A row number is not a contact ID. For each pair, save the body and collision piece names on both sides, the contact point and the normal directed into the dropped object. Read and copy the force before stepping again. Match it to the pose that generated the contact, not the next pose. Distinguish retained contacts on sleeping bodies from fresh impacts.

- **Support:** Rotate the forces into world coordinates, include friction and sum the signed vertical components. Compare with weight only at rest and account for other supports.
- **Squeeze:** Record each side's normal load and how long the loads overlap. To report pressure rather than force, you also need a contact area.
- **Impact:** Integrate force over the impact interval. Compare with the change in momentum, including gravity, other external impulses and any separate velocity correction.

Inspect the [first change in contact direction](collision-and-timing.md), not just the peak. Probe just outside the loaded face. Does the probe enter another piece of the same body, or is this a real edge?

Replay the failing drop alongside a slow release, an edge drop and an ordinary placement with the intended object. Reserve other angles and spins for a final test after tuning. Check that the part did not simply pass through or slide off the support.

## Choose the repair

| Symptom | Check before changing contact settings |
| --- | --- |
| The cup looks empty but nothing fits inside | Inspect the collision cross-section. A single convex hull closes the mouth. Sweep the intended insert through the cavity. |
| A hinge jumps on release | Run a no-command hold, then release. Compare stored and authored poses, limits and preloaded constraints. |
| A flat seam throws a resting object | Inspect overlapping adjacent proxies. In one fit, adding 0.75 mm per box increased the deepest overlap from 4.3 to 5.2 mm. Restore the original faces before increasing stiffness. |
| A part passes through a shelf | Replay with finer time steps and log depth, normal and contact duration. If the shelf really needs thickness, change both meshes, preserve the support plane and recheck drawer clearance. |
| A smaller collider count breaks depth sensing | Protect sensor frusta and joint sweeps during simplification. A neighboring wrist piece once intersected the rays about 0.2 mm from the lens. Test near and far surfaces after each merge. |

For an energy jump, log kinetic, gravitational and elastic energy, then account for actuator work, moving supports and scripted resets over the same interval. Compare a passive run with the commanded one. A higher kinetic peak alone does not establish artificial energy gain.

For a dial or latch, start below the target and apply a bounded force or torque through the intended contact. Record effort, travel and state after release. Distinguish an object that cannot reach its own stop from a robot that cannot approach it. A scripted pose assignment tests neither. For simulated handovers, check unintended contact, contact duration, release and clearance separately; proxy contacts do not establish safety around people.

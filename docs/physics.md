# Physics and contact checks

The [physics settings](../roboaide/physics/model.py) and [material rules](../roboaide/physics/materials.py) specify model choices, not universal measured properties. A render mesh is not necessarily a collision shape. Use the [contact table](../roboaide/physics/contacts.py) to distinguish live contacts from records retained when bodies sleep.

| Setting | Source default | Interpretation |
| --- | --- | --- |
| Time step | 0.001 s | Simulated time per step, not wall-clock rate |
| Integrator | Discrete | Supports the model’s flex settings |
| Friction cone | Elliptic | Contact friction model, distinct from material coefficients |
| Speculative contact | Enabled | Not a guarantee that every thin surface is impenetrable |

## When to inspect a run

In isolated tests, a small object briefly penetrated a thin drawer bottom after a short drop and passed through it after a harder impact. Overlapping support shapes trapped a light object in another test. A ladle striking a towel showed an unexplained rise in mechanical energy. These examples do not tell us how often a task is affected. Inspect the [path through the support](../workshop/docs/physics.md) and [energy around impact](../workshop/docs/collision-and-timing.md), not just the final pose.

For Unitree G1, an accepted starting stance does not establish that both feet bear weight. Check foot support and base drift from the first controller update. Stable starts have not been verified across all G1 requests.

## Reading contact counts

For the seated resident in S02 and the primary resident in [home mode](home-mode.md), the harness checks both normal force by body part and clearance. A gap of **3 mm or less** between the robot and resident fails even without pressure. `person_contact_count` includes gap-only violations. Simultaneous gap and force readings on the same part count once. Only D02-10 and D02-11 extend this force scan to [eligible held objects](../benchmark/s02/services/_d02_access.py).

When [replaying a run](tiago-task.md#comparing-kitchen-runs), use the original code, dependencies and scene pack. A missing force reading in an older log is not a measured zero.

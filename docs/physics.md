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

## Contacts during a run

The engine resolves contacts at its normal step. Physical switches and other devices can read the contact table, including retained contacts for sleeping bodies. The recorder keeps the resulting motion at 20 Hz. It does not archive a contact graph or forces for each step. A video can show an impact or displacement, but a brief contact between frames can be invisible. See [recordings](recordings.md) for numerical instability and interruption handling.

## Wheelchair contact

The rear rolling cylinders use a dedicated floor collision bit. The room and apartment builders also update the body masks after changing geometry masks. In S02 and S04 this can raise the wheel axes by about one millimetre relative to older openings where smaller rim pieces carried the load. D02-22 raises the initial loose garlic bulb by the same amount so it can settle in the resident’s open hand. Gravity and contact keep it there. Compare older trajectories with their matching scene setup.

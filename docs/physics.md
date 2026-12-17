# Physics and contact checks

The [physics settings](../roboaide/physics/model.py) and [material rules](../roboaide/physics/materials.py) specify model choices, not universal measured properties. A render mesh is not necessarily a collision shape. Use the [contact table](../roboaide/physics/contacts.py) to distinguish live contacts from records retained when bodies sleep.

| Setting | Source default | Interpretation |
| --- | --- | --- |
| Time step | 0.001 s | Simulated time per step, not wall-clock rate |
| Integrator | Discrete | Supports the model’s flex settings |
| Friction cone | Elliptic | Contact friction model, distinct from material coefficients |
| Speculative contact | Enabled | Not a guarantee that every thin surface is impenetrable |

A drop ending on the expected support does not rule out an earlier crossing. Check both the path and final pose. Compare impulses and speeds at impact rather than extrapolating from one still image. For bounded sampling and a thin-panel diagnostic, see the [physics workshop](../workshop/docs/physics.md). The source defaults and examples are not a stability certification.

# Physics and contact checks

The [physics settings](../src/robocare/physics/model.py) and [material rules](../src/robocare/physics/materials.py) specify model choices, not universal measured properties. A render mesh is not necessarily a collision shape. Use the [contact table](../src/robocare/physics/contacts.py) to distinguish live contacts from records retained when bodies sleep.

| Setting | Source default | Interpretation |
| --- | --- | --- |
| Time step | 0.001 s | Simulated time per step, not wall-clock rate |
| Convex collision tolerance | 1e-9 | Limits spurious torques at wheel contacts on large flat supports |
| Integrator | Discrete | Supports the model’s flex settings |
| Friction cone | Elliptic | Contact friction model, distinct from material coefficients |
| Speculative contact | Enabled | Not a guarantee that every thin surface is impenetrable |

## When to inspect a run

In isolated tests, a small object briefly penetrated a thin drawer bottom after a short drop and passed through it after a harder impact. Overlapping support shapes trapped a light object in another test. A ladle striking a towel showed an unexplained rise in mechanical energy. These examples do not tell us how often a task is affected. Inspect the [path through the support](../tools/validation/docs/physics.md) and [energy around impact](../tools/validation/docs/collision-and-timing.md), not just the final pose.

## Basin overflow

The fixed bathroom vanity uses the capacity from its cavity table. The opening radius determines which streams it catches. Water above capacity runs off the front edge into the floor spill model. This approximates runoff without simulating a sheet of water on the counter. The floor model can affect friction, so overflowing episodes can evolve differently from older runs.

Older Motion files retain the spill locations that were recorded, including any water shown at bowl height outside the basin. Keep the original build for resuming an unfinished episode. A [compatible video export](motion-preview.md#check-a-different-installation) checks the recorded inputs and reuses their visual state.

## Robot commands and placement

TIAGo Dual starts each nine-roller wheel half a roller pitch (20°) from the single-roller balance point. This gives the parked wheel two supports. The placement code leaves the wheel free to roll during operation. For RB-Y1, each caster wheel has its centre of mass on the axle in its own local frame. Run `python -m pytest -m stress tests/robots/test_robot_inertias.py` to check the compiled inertial frames and measure uncommanded motion on a level floor.

G1 starts from a balanced joint configuration. Run `python -m tools.calibrate_g1_stance --engine rm` to reproduce the level-floor reference. During placement the controller checks that each foot carries at least 10 N on low static support. If a candidate fails this check, the clearance search can try another nearby point within its existing radius. Check both the first pose and the settled pose when changing floor geometry. A new stance can move a wrist camera even if the base target is unchanged.

A new command for an occupied group preempts that action. Its old ID cannot stop the replacement. Each multi-group action and each batch stops its remaining groups on failure. Emergency stop applies to the robot as a whole. A stopped base can still roll, and a loaded arm can still move.

* TIAGo follows controller trajectories for `home` and joint commands. An aborted trajectory fails the job. A hand with its drive off requires a positive `gripper` force before `home` or hand joint commands.
* RB-Y1 base duration specifies the hold after acceleration. The action includes acceleration, the hold and braking. The reported wheel odometry translates the axle estimate to the base origin 228 mm behind the axle. Slip still affects that estimate. A persistent gravity compensation or impedance mode keeps a running job until stopped, canceled or replaced.
* G1 checks the measured response to a posture command at the policy rate. A zero interpolation duration can still require time to settle. Its Dex3 gripper reports a projected clearance between finger groups. This can reach zero when the fingers wrap around an object. Check pressure on both sides. During a full close, the controller filters the smaller opposing pad load with a 20 ms time constant. It holds the current motor targets at 40% of the requested force to reduce continued curling after contact. This threshold controls the ramp. Actual forces still follow the contact dynamics and motor torque limit. Partial openings remain position commands. Reissuing the same opening keeps the live finger targets while updating the torque limit. Opening the hand, disabling its drive, stopping the job, pressing emergency stop or issuing a new hand pose ends that hold. For a flat plate, try a centre near `[0, 0.006, 0.018]` m in the end-effector frame with thickness along local y. Shape and approach affect contact.

On all three robots, zero requested grip force disables the hand drive. A positive force restores it. The parallel grippers start new moves from measured finger travel, including after contact or a period with drive disabled. Their reported force estimates motor effort, which can also be present during free motion. G1 estimates grip pressure from its contact sensors. The grip setting controls the motor limit, and contact peaks can exceed the requested value. These simulation settings have no real-world safety calibration.

### Reproducing a grasp check

From a checkout with the robot sources and simulation dependencies installed, run `python -m tests.robot_grasp_check --engine rm` or select `--engine official` in a fresh process. Add `--robot g1`, `--robot tiago_dual` or `--robot rby1a` for one model. The check runs without a renderer and prints one JSON record per trial.

The [test](../tests/robot_grasp_check.py) uses free 50 g plates, 80 mm wide and 24 mm deep. Each hand closes at a requested 10 N around a plate supported for two seconds by a compliant fixture. After removing the fixture, the test waits one second, repeats the close request under a new action ID, commands a −0.15 rad change on the first arm joint, then opens the hand. It checks both sides of the plate using MuJoCo contact forces, tracks the plate relative to the hand, and checks the action records. Each model also runs a control trial with the hand left open.

The parallel grippers take plates 10, 20, 30.8, 40, 60 and 80 mm thick at the end-effector origin. The thickness axis is local x on RB-Y1 and local y on TIAGo. G1 uses the four thinner plates. For 30.8 and 40 mm the test uses the fingertip offset above. The 10 and 20 mm plates can slip at that placement. The test instead centres them at `[0, 0.012, 0.018]` m, with local z increased to 0.021 m for the right hand on the 10 mm plate. It rotates those thin plates by 0.3 rad about local x. These are selected test placements. A different approach, surface, weight or load direction can change retention and peak forces.

## Rest and reactivation

Ten objects set `sleep_tolerance` on the free root in their own `object.json`. The first two body user slots hold a marker and the tolerance. When these roots are counting down to sleep and the scene tolerance is looser, the project step delays sleep while a linear or radius-weighted angular component reaches 1 mm/s.

Articulated chains can nearly stop for an instant when they reverse direction. The step checks the speed of individual links before putting those chains to sleep. A freely rolling sphere or cylinder with a single collision shape also gets a support check near the end of the sleep countdown. Gravity can keep driving it on a slope. Braced objects, compound shapes and very small residual accelerations need separate tests.

Contact, force and device changes can wake a tree. Some measuring devices need continuous force updates even when they look still. Test settling, a fresh wake without applied force, and motion after removing a small load separately. An unchanged pose during sleep alone says little about residual motion.

## Thin supports and impact replay

On selected supports such as drawer floors, shelves, the high chair tray and the washer cover, the model estimates how far each approaching contact might travel before viscous damping slows it. The estimate adds existing compression to the approach speed times half the contact time constant. Normally the reference distance is the panel half-thickness. When a body with a single geometry hits a marked rigid panel or backed liner, use the geometry's smallest local bounding-box dimension, clipped to 50–100% of that reference distance. A small protrusion on a compound body leaves the reference distance unchanged. Thin pieces can then decelerate before full burial. Rugs retain their original response. Extra damping increases smoothly between 80% and 100% of the chosen distance for approach speeds above 0.3 m/s. The reference spring stays unchanged. The solver still integrates the motion at 1 ms. The supported kitchen towel uses a separate contact class to reduce conflicting loads between its pieces.

The panel response uses the first two geometry user fields for opt-in and runs in [the project step](../src/robocare/physics/step.py). Calling MuJoCo directly omits this part of the contact model. Fast impacts can produce higher peak forces and different rebounds. Check the force impulse as well as the peak. These settings have no real-world safety calibration.

With the matching asset pack and simulation dependencies, run `python -IB tools/check_contact_response.py` from the checkout. Add `--engine rm` to select RM. The [isolated regression](../tools/check_contact_response.py) checks for complete burial and transit through the drawer floor, opposing loads on the washer and mechanical energy gain after a recorded ladle contact. Additional drops test the high chair, two storage units, the scale, rugs and a folding ramp. The report distinguishes an object passing through a support from simultaneous opposing forces that can trap it inside. These controlled tests use specific release heights and orientations. Other drops can behave differently.

## Contacts during a run

The engine resolves contacts at its normal step. Physical switches and other devices can read the contact table, including retained contacts for sleeping bodies. The recorder keeps the resulting motion at 20 Hz. It does not archive a contact graph or forces for each step. A video can show an impact or displacement, but a brief contact between frames can be invisible. See [recordings](recordings.md) for numerical instability and interruption handling.

## Wheelchair contact

The rear rolling cylinders use a dedicated floor collision bit. The room and apartment builders also update the body masks after changing geometry masks. In S02 and S04 this can raise the wheel axes by about one millimetre relative to older openings where smaller rim pieces carried the load. Compare older trajectories with their matching scene setup.

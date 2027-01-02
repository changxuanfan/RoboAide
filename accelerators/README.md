# RM and native device dispatch

Setup installs RM and the official MuJoCo core at **4.2.0**. Use a fresh checkout
for this version. Run `./robocare.sh setup --check` to inspect both builds and
`./robocare.sh verify` to compare recordings in separate processes.

Keep the same engine, bindings, plugins, device extension, source and assets for the entire
batch, including restart and explicit physics audits.

## Install RM

For a new installation, follow [the full setup](../docs/install.md#install-the-full-simulator). It includes both engines. The manual steps below are for developers rebuilding the native runtime.

Start in the checkout root with the [simulator dependencies](../docs/running.md#before-simulating-a-room)
and CPython 3.13. The tested target is Linux x86-64 with AVX, Clang 20, LLD 20, libc++ 20, CMake, Ninja, curl,
patch and the Python development headers. Use a clean directory without spaces for the build.
The source download is about 90 MB. The installer writes the core under `.runtime/mujoco/` and builds
the device extension in place. It leaves the system installation unchanged.

```bash
python -m pip install 'Cython>=3,<4' 'setuptools>=77' wheel
work=$(mktemp -d)
CC=clang-20 CXX="$PWD/accelerators/rm/clang++.sh" python accelerators/rm/build.py "$work/inputs" "$work/build" --fetch --arm RM
CC=clang-20 python accelerators/install.py "$work"/build/dist/mujoco_core-*.whl
python -m pytest --physics-engine rm
python -m pytest --physics-engine official
```

The source and patched file checksums are in [lock.json](rm/lock.json). Omit `--fetch`
to use the verified input cache offline. Use `--arm A` in a separate directory to
build the unmodified source control for development. Only install trusted local wheels.
With Clang and `ld.lld-20` on PATH the RM engine uses ThinLTO. Without LLD the build
uses standard linking. The build log identifies the selected path. Use the same
linker on every host that must resume or replay the same recording. ThinLTO drops
private symbols with path-dependent suffixes before computing the build ID.
The scheduler build omits compiler debug sections that embed local paths.
With the same compiler, dependencies and build settings you can rebuild it in another
checkout. Keep the exact wheel and compiled extension for later playback. Runtime checks
still require identical binary hashes, including for recordings from earlier builds.
For an upstream update, repin the inputs, review every file listed in `patched`, build
the unmodified control and RM, and compare trajectories and recovery again.

## Run a Benchmark episode

With the scene and robot files installed, use a new output folder for each run.

```bash
printf '%s\n' '[{"tool":"wait","args":{"seconds":0.2}},{"tool":"done","args":{}}]' > "$work/actions.json"
python -m robocare.harness run benchmark/s02/tasks/s02-02 --script "$work/actions.json" --runs "$work/runs" --images mujoco
python -m robocare.harness review "$work"/runs/*
```

`--images mujoco` selects the diagnostic image backend only. Omit that option to use
the normal camera renderer.
[Render the motion for human review](../docs/motion-preview.md). Add `--debug` to retain requested RGB and depth images. A batch may
set top-level `engine: official` or `engine: rm`. Set `dev.debug: true` for a Debug batch.
The engine selection and native fingerprints are frozen with the batch.

Python callers can pass `engine="official"` to `run_task`, `run_inproc` or `prepare_run`.
If importing drivers or scene modules first, call `robocare.acceleration.configure()`
before those imports. An incompatible loaded engine, missing RM installation or missing
native scheduler stops the launch. Start a new process to change engines.

## What runs in native code

All rooms and HOME use the same engine. Activity follows MuJoCo trees and
contacts across room boundaries. An object can wake when hit, moved directly,
or updated by a device writer. The robot's room does not determine eligibility.

* Sparse and dense passes use MuJoCo's covariance frame and sweep axis.
  Even a slight gap at the end of a step can generate a speculative contact.
  Keeping the same projection and float rounding on the sweep axis prevents a
  distant wake from changing those contacts when the active count crosses a
  threshold. Large models can compute this frame while another worker
  selects the collidable bodies. Both passes retain their input order.
  With at most 240 active bodies and flexes in a sparse pass, workers can
  project them independently before grouping their bounds in body order,
  12 per group. A worker first tests each passive object's loose bounds
  against a group, then against individual members.
  Only a possible overlap requires a tight projection. The workers own
  disjoint ranges of the pair buffer. The engine merges them in input order
  before the normal filters and final sort by body signature. Larger active
  sets use sweep and prune.
* For eligible lists of 96 to 1024 body pairs, workers can traverse rigid
  bounding volume trees in parallel. A rigid pair missing a tree can also
  use the parallel screen when speculative contacts are off. Each worker
  stages at most 64 geometry pairs per body pair in unused buffer space.
  Insufficient space, excessive depth or overflow triggers serial processing.
  The serial loop applies exclusions and explicit pairs before allocating
  contacts. Tree hits retain their original sort. Direct hits retain the
  nested geometry loop order.
* After a batch, participating helpers poll the pool epoch for up to 1024
  pause iterations before parking. This trades some CPU time for lower
  wake latency between collision stages. One participant bypasses the pool.
* For large models the worker pool can process separate world subtrees in
  parallel during kinematics and force sensing. Each worker clears and
  accumulates applied forces for complete subtrees. After contact forces
  have been added, each subtree propagates accelerations and sums child
  forces in the original order. The caller adds the roots to the world
  after the workers finish.
* The smooth Newton solve can use a compact system with at least 512 total
  degrees of freedom and at most one eighth awake. It checks tree boundaries,
  active mass rows, numeric ranges, metric terms and scratch space before
  dropping disconnected trees. A failed check selects the full solve.
  The warm-start cost can also use a reduced mass product after checking
  that all omitted acceleration differences are zero.
* With one active tree, the discrete Newton path can omit the stiffness
  matrix of fully sleeping simple flexes. Each step checks the sleep state
  again. A vertex wake, an interpolated flex or a second active tree
  restores the general assembly.

The RM discrete solver also considers minimum-degree ordering
for sparse rigid Newton islands with elliptic friction. It requires at least
384 degrees of freedom, 768 constraint rows and at least half the rows
(rounded down) in the cone state at the initial iterate. These empirical
thresholds limit graph construction on small, nearly settled problems.
MuJoCo still checks symbolic work savings and stack space. It recomputes
the ordering for each system and refactors the current numerical values.
The floating-point elimination order can change, so a collision sequence
can diverge from the official engine. Use a separate results series for each engine and version.
In fixed-input tests, contact with a crowded table changed subsequent
arm completion outcomes in S05-08. Preserve this case when comparing
against the official engine. Never resume an earlier engine's trajectory
with a different solver.

Within one sparse Newton solve, the discrete path can reuse column
offsets for three-row Cholesky supernodes. This includes the initial
scatter from Hessian rows into factor rows. It batches up to six descendants
with matching prefixes, preserving their accumulation order. This requires
cone folding, at least 384 degrees of freedom, at most 131072 factor
entries and either 384 cone rows or 1536 total constraint rows. The
symbolic plan uses at most four integers per factor entry (2 MiB).
If it does not fit, the original scatter loop remains available.

For a large island, RM can also combine cone assembly and factorization in
one dispatch to at most four lanes in the existing pool. Each lane writes
disjoint Hessian rows in contact order, then factors independent subtrees.
Shared ancestors run after the join. The layout is rebuilt per solve from
the current sparse pattern. It falls back to serial execution for nested
dispatch, capstan constraints, insufficient workspace or dependencies
between workers. A shared root can still benefit from parallel assembly. The additional workspace is bounded by
six integers per DOF plus, per lane, one integer per constraint row and
five scalars per DOF. This path requires fewer than 4096 DOFs and 20000
constraint rows. In backward substitution, four consecutive columns
can be updated together with the same ordered subtractions. Iteration
limits and tolerances are unchanged.

On this discrete path, large islands can also split the evaluation of
four- and six-dimensional elliptic contacts during line search. Each
group of four contacts has one owner. The caller reduces the partial
costs and derivatives in their original order. This requires at least
1200 cone-range rows and at most 30000 constraint rows. Workspace is
one scalar per constraint row. Nested dispatch and insufficient space
keep execution serial.

For batches of four six-dimensional contacts the line search stores
friction-scaled tangent terms in the existing quadratic scratch space.
It reuses them only while evaluating the same search direction. The
broad phase also checks the union bounds of active groups before testing
individual groups. All surviving pairs still undergo the usual checks.

For two free bodies, a contact often touches two contiguous runs of six
columns in the sparse Jacobian. RM recognizes this pattern for rank-three
and rank-five friction updates. It reuses the location of the first run only
when the current row matches, then writes the second run at the diagonal.
Other layouts use the general sparse kernel. This preserves the order of
the dot products, the solver tolerance, iteration limit and physics timestep.

For bodies with multiple collision shapes, RM computes spatial velocity once in the original joint order. With at least 512 eligible bodies, compatible threaded configurations can divide projection work among workers. The next stage can reuse each shape’s displacement from that same collision pass. If broadphase results grow into the scratch area, the engine discards that cache. No values are carried into the next step.

RM reuses motion bounds within a collision pass. It caches body bounds by collision mask where possible. For eligible rigid pairs with at least 32 geometry combinations, a conservative sphere test eliminates distant pairs in groups of four when AVX is available. The remaining candidates go through the original swept test in the original order. Custom callbacks and insufficient scratch space use the general path. Defining `ROBOCARE_CHECK_SCREEN` checks rejections against the original filter.

For ellipsoids and capsules near boxes and meshes, the discrete test
can first check the enclosing sphere in the second shape's coordinates.
With a valid sweep cache, a pair can be dropped early only after both
sweep lengths fall below the pair's motion threshold or are zero. For a
moving pair the screen only bypasses the discrete collision function.
The original speculative test still runs. The screen requires native
CCD and stock collision functions. Run `python accelerators/check_collision.py`
to compare the installed builds, including thin walls crossed in one step.

For vertical unit rays, the AVX build rejects four distant bounding
spheres together. Unbounded shapes, SDFs, grazing hits and partially
rejected groups use the scalar check in geometry order. Other rays use
the original path.

**Upgrading RM** requires rebuilding the wheel with the current patch. Use a fresh
checkout for the new installation and preserve the old checkout, core and scheduler
together to read earlier recordings. An existing wheel does not acquire changes to the source patch.
The device scheduler runs in HOME and in the six individual rooms. Rebuild the
device extension after scheduler changes, even if the core wheel is unchanged:

```bash
CC=clang-20 python accelerators/devices/build.py build_ext --inplace --force
```

The scheduler preserves execution order, immediate writes, original periods,
sleep and wake transitions. A phase table skips devices that are not due. Eligible buttons, latches, rockers and dials skip idempotent updates. Attached lids and hanging objects only read poses when their current state needs them. Held buttons keep their original time increments.
Custom readers, locks and output changes use the general path. Contact helpers select
indices and check sleeping joint positions before rebuilding the changed-tree list. Live forces are read at the original cadence.

The native scheduler checks stock input and attachment subscriptions
directly in the ordered pass. Custom callbacks still run at their original
slots. A wet floor with one active grid samples the current contact point,
floor mask and film on every step. Overlapping grids use the shared
minimum across all wet surfaces. Spill summaries accumulate mass, areas,
centroids and prior patch contributions in raster order. The last deepest
cell determines the surface on a tie.

Room and HOME dispatch share the field, wake and inertial write barriers.
A quiet liquid field may skip an identity pass after checking actual liquid
levels, mixtures, orientation, boil-off and spill conditions. The water
solver visits active row spans and their immediate neighbours. On grids
up to 4096 cells the native scheduler can prepare a flow update on private
arrays in phase three of the liquid period. Publication still runs at the
original field deadline. Any difference in depth, absorption, geometry,
open cells, parameters or step budget discards the candidate. It creates
no new threads, changes no event dates and is excluded from checkpoints.

The stock liquid container can reuse an immutable opening sample while
the pose inputs remain byte-identical. Public pose readers still return
independent arrays. When a film reduces friction, the wake check inspects
active contacts over the affected cells, including stored sleeping loads.
A stock thermometer still checks for occlusion with a stationary target,
and a pressure monitor keeps sampling arms while measuring.

The extension also compares held controls, drag activation thresholds
and the source shapes of human collision proxies directly in the live
arrays. A changed source or frame flag triggers the full proxy update.
The setup checksum covers all included Cython source files.

The TIAGo controller can evaluate Hermite interpolation and enforce joint
and base limits in the extension. The controller retains its own clock,
command timeout and action completion checks. RB-Y1 ramps and arrival
checks use the original tolerances.

Before live episodes, discrete contact kernels warm up for both single-row
and strided layouts. Scenes with a liquid grid also warm the standard
water kernels on private arrays, including for tasks that stay dry.
Scripted runs, in-process measurements and offline replay retain lazy
loading unless they request prewarming. The native visual writer checks current timeline state at
each output, including immediately after a restore. A custom recorder
retains its original callback.

The period sets the earliest time a device can see a change. A concrete
device can declare `watch` for input edges and `_active()` for work that
must continue with unchanged inputs. For example, a stationary pedal can
still release a linkage after a dwell, a held key can drive a bed and a
stationary jug can receive water. See [tuning and measurement](../docs/physics-performance.md)
for the checks to make before suppressing work.

Inventory samples preserve the most recent scheduled hand and access poses for
commands. An appliance with torque feedback runs at every scheduled tick.
Other appliances wake on input changes or the next sound deadline. A tap
keeps sampling while open, even with an empty supply. Vessel publication
checks its geometry, thermal and transfer inputs independently. A stationary
cup can still fill, heat up or change composition. Visual writers run in
their original order, even when reusing a vessel's output.

An idle button or door depends on its joint and local state, parameters and
calibration. A concrete device declares its complete `idle_inputs` signature
and decides whether it can pause in `_idle()`. A rocker with a damping output
must also match the live coefficient and the last applied value. Subclasses
without their own declaration use normal dispatch. The scheduler can use one
CPython dictionary watcher to invalidate those checks on edits. Its counters
hold no device references. Two dictionaries
sharing a counter can cause an extra check. If the watcher is unavailable,
the scheduler checks the values directly. Commands still see the latest clock.
Attachments also check live equality flags and recorded forces. A sealed suction
cup keeps integrating leakage and slip even when its pose is fixed.

A liquid container can reuse the immutable position and axis of an unchanged
opening. Pose edits refresh the field lists. Each publication still checks
the current lid, volume, contents and temperature. A stream checks live poses before
rejecting distant containers. The pressure monitor samples plug tension
while attached and the plug pose while detached.

The robot drivers still choose targets, gains and trajectories. The native
motor kernels evaluate the same per-step controls from live positions,
velocities, feed-forward forces and limits. Changes to `motors.pxi` also
require rebuilding the device extension.

## Compare runs

Run `python accelerators/check_collision.py` with both engines installed to compare
short collision cases in separate processes. These exercise serial and threaded
projection, near-tangent contacts, dense candidate lists, sleeping pose edits,
wake-up on collision and sensor forces without the scene pack. The sliding
plate cases check that waking a remote slider across the one-eighth threshold
preserves local contacts, forces and motion in both engines. The row tests
exercise parallel tree traversal, overflow fallback and swept contacts with
explicit pairs and exclusions. They also activate masked geometry after
compilation to test direct pairs at 63, 64 and 65 hits. Two more cases compare the motion and
constraint forces of 64 free bodies in a sliding contact island with
four- and six-dimensional elliptic contacts.

With the scene pack, use `python tools/verify_physics.py --move --tasks all` to compare
the assigned openings. See [physics checks](../docs/assets.md) for timing scope.
The suite, verification tools and standalone recording default to four
physics threads per episode. Batch YAML defaults to `threads: auto`, dividing
available cores across concurrent episodes and using one to four threads each.
`--threads N` includes the caller and N−1 helpers. Use `--threads 1` to disable
the pool. `--jobs` controls concurrent episodes separately.

Use a fresh output path per run. Pin CPU sets to one NUMA node. Test both orders,
warm inputs, and use identical assets, threads and CPU affinity for paired timings.

```bash
export MUJOCO_GL=disable OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m accelerators.measure baseline --engine official --audit
python -m accelerators.measure candidate --audit
cmp baseline/ticks candidate/ticks
cmp baseline/episode/motion.bin candidate/episode/motion.bin
```

Compare the loop times in `timing.json`. Use `--profile` in a separate
run for backend and device times in `steps.npz`. Device time is included in
backend time. The summary separates every tenth step from the others and
counts complete non-overlapping blocks of 100 steps over 100 ms. A block
mean below 1 ms does not guarantee that every step meets the deadline.
`--extra-waits 20` adds 4,000 steps to the probe. `--drive-home` runs the
kitchen motion script in HOME. Timing instrumentation and state audits cannot
be combined. Keep launch parameters identical across compared runs.

Repeat without `--audit` for timing. Add `--kitchen` for a 6,700-step moving-base
probe in S02-02 with HOME loaded. Use `--kitchen --single-room` to time the standalone kitchen. The default 1,840-step HOME probe in H02-04 turns the head and waits. Timings exclude
startup from loop_s. Neither test uses image generation, an LLM or a successful
manipulation. A different thread count requires a fresh process.

For any catalog request, use the same 5,000-step wait with the assigned robot. The summary records the loaded scope, body count and physical timestep. Run these sequentially to compare scenes under similar CPU load.

```bash
python -m accelerators.measure home-idle --idle-task S02-02 --engine rm --threads 3 --profile
python -m accelerators.measure room-idle --idle-task S02-02 --single-room --engine rm --threads 3 --profile
```

The `profile_ms.p90` field in `timing.json` measures the complete backend step,
including the robot controller, physics, residents and device work. Compute it
per task before aggregating tasks. `devices_p90` covers the device call and
`outside_devices_p90` covers the rest of the same step. These two percentiles
need not add up to the full P90. The `loop` value is an average and includes
episode accounting. Profiling excludes model inference and camera rendering.

## Recording size

```bash
PYTHONPATH=. python tools/recording_size.py candidate/episode
```

See the [retention policy](../docs/recordings.md) for the two recording modes and the rolling recovery file.

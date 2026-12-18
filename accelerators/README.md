# RM and native device dispatch

The Benchmark defaults to RM in both Production and Debug. The official MuJoCo 4.1.0
installation remains available through `--engine official`. Each process loads one engine.
Keep the same engine, bindings, plugins, device extension, source and assets for the entire
batch, including restart and explicit physics audits.

## Install RM

Start in the checkout root with the [simulator dependencies](../docs/running.md#before-simulating-a-room)
and CPython 3.13. The tested target is Linux x86-64 with AVX, Clang, CMake, Ninja, curl,
patch and the Python development headers. Use a clean directory without spaces for the build.
The source download is about 90 MB. The installer writes the core under `.rm/` and builds
the device extension in place. It leaves the system installation unchanged.

```bash
python -m pip install 'Cython>=3,<4' 'setuptools>=77' wheel
work=$(mktemp -d)
CC=clang CXX=clang++ python accelerators/rm/build.py "$work/inputs" "$work/build" --fetch --arm RM
python accelerators/install.py "$work"/build/dist/mujoco_core-*.whl
python -m pytest --physics-engine rm
python -m pytest --physics-engine official
```

The source and patched file checksums are in [lock.json](rm/lock.json). Omit `--fetch`
to use the verified input cache offline. Use `--arm A` in a separate directory to
build the unmodified source control for development. Only install trusted local wheels.
Save both the exact wheel and the compiled device extension for reproducing recordings.
For an upstream update, repin the inputs, review the two modified source files, build
the unmodified control and RM, and compare trajectories and recovery again.

## Run a Benchmark episode

With the scene and robot files installed, use a new output folder for each run.

```bash
printf '%s\n' '[{"tool":"wait","args":{"seconds":0.2}},{"tool":"done","args":{}}]' > "$work/actions.json"
python -m roboaide.harness run benchmark/s02/tasks/d02-06 --script "$work/actions.json" --runs "$work/runs" --images mujoco
python -m roboaide.harness grade "$work"/runs/* --output "$work/scores.jsonl"
```

`--images mujoco` selects the diagnostic image backend only. Omit that option to use
the normal camera renderer. Production scoring uses [measurements](../docs/recordings.md#score-a-production-recording) without loading an engine.
Add `--debug` to the run command for immediate scoring and diagnostic files. A batch may
set top-level `engine: official` or `engine: rm`. Set `dev.debug: true` for a Debug batch.
The engine selection and native fingerprints are frozen with the batch.

Python callers can pass `engine="official"` to `run_task`, `run_inproc` or `prepare_run`.
If importing drivers or scene modules first, call `roboaide.acceleration.configure()`
before those imports. An incompatible loaded engine, missing RM installation or missing
native scheduler stops the launch. Start a new process to change engines.

## What runs in native code

RM reuses geometry motion within one collision pass and accelerates smooth dynamics.
It reuses per-geometry motion in the decision to traverse a body hierarchy. For eligible rigid body pairs with at least 128 geometry combinations it rejects separated spheres expanded by
one step of possible translation plus margins and rounding slack. The exact swept
sphere test still runs on the remaining pairs in their original order. Overrides,
callbacks and unavailable scratch storage use the general path. A diagnostic build
with `ROBOAIDE_CHECK_SCREEN` defined checks every rejection against the original filter.

**Upgrading RM** requires rebuilding the wheel with the current patch. Use a fresh
checkout for the new installation and preserve the old checkout, core and scheduler
together for replay. An existing wheel does not acquire changes to the source patch.
The device scheduler runs in HOME and in the six individual rooms. Rebuild the
device extension after scheduler changes, even if the core wheel is unchanged:

```bash
CC=clang python accelerators/devices/build.py build_ext --inplace --force
```

The scheduler preserves execution order, immediate writes, original periods,
sleep and wake transitions. A phase table skips devices that are not due. Eligible buttons, latches, rockers and dials skip idempotent updates. Attached lids and hanging objects only read poses when their current state needs them. Held buttons keep their original time increments.
Custom readers, locks and output changes use the general path. Contact helpers select
indices and check sleeping joint positions before rebuilding the changed-tree list. Live forces are read at the original cadence.

## Compare runs

Use a fresh output path per run. Pin CPU sets to one NUMA node. Test both orders,
warm inputs, and use identical assets, threads and CPU affinity for paired timings.

```bash
export MUJOCO_GL=disable OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PYTHONPATH=. python accelerators/measure.py baseline --engine official --audit
PYTHONPATH=. python accelerators/measure.py candidate --audit
cmp baseline/ticks candidate/ticks
cmp baseline/episode/motion.bin candidate/episode/motion.bin
```

Compare timing.json and the offline scores. Use `--debug` for live scoring.
Repeat without `--audit` for timing. Add `--kitchen` for a 7,160-step moving-base
probe. The default 1,840-step HOME probe turns the head and waits. Timings exclude
startup from loop_s. Neither test uses image generation, an LLM or a successful
manipulation. A different thread count requires a fresh process.

## Minimal evidence

```bash
PYTHONPATH=. python accelerators/measure.py events --capture --contacts
PYTHONPATH=. python tools/recording_size.py events/episode
PYTHONPATH=. python tools/recording_size.py --depth /path/to/unpacked/graded-run
```

For arbitrary supported scripts the same switches are available on
`python -m roboaide.harness.offline record`. Replay selects the recorded runtime. Capture skips full grading, attribution and task observers. The
standard four v2 files stay readable. With `--contacts`, one additional JSONL file
stores direct robot contacts with other bodies or resident parts as inclusive
1-based start/end ticks. Forces are summed absolute normal magnitudes per part per
step, recorded at the maximum and its first tick. Non-person bodies carry no force.
The stream includes the contact-table rows as observed, including retained contacts
and possible zero loads. The footer seals the event bytes and binds them to the
recording receipt. Inspect the original v2 files with the normal motion reviewer.
A missing or incomplete sidecar cannot establish absence of contact.

`--direct-only` additionally skips the secondary resident force diagnostics during
action capture. It requires `--contacts`. The resident shape update, collision
response and contact table synchronization still run. This mode loses support and
indirect squeeze diagnostics. A peak cannot recover a sustained force or the chain
of objects which transmitted it. Use normal graded mode for those questions.
Recordings remain ungraded. Review without replay only inspects the recording.
Standalone v2 scripts still need explicit physics replay for evaluation. The default Agent recording includes measurements for offline scoring.

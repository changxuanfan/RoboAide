# Home mode

A cross-room request uses one connected model. Room state is not reset when the robot crosses a doorway. [Room adapters](../benchmark/home/rooms.py) provide each room's assets, contacts, actuators, initial joint values and render description in local coordinates. [Home assembly](../benchmark/home/build.py) adds the shared shell and [room transforms](home-layout.md).

Check room-local names against their home prefixes before comparing a contact or measuring a displacement. Positions in a room's local frame are not generally apartment coordinates. Review cameras help inspect the build but are not observations available to the policy. See [resident models](household.md) and [the task guide](benchmark.md).

## Timing a full home

Pass `scene_options={"threads": 4}` to [run_inproc](../roboaide/harness/runner.py) to request four [MuJoCo helpers](../roboaide/physics/speed.py) for one home. The caller can also participate. The default (`threads: 1`) creates no pool. This setting does not parallelize the entire harness.

In one CPU run of [X01-01](../benchmark/home/tasks/x01-01/public.yaml) at revision `627ddbc7f` (`episode=1`, the second opening), TIAGo Dual turned its head and waited with the resident present. With `threads: 4`, **1.84 simulated seconds took 41.92 seconds** in the harness loop. The final 0.60 seconds of waiting took 12.87 seconds (0.047× real time). These timings include control, safety checks and grading, but exclude setup. No images or model calls were requested. The robot did not deliver the drink.

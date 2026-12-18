# Home mode

A cross-room request uses one connected model. Room state is not reset when the robot crosses a doorway. [Room adapters](../benchmark/home/rooms.py) provide each room's assets, contacts, actuators, initial joint values and render description in local coordinates. [Home assembly](../benchmark/home/build.py) adds the shared shell and [room transforms](home-layout.md).

Check room-local names against their home prefixes before comparing a contact or measuring a displacement. Positions in a room's local frame are not generally apartment coordinates. Review cameras help inspect the build but are not observations available to the policy. See [resident models](household.md) and [the task guide](benchmark.md).

## Timing a full home

Use the [paired timing checks](../accelerators/README.md#compare-runs) to measure startup and the physics loop separately. Include the same action script, episode, engine, CPU allocation and camera requests in each comparison. A full home contains all six rooms, including the devices and liquid fields outside the starting room.

# Home mode

For custom placements see [Place an object in a room or the apartment](portable-objects.md).

A cross-room request uses one connected model. Room state is not reset when the robot crosses a doorway. [Room assembly](../benchmark/home/assembly.py) provide each room's assets, contacts, actuators, initial joint values and render description in local coordinates. [Home assembly](../benchmark/home/room.py) adds the shared shell and [room transforms](home-layout.md).

Check room-local names against their home prefixes before comparing a contact or measuring a displacement. Positions in a room's local frame are not generally apartment coordinates. Review cameras help inspect the build but are not observations available to the policy. See [resident models](household.md) and [the task guide](benchmark.md).

## Names during device setup

S01 retains its original names. For S02 through S06, [room views](../roboaide/room_view.py) translate names such as `cabinet` to the owning room's prefixed name while keeping the native IDs and arrays. A single pass indexes local names and mesh geometry for all views. A room can also bind the shell fixtures assigned to its boundary and use shared materials, meshes and textures.

When adding a binding, use the model's named accessors or the functions in `roboaide.room_view` for queries that also run in the full home. Native MuJoCo functions retain their normal behavior throughout setup.

## Timing a full home

Use the [paired timing checks](../accelerators/README.md#compare-runs) to measure startup and the physics loop separately. Include the same action script, episode, engine, CPU allocation and camera requests in each comparison. A full home contains all six rooms, including the devices and liquid fields outside the starting room.

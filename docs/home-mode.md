# Home mode

By default all 120 requests use one connected model. For an S request the home builder places the resident, robot and room props directly in that model. The service hook uses room-local names, and absolute positions are translated once. Relative offsets stay in the local frame.

With `--single-room`, the main room retains the interior doorways, a continuous floor, and simple enclosed space beyond each interior opening. Adjacent spaces omit the furnished rooms and their devices. H requests always use the connected home. Room state persists when the robot crosses a doorway. [Room assembly](../benchmark/home/assembly.py) provides each room's assets, contacts, actuators, initial joint values and render description in local coordinates. [Home assembly](../benchmark/home/room.py) adds the shared shell and [room transforms](home-layout.md).

Check room-local names against their home prefixes before comparing a contact or measuring a displacement. Positions in a room's local frame are not generally apartment coordinates. Review cameras help inspect the build but are not observations available to the policy. See [resident models](household.md) and [the task guide](benchmark.md).

## Names during device setup

S01 retains its original names. For S02 through S06, [room views](../robocare/room_view.py) translate names such as `cabinet` to the owning room's prefixed name while keeping the native IDs and arrays. A single pass indexes local names and mesh geometry for all views. A room can also bind the shell fixtures assigned to its boundary and use shared materials, meshes and textures.

When adding a binding, use the model's named accessors or the functions in `robocare.room_view` for queries that also run in the full home. Native MuJoCo functions retain their normal behavior throughout setup.

## Task initialization

Every H task has a single fixed start. The first two digits of the ID identify the origin room. [The start table](../benchmark/home/openings/starts.py) stores room-local poses in metres and headings in degrees. The home transform maps each base pose into the connected scene. The cast includes the requester and any baby needed for the opening. Other family members are omitted. Props and device state are set once before the robot acts. Changing rooms does not trigger a new opening.

For a new request, check the assigned robot after settling. Check the actual doorway aperture and any obstacles that the resident asks the robot to move. A connected floor plan alone cannot establish wheelchair or arm clearance.

An opening can place movable objects on anchors such as `s02/trolley/top`. HOME applies initial and randomized placements before a registered preparation hook runs. Newly added bodies and moved props stay awake for settling. Setting `sleep=False` explicitly skips the initial sleep pass. A declared `time_of_day` applies to all room clocks.

HOME now uses the recorded episode seed for depth noise, as single rooms do. Older versions used zero for this value in HOME. Replay those recordings with their original version to reproduce the old depth noise sequence.

## Timing a full home

At startup, the home asks MuJoCo to put eligible trees outside the active rooms to sleep. A message such as `trees were marked as sleep='init'` means the engine kept some of them awake. Contacts or constraints can wake more trees when the opening pose is restored. The backend's `info["sleeping"]` counts sleeping trees immediately after this restore, before settling. During a run, read `model.ntree - data.ntree_awake` for the current count.

To check a cross-room opening, run `.runtime/venv/bin/python tools/verify_physics.py --tasks H04-01`. It compares RM and stock MuJoCo on the same machine and fails on solver warnings, nonfinite values, instability or mismatched samples. See the [asset checks](assets.md) for all 120 openings.

Use the [paired timing checks](../accelerators/README.md#compare-runs) to measure startup and the physics loop separately. Include the same action script, episode, engine, CPU allocation and camera requests in each comparison. A full home contains all six rooms, including the devices and liquid fields outside the starting room.

## Waking a sleeping attachment

During opening setup, the simulator keeps the full wake pass for device edits. Parts of the layout can start asleep before gravity, springs and contact forces have settled. The same setup runs in each room and in the connected home.

After the opening settles, changing an equality constraint with known endpoints wakes the affected trees and everything in their sleeping islands. Each world batches those requests until its ordered device pass ends. MuJoCo rebuilds the awake indexes and checks contacts before stepping again. A device can still request a full wake with `World.wake()`. This takes precedence over any pending local request.

An unrelated sleeping object may now keep its resting pose where an older run briefly woke it. Compare the two engines with the same checkout and opening. For a physical regression, inspect the joint angle, anchor and contact geometry. A rotating body's coordinate origin can be far from its visible handle.

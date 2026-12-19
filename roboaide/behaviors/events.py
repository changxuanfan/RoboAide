"""Bind object-local wake conditions to the same ports used by the device.

A subscription is sampled at its normal position in the ordered device pass.
It sees commands and earlier writes directly, including same-tick edits. There
is no second global scan, message thread or table of scene-specific pairings.
"""

from roboaide import acceleration


def watch_poses(arrays):
    """Track exact pose edits, including writes made without advancing time."""
    native = acceleration.current()
    if native is not None and all(memoryview(a).c_contiguous for a in arrays):
        return native.PoseWatch(arrays)
    readers = tuple(a.tobytes for a in arrays)
    last = None

    def changed():
        nonlocal last
        current = tuple(read() for read in readers)
        if current == last:
            return False
        last = current
        return True

    return changed


def subscribe(world, device, roles):
    """Compare only declared inputs. Unknown or computed ports keep normal dispatch."""
    slots, poses = [], []
    for role in roles:
        if role not in device._bind:
            continue
        port = device.inputs[role]
        names = device._bind[role]
        if not port.many:
            names = (names,)
        elif isinstance(names, dict):
            names = names.values()
        for name in names:
            if port.kind == "observable" and not name.startswith("@"):
                source, key = name.rsplit(".", 1)
                producer = world.behaviors[source]
                if producer.observables[key].type not in ("bool", "int", "float"):
                    return None
                slots.append((producer.s, key))
            elif port.kind == "joint_pos":
                joint = world._id("joint", name, device.name)
                slots.append((world.data.qpos, int(world.model.jnt_qposadr[joint])))
            elif port.kind == "joint_vel":
                joint = world._id("joint", name, device.name)
                slots.append((world.data.qvel, int(world.model.jnt_dofadr[joint])))
            elif port.kind == "body_pose":
                body = world._id("body", name, device.name)
                poses.extend((world.data.xpos[body], world.data.xmat[body]))
            elif port.kind == "frame_pose" and name in world.frames:
                frame = world.frames[name]
                body = world._id("body", frame["body"], device.name)
                poses.extend((world.data.xpos[body], world.data.xmat[body]))
                if hasattr(frame.get("pos"), "tobytes"):
                    poses.append(frame["pos"])
            else:
                return None

    # Array views alias MuJoCo memory. Keep independent bytes for the comparison.
    active = getattr(device, "_active", None)
    timed = "t" in device.inputs and device.inputs["t"].kind == "time"
    epoch = None
    previous = [None] * len(slots)
    moved = watch_poses(poses) if poses else None

    def ready():
        nonlocal epoch
        if timed:
            device._inp["t"] = world.data.time  # commands also use the latest clock
        changed = epoch is not world._event_epoch
        epoch = world._event_epoch
        for i, (source, key) in enumerate(slots):
            value = source[key]
            if previous[i] != value:
                previous[i] = value
                changed = True
        if moved is not None and moved():
            changed = True
        if changed or (active is not None and active()):
            return True
        deadline = device.s.get("_wake_at")
        return deadline is not None and world.data.time + 1e-9 >= deadline

    return ready

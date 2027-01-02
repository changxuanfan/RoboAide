"""Bind object-local wake conditions to the same ports used by the device.

A subscription is sampled at its normal position in the ordered device pass.
It sees commands and earlier writes directly, including same-tick edits. There
is no second global scan, message thread or table of scene-specific pairings.
"""

from robocare import acceleration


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


def subscribe(world, device, roles, contact_trees=()):
    """Compare only declared inputs. Unknown or computed ports keep normal dispatch."""
    slots, poses = [], []
    for role in roles:
        if role not in device._bind:
            continue
        port = device.inputs[role]
        if port.kind == "contact_force":
            if not contact_trees or -1 in contact_trees:
                return None
            continue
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
            elif port.kind == "frame_pose":
                # Without a named offset, the stock reader returns live
                # MuJoCo views. Use its site-before-body resolution order.
                from .core import World

                if type(world) is not World:
                    return None
                read, _ = world._frame(name, device.name)
                poses.extend(read())
            else:
                return None

    # Array views alias MuJoCo memory. Keep independent bytes for the comparison.
    active = getattr(device, "_active", None)
    timed = "t" in device.inputs and device.inputs["t"].kind == "time"
    moved = watch_poses(poses) if poses else None
    cs = None
    if contact_trees:
        from robocare.physics import contacts

        cs = contacts.Contacts.of(world.model, world.data)
        awake = world.data.tree_awake
    native = acceleration.current()
    if native is not None:
        try:
            return native.InputEvents(world, device, slots, active, moved, timed, cs, contact_trees)
        except (TypeError, ValueError, BufferError):
            # A custom source can support indexing without a double buffer.
            pass

    epoch = None
    previous = [None] * len(slots)
    version = None

    def ready():
        nonlocal epoch, version
        if timed:
            device._inp["t"] = world.data.time  # commands also use the latest clock
        changed = epoch is not world._event_epoch
        epoch = world._event_epoch
        for i, (source, key) in enumerate(slots):
            value = source[key]
            if previous[i] != value:
                previous[i] = value
                changed = True
        if contact_trees:
            # The sleeping force table is immutable within one version. On
            # transition, live rows may coexist with it for one more tick.
            if not cs._held:
                cs._sync()
            sample = None
            if (
                cs._scope
                and not cs.CHECK_HELD
                and cs._prev is not None
                and cs._just is None
                and cs._cache is None
                and not any(awake[t] for t in contact_trees)
            ):
                sample = cs._ver
            if sample is None or sample != version:
                changed = True
            version = sample
        if moved is not None and moved():
            changed = True
        if changed or (active is not None and active()):
            return True
        deadline = device.s.get("_wake_at")
        return deadline is not None and world.data.time + 1e-9 >= deadline

    def invalidate():
        nonlocal epoch
        epoch = None

    ready.invalidate = invalidate
    return ready


def bind_presses(world, device, roles):
    """Connect only counters whose consumer needs chronological order between samples."""
    from .devices.mechanical import SpringReturnButton

    for role in roles:
        if role not in device._bind:
            continue
        targets = device._bind[role]
        if not device.inputs[role].many:
            targets = {role: targets}
        for key, name in targets.items():
            source, _, field = name.rpartition(".")
            button = world.behaviors.get(source)
            if type(button) is SpringReturnButton and field == "press_count":
                button._press_sinks += ((device.s, key),)


def ordered_presses(state, counts, seen):
    """Drain this consumer's edges. Honor counter edits and custom sources too.

    Every physical edge has its own sequence number within its key. Match it
    against the sampled counter before use. A reset cannot replay an old edge.
    """
    keys = []
    for key, number in state.pop("_press_order", ()):
        if seen.get(key, 0) < number <= counts.get(key, 0):
            keys.append(key)
            seen[key] = number
    for key, count in counts.items():
        previous = seen.get(key, 0)
        if count > previous:
            keys.extend([key] * (count - previous))
        seen[key] = count
    return keys

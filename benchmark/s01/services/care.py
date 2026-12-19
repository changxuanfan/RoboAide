import mujoco


def place(b, name, values):
    """Set a loose prop's authored pose before initial settling only."""
    obj = b.objects[name]
    start = obj['qadr']
    b.data.qpos[start:start+len(values)] = values
    b.data.qvel[obj['dadr']:obj['dadr']+6] = 0.0
    mujoco.mj_forward(b.model, b.data)


def offer(b, pose):
    """An already offered hand, using a native seated opening and unchanged passive dynamics."""
    from roboaide.resident import resident_in_home

    model, data, resident = b.model, b.data, b.resident.R
    resident_in_home.apply_old_person_opening(resident.h, 'old_person/' + pose)
    mujoco.mj_forward(model, data)
    resident.body = resident_in_home.old_person_body(model, data, resident.h)
    resident.body.update_shape(force=True)
    mujoco.mj_forward(model, data)


DRAWERS = ('desk_PrismaticJoint_left', 'desk_PrismaticJoint_right')


def open_desk(b):
    for k in DRAWERS:
        q = b.data.joint(k).qpos
        side = k.split('_')[-1]
        offset = -.213 - float(q[0])
        for key, info in b.objects.items():
            if f'desk_drawer_{side}_' in key:
                b.data.qpos[info['qadr']] += offset
        q[0] = -.213
    mujoco.mj_forward(b.model, b.data)

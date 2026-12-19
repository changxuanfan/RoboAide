def position(b, item, center):
    i = b.model.body(item).id
    b.data.joint(int(b.model.body_jntadr[i])).qpos[:3] += center - b.data.xipos[i]

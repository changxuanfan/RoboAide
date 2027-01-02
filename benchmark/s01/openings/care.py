import mujoco


def place(b, name, values):
    """Set a loose prop's authored pose before initial settling only."""
    obj = b.objects[name]
    start = obj["qadr"]
    b.data.qpos[start : start + len(values)] = values
    b.data.qvel[obj["dadr"] : obj["dadr"] + 6] = 0.0
    mujoco.mj_forward(b.model, b.data)



def prepare(b, setup):
    for side in "lr":
        for kind in ("brake", "shoearm", "shoe", "roller"):
            b.data.joint(f"wheelchair_{kind}_{side}").qpos[0] = 0.0

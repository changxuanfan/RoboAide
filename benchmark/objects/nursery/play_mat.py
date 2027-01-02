"""S06 play mat: the published asset `play_mat` with its quilted pad on spring columns (surfaces
people sit or lie on are spring columns with contact priority over the person). A free body on the rug; the carer sits on it and the
infant sits or lies on it (household openings `mat`). No behaviour."""

from robocare.physics import materials

from .common import column_tendons, published

ASSET = "play_mat"
PAD = dict(
    half=0.58,
    top=0.020,
    depth=0.016,
    ny=8,
    pitch_x=0.145,
    k_area=5.0e4,
    tau=0.03,
    mass_area=1.0,
    travel=0.014,
    friction=materials.friction("cover_spring_surface"),
)  # named material: fabric cover over springs 0.5-0.8


def parts(p="play_mat", pos=(0, 0, 0), yaw=0.0, fixed=False):
    from robocare.physics import soft_surface

    frag, mesh, contact = published(ASSET, p, pos, yaw, fixed)
    c = PAD
    from .common import columns_on, slab_geom

    if not columns_on():
        tag = f'<body name="{p}_mat"'
        i = frag.index(tag)
        k = frag.index(">", i) + 1
        frag = (
            frag[:k]
            + slab_geom(f"{p}_pad_slab", (0.0, 0.0, c["top"]), (c["half"], c["half"], c["depth"] / 2), c["friction"])
            + frag[k:]
        )
        return frag, mesh, contact
    col = soft_surface.column_surface(
        f"{p}_pad",
        [
            dict(
                body=f"{p}_mat",
                pos=(0.0, 0.0, c["top"]),
                quat=(1.0, 0.0, 0.0, 0.0),
                x=(-c["half"], c["half"]),
                y=(-c["half"], c["half"]),
                depth=c["depth"],
            )
        ],
        c["ny"],
        c["pitch_x"],
        c["k_area"],
        tau=c["tau"],
        mass_area=c["mass_area"],
        couple=0.0,
        travel=c["travel"],
        friction=c["friction"],
        priority=1,
        condim=3,
        chamfer=0.005,
        over_in=0.0,
    )
    tag = f'<body name="{p}_mat"'
    i = frag.index(tag)
    k = frag.index(">", i) + 1
    frag = frag[:k] + col["inserts"][f"{p}_mat"] + frag[k:]
    contact += soft_surface.column_excludes(col["info"], [f"{p}_mat"])
    contact += column_tendons(col["info"])  # neighbour coupling, couple 2.0 as the crib
    return frag, mesh + col["asset"], contact


def bindings(p="play_mat"):
    return [], {}

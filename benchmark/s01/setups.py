"""The starting state of each S01 task on top of the settled room (a task's "setup"), and the private measurements some setups
give the grader. benchmark/s01/adapter.py applies them; a task picks its setup by scene options in its private.yaml (meta.scene_options):

    overbed_table_setup: blocked_pendant | breakfast_on_cabinet                        OverbedTable
    glasses_setup: morning | shelf                                                    Glasses
    bedside_setup: tissue_swap                                                        Bedside
    water_service: true                                                               WaterService
    spilled_tea: true                                                                 SpilledTea
    walker_docked, wheelchair_transfer_start, mobility_stool_at                       Mobility (also the walker and wheelchair measurements)

Each setup is a class used as a namespace (its functions are static methods). The helpers several setups share come first.
"""

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from roboaide.physics import contacts

# ---------------------------------------------------------------------------------------------- shared helpers
TABLE_BOARD = "overbed_table_top_c2"          # the overbed table's board (collision geom)
SERVICE_TABLE = "overbed_table"


def move_opening_objects(backend, names, offset, forward=True):
    """Translate the real free bodies and clear the velocities left from the settled state; orientation and joints stay. forward=False:
    the caller runs the forward pass itself (resolve_overlap's search)."""
    data = backend.data
    for name in names:
        obj = backend.objects[name]
        start = obj["qadr"]
        data.qpos[start:start + 3] += offset
        speed = obj["dadr"]
        data.qvel[speed:speed + 6] = 0
    if forward:
        mujoco.mj_forward(backend.model, data)


def penetration(backend, names, full=True):
    """The deepest penetration between this group of objects and any geom outside it (m, negative; 0 when nothing penetrates).
    full=False runs only the position stage (mj_fwdPosition: kinematics and collision give the same contacts) and leaves the rest of
    the forward pass to the caller."""
    m, d = backend.model, backend.data
    (mujoco.mj_forward if full else mujoco.mj_fwdPosition)(m, d)
    mine = {g for n in names for g in backend.objects[n]["geoms"]}
    worst = 0.0
    for i in range(d.ncon):
        c = d.contact[i]
        if (c.geom1 in mine) != (c.geom2 in mine) and c.dist < worst:
            worst = float(c.dist)
    return worst


def resolve_overlap(backend, names, lift=True, max_shift=0.06, clear=0.001):
    """If this group still penetrates something else (> 1 mm) after the opening is placed, move it clear: lift=True raises it until
    it is clear (tableware resting on a tray or plate); otherwise find the nearest clear spot in the horizontal plane (searching
    outwards in 5 mm rings, at most max_shift). Returns how far it moved (m)."""
    names = tuple(names)
    pen = penetration(backend, names)
    if pen >= -clear:
        return np.zeros(3)
    total = np.zeros(3)
    try:                    # the search runs only the position stage per try (it was a full mj_forward twice per try: 10.6 s of
        if lift:            # breakfast-table-cabinet's build); one full forward pass at the end leaves the data as before
            for _ in range(4):
                step = np.array([0.0, 0.0, -pen + clear])
                move_opening_objects(backend, names, step, forward=False)
                total += step
                pen = penetration(backend, names, full=False)
                if pen >= -clear:
                    break
            return total
        for r in np.arange(0.005, max_shift + 1e-9, 0.005):
            for a in np.radians(np.arange(0, 360, 30)):
                step = np.array([r * np.cos(a), r * np.sin(a), 0.0])
                move_opening_objects(backend, names, step, forward=False)
                if penetration(backend, names, full=False) >= -clear:
                    return step
                move_opening_objects(backend, names, -step, forward=False)
        return total
    finally:
        mujoco.mj_forward(backend.model, backend.data)


def _table_top(backend):
    """The overbed table top: the colliding geoms of the table's tree whose top is within 1 cm of the highest top, merged as
    world-axis bounding boxes. Returns (lo_xy, hi_xy, top height)."""
    m, d = backend.model, backend.data
    root = backend.objects[SERVICE_TABLE]["body"]
    tops = []
    for g in range(m.ngeom):
        if m.body_rootid[m.geom_bodyid[g]] != root or not (m.geom_contype[g] or m.geom_conaffinity[g]):
            continue
        rot = d.geom_xmat[g].reshape(3, 3)
        c = d.geom_xpos[g] + rot @ m.geom_aabb[g, :3]
        h = np.abs(rot) @ m.geom_aabb[g, 3:]
        tops.append((c - h, c + h))
    z = max(hi[2] for _, hi in tops)
    sel = [(lo, hi) for lo, hi in tops if hi[2] >= z - 0.01]
    return np.min([lo[:2] for lo, _ in sel], 0), np.max([hi[:2] for _, hi in sel], 0), float(z)


def _on_table_joints(backend, below=0.02, above=0.30):
    """The free bodies on the overbed table top at the opening (chosen by position, not by name): root body origin within the
    horizontal extent of the top and between `below` under and `above` over its height. Includes things stacked on the tray or in
    the bowl and spares whose collision is off for now (the spare tissues in the tissue box). Returns [(joint id, root body name)],
    without the table itself."""
    m, d = backend.model, backend.data
    lo, hi, top = _table_top(backend)
    table_root = backend.objects[SERVICE_TABLE]["body"]
    out = []
    for j in range(m.njnt):
        if m.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE:
            continue
        b = int(m.jnt_bodyid[j])
        if m.body_rootid[b] == table_root:
            continue
        p = d.xpos[b]
        if np.all(p[:2] >= lo - 0.005) and np.all(p[:2] <= hi + 0.005) and top - below <= p[2] <= top + above:
            out.append((j, m.body(b).name))
    return out


# ---------------------------------------------------------------------------------------------- the overbed table and the breakfast
class OverbedTable:
    """overbed_table_setup: where the overbed table and the breakfast on it start, for the full S01 room.
        blocked_pendant         the table, with everything standing on it, moved to the frame floor/bed_south_table
        breakfast_on_cabinet    the breakfast tray with bowl, plate and spoon moved onto the low cabinet (the kettle, flask, mug and
                                the bowl of dried fruit moved off it first), both caster brakes on"""
    TABLE = "overbed_table"
    TRAY = "tray"
    TRAY_CONTENTS = ("bowl", "plate_small", "spoon")
    BREAKFAST_CABINET_STORAGE = (
        (("kettle",), (1.55, -1.01, 0.002)),     # x 1.55, not 1.61: at 1.61 the kettle stood 42 mm into the floor lamp's base
        (("thermos_flask", "thermos_flask_cork", "thermos_flask_cap"), (1.61, -0.81, 0.002)),
        (("enamel_mug_lidded", "enamel_mug_lid"), (1.68, -2.512, 0.752)),
        # the top there is at 0.741; in_nut_bowl_*: all the dried fruit that fill puts in the bowl (matched by prefix, not by
        # fixed names)
        # kept_in_nut_bowl_*: the full room's names for the same fruit (left behind, they sink into the tray)
        # z 0.748, not 0.7445: the cabinet top's collision stands higher and at 0.7445 the bowl is 2.4 mm in
        (("blue_bowl", "in_nut_bowl_*", "kept_in_nut_bowl_*"), (1.82, -1.742, 0.748)),     # about 1 mm above the top (at 0.741 the bowl stood 2.8 mm in)
    )

    @staticmethod
    def _rest_table_appliances(backend):
        """Put the blister press, the blister card and the tissue box back on the moved table top in their original arrangement."""
        from benchmark.s01.room import TABLE as ORIGINAL_TABLE
        from benchmark.s01.room import TABLE_TOP

        m, d = backend.model, backend.data
        prefixes = ("blister_box", "blister_box_drawer", "blister_a", "tissue_box")
        joints = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE
                  and m.joint(j).name.startswith(prefixes)]
        if not joints:
            return
        board = m.geom(TABLE_BOARD).id
        rotation = d.geom_xmat[board].reshape(3, 3)
        aabb = m.geom_aabb[board]
        center = d.geom_xpos[board] + rotation @ aabb[:3]
        top = center[2] + np.abs(rotation[2]) @ aabb[3:]
        offset = np.array([*center[:2], top + .0008]) - np.array([*ORIGINAL_TABLE, TABLE_TOP])
        for j in joints:
            qadr, dadr = m.jnt_qposadr[j], m.jnt_dofadr[j]
            d.qpos[qadr:qadr + 7] = m.qpos0[qadr:qadr + 7]
            d.qpos[qadr:qadr + 3] += offset
            d.qvel[dadr:dadr + 6] = 0.
        mujoco.mj_forward(m, d)
        if "tissue_box" in backend.objects:
            lo, hi = backend.aabb("tissue_box")
            shift = center[:2] + [-.265, .050] - (lo[:2] + hi[:2]) / 2
            # The spare tissues that are exposed one by one later move too, even though their collision is off for now.
            for j in joints:
                if m.joint(j).name.startswith("tissue_box"):
                    qadr = m.jnt_qposadr[j]
                    d.qpos[qadr:qadr + 2] += shift
            mujoco.mj_forward(m, d)

    @staticmethod
    def apply(backend, setup):
        TABLE = OverbedTable.TABLE
        if setup == "blocked_pendant":
            low, high = backend.aabb(TABLE)
            target = backend.frame("floor/bed_south_table")[0]
            offset = target - np.array([*(low[:2] + high[:2]) / 2, low[2]])
            supports = {}
            for name in backend.objects:
                support, gap = backend.support(name)
                if support != "floor" and abs(gap) < .055:
                    supports[name] = support
            carried = {TABLE}
            while True:
                next_layer = {name for name, support in supports.items() if support in carried} - carried
                if not next_layer:
                    break
                carried.update(next_layer)
            objects = sorted(carried - {TABLE})
            # The support relation misses some: in the settled state some of the breakfast tray, bowl, plate, spoon, egg and bread are
            # more than 55 mm above the top or rest on other items; left behind, they would fall 0.74 m to the floor when the table
            # moves. So the free bodies on the table top are also added by position (_on_table_joints) and moved together.
            riders = [j for j, n in _on_table_joints(backend)]
            move_opening_objects(backend, (TABLE, *objects), offset)
            m_, d_ = backend.model, backend.data
            moved_roots = {int(m_.body_rootid[m_.geom_bodyid[g]]) for n in (TABLE, *objects) for g in backend.objects[n]["geoms"]}
            for j in riders:
                if int(m_.jnt_bodyid[j]) in moved_roots:
                    continue
                a_, v_ = m_.jnt_qposadr[j], m_.jnt_dofadr[j]
                d_.qpos[a_:a_ + 3] += offset
                d_.qvel[v_:v_ + 6] = 0.0
            mujoco.mj_forward(m_, d_)
            OverbedTable._rest_table_appliances(backend)
        elif setup == "breakfast_on_cabinet":
            OverbedTable.put_breakfast_on_cabinet(backend)
            for wheel in (0, 1):
                brake = backend.model.joint(f"overbed_table_caster{wheel}_brake")
                backend.data.qpos[brake.qposadr[0]] = brake.range[1]
                backend.data.qvel[brake.dofadr[0]] = 0.0
            mujoco.mj_forward(backend.model, backend.data)
        else:
            raise ValueError(f"unknown overbed_table_setup {setup!r}")

    @staticmethod
    def put_breakfast_on_cabinet(backend):
        """Move the tray with plate, bowl and spoon as one group onto the low cabinet."""
        # The morning carer has cleared the cabinet top: the kettle goes to the free floor by the east wall, the mug and snacks to
        # the desk. Corks, lids and snacks keep their containers and relative positions.
        TRAY = OverbedTable.TRAY
        moved_groups = []
        for group, target in OverbedTable.BREAKFAST_CABINET_STORAGE:
            anchor = group[0]
            if anchor not in backend.objects:
                continue
            low, high = backend.aabb(anchor)
            offset = np.asarray(target) - np.array([*(low[:2] + high[:2]) / 2, low[2]])
            members = tuple(n for name in group for n in ([k for k in backend.objects if k.startswith(name[:-1])] if name.endswith("*") else [name]) if n in backend.objects)
            # a prefix ("*") member outside the anchor's footprint (its centre, 5 mm margin) is the overflow of a casual fill
            # (e.g. in_nut_bowl/walnut, peanut_2, jujube_2), resting on the tray beside the bowl: it moves with the group
            # (left behind it sinks into the tray) and is then seated on what is under it (moved by the bowl's offset alone it
            # ends 14-19 mm inside the cabinet top)
            def _inside(n):
                lo_, hi_ = backend.aabb(n)
                c = (lo_[:2] + hi_[:2]) / 2
                return bool(np.all(c >= low[:2] - 0.005) and np.all(c <= high[:2] + 0.005))
            starred = {n for name in group if name.endswith("*") for n in backend.objects if n.startswith(name[:-1])}
            overflow = [n for n in members if n in starred and not _inside(n)]
            move_opening_objects(backend, members, offset)
            for n in overflow:
                move_opening_objects(backend, (n,), np.array([0.0, 0.0, OverbedTable.seat_gap(backend, n, gap=0.001, shrink=0.5)]))
            moved_groups.append(members)
        low, high = backend.aabb(TRAY)
        # The tray is 18 mm deeper than the cabinet top and is shifted 25 mm west to leave the plate a margin from the wall.
        # The top of the low cabinet (EKET) measures below 0.350 m; the tray is placed at 0.3412 (about 1 mm above the top) so that
        # it and the plate, bowl and spoon do not drop on release.
        target = np.array([1.7825, 0.210, 0.3412])
        offset = target - np.array([*(low[:2] + high[:2]) / 2, low[2]])
        move_opening_objects(backend, (TRAY,), offset)
        # backend.aabb is the union of the pieces' rotated bounding boxes: its bottom lies 5-10 mm below the tray's real underside,
        # by an amount that depends on how the collision is cut into pieces. Seat the real underside 1 mm above the cabinet's
        # collision top instead (rays down through the tray's footprint, the tray itself excluded).
        lift = OverbedTable.seat_gap(backend, TRAY, gap=0.001)
        move_opening_objects(backend, (TRAY,), np.array([0.0, 0.0, lift]))
        tray_low, tray_high = backend.aabb(TRAY)
        tray_xy = (tray_low[:2] + tray_high[:2]) / 2
        # Bowl, plate and spoon each take a corner of the tray, so the plate does not rest on the tray's east rim.
        OverbedTable.place_dish(backend, "bowl", tray_xy + (-0.056, 0.064), tray_high[2], TRAY)
        OverbedTable.place_dish(backend, "plate_small", tray_xy + (0.049, -0.080), tray_high[2], TRAY)
        plate_low, plate_high = backend.aabb("plate_small")
        plate_xy = (plate_low[:2] + plate_high[:2]) / 2
        OverbedTable.place_dish(backend, "spoon", plate_xy, plate_high[2], "plate_small")
        for members in moved_groups:                            # after the tray has moved: a group that landed on something already there (the mug on the sweets) finds a free spot nearby
            resolve_overlap(backend, members, lift=False)

    @staticmethod
    def seat_gap(backend, name, gap=0.001, n=7, shrink=1.0):
        """Vertical move that puts the object's real lowest collision point `gap` above whatever collides below its footprint.
        shrink < 1: sample only that central fraction of the footprint (an aabb much larger than the real shape reaches over
        neighbours: the first-aid pouch's reached over the tray and was lifted to the tray's height)."""
        m, d = backend.model, backend.data
        o = backend.objects[name]
        zlow = np.inf
        for g in o["geoms"]:
            R = d.geom_xmat[g].reshape(3, 3)
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                mid = m.geom_dataid[g]
                V = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
                zlow = min(zlow, float((d.geom_xpos[g] + V @ R.T)[:, 2].min()))
            else:
                zlow = min(zlow, float(d.geom_xpos[g][2] - np.abs(R[2]) @ m.geom_aabb[g, 3:]))
        lo, hi = backend.aabb(name)
        mid, half = (lo + hi) / 2, (hi - lo) / 2 * shrink
        top = -np.inf
        gid = np.full(1, -1, dtype=np.int32)
        for x in np.linspace(mid[0] - half[0], mid[0] + half[0], n)[1:-1]:
            for y in np.linspace(mid[1] - half[1], mid[1] + half[1], n)[1:-1]:
                h = mujoco.mj_ray(m, d, np.array([x, y, hi[2] + 0.03]), np.array([0.0, 0.0, -1.0]), np.array([0, 0, 0, 1, 0, 0], dtype=np.uint8),
                                  1, int(o["body"]), gid)
                if h >= 0:
                    top = max(top, hi[2] + 0.03 - h)
        return 0.0 if not np.isfinite(top) else float(top + gap - zlow)

    @staticmethod
    def place_dish(backend, name, xy, upper_z, support):
        geom = np.full(1, -1, dtype=np.int32)
        ray_start = np.array([*xy, upper_z + 0.03])
        hit = mujoco.mj_ray(backend.model, backend.data, ray_start, np.array([0.0, 0.0, -1.0]),
                            np.array([0, 0, 0, 1, 0, 0], dtype=np.uint8), 1, -1, geom)
        if hit < 0 or geom[0] not in backend.objects[support]["geoms"]:
            raise RuntimeError(f"breakfast item {name}: no {support} under its placing spot")
        low, high = backend.aabb(name)
        offset = np.array([*xy, ray_start[2] - hit + 0.003])
        offset -= np.array([*(low[:2] + high[:2]) / 2, low[2]])
        move_opening_objects(backend, (name,), offset)
        resolve_overlap(backend, (name,), lift=True)          # the ray measures only the centre; on the tray rim or an uneven plate bottom the bowl and plate would sink in


# ---------------------------------------------------------------------------------------------- the glasses
class Glasses:
    """glasses_setup: physical openings and registry entries shared by the S01 glasses tasks (full room with fixtures only).
        morning     both curtain drapes slid to the end of their range (closed), the folded glasses in their hard case
        drawer      the hard case (glasses folded inside) at the front of the bedside table's top drawer
        shelf       the case empty in the drawer, the unfolded glasses on the TV shelf
    configure() also runs without a setup: it registers the temple levels and the drawer region."""
    CASE = "glasses_case"
    GLASSES = "eyeglasses"
    DRAWER = "bedside_table_topDrawer_01_obj_00"
    DRAWER_REGION = "bedside_table/top_drawer"
    TEMPLES = {
        "eyeglasses_joint_rightTemple_01_joint_00": 0,
        "eyeglasses_joint_leftTemple_01_joint_00": 1,
    }

    @staticmethod
    def register_names(names):
        names["regions"].append(Glasses.DRAWER_REGION)
        names["levels"].update({name: ["unfolded"] for name in Glasses.TEMPLES})

    @staticmethod
    def _set_joint(b, joint, value):
        b.data.qpos[joint.qposadr[0]] = value
        b.data.qvel[joint.dofadr[0]] = 0.0

    @staticmethod
    def _set_free(b, name, position, rotation):
        obj = b.objects[name]
        a, v = obj["qadr"], obj["dadr"]
        b.data.qpos[a:a + 3] = position
        b.data.qpos[a + 3:a + 7] = rotation.as_quat(scalar_first=True)
        b.data.qvel[v:v + 6] = 0.0

    @staticmethod
    def _put_on(b, name, center, height, rotation):
        Glasses._set_free(b, name, center, rotation)
        mujoco.mj_forward(b.model, b.data)
        lo, hi = b.aabb(name)
        obj = b.objects[name]
        q = b.data.qpos[obj["qadr"]:obj["qadr"] + 3]
        q[:2] += center[:2] - (lo[:2] + hi[:2]) / 2
        q[2] += height + 0.0006 - lo[2]
        mujoco.mj_forward(b.model, b.data)

    @staticmethod
    def _put_glasses_in_case(b):
        for name, folded_limit in Glasses.TEMPLES.items():
            joint = b.model.joint(name)
            Glasses._set_joint(b, joint, joint.range[folded_limit])
        case_body = b.objects[Glasses.CASE]["body"]
        case_rotation = Rotation.from_quat(b.data.xquat[case_body], scalar_first=True)
        # The folded pose that fits the case.
        position = b.data.xpos[case_body] + case_rotation.apply([0, -0.0216, 0.0135])
        relative_rotation = Rotation.from_quat([0.5, -0.5, -0.5, -0.5], scalar_first=True)
        Glasses._set_free(b, Glasses.GLASSES, position, case_rotation * relative_rotation)
        mujoco.mj_forward(b.model, b.data)

    @staticmethod
    def _set_drawer_contents(b):
        drawer = b.data.xpos[b.model.body(Glasses.DRAWER).id].copy()
        # Keep both small items in the drawer and clear an accessible spot at its front.
        for name, x, y, yaw in (
            ("pack_bandaid", -0.150, 0.138, 90),
            ("in_bedside_drawer_top_00_die_1", -0.070, 0.163, 0),
            (Glasses.CASE, -0.080, 0.058, 90),
        ):
            center = drawer + [x, y, -0.0665 + 0.005]       # raised 5 mm so the glasses case and plaster box do not sink into the drawer bottom
            Glasses._put_on(b, name, center, center[2], Rotation.from_euler("z", yaw, degrees=True))
        Glasses._clear(b, Glasses.CASE)

    @staticmethod
    def _clear(b, name, tries=3):
        """Push a placed item horizontally out of whatever loose drawer item it was put into (along the contact normal, depth + 1 mm),
        at most `tries` times. Example: the settled thermometer in the top drawer reaches 1.9 mm into the case's spot."""
        m, d = b.model, b.data
        root = int(m.body_rootid[b.objects[name]["body"]])
        for _ in range(tries):
            mujoco.mj_forward(m, d)
            worst, push = 0.0, None
            for i in range(d.ncon):
                c = d.contact[i]
                r1, r2 = int(m.body_rootid[m.geom_bodyid[c.geom1]]), int(m.body_rootid[m.geom_bodyid[c.geom2]])
                if root not in (r1, r2) or r1 == r2 or c.dist >= -0.0005 or c.dist >= worst:
                    continue
                n = np.array(c.frame[:3]) * (-1.0 if r1 == root else 1.0)      # the frame normal points from geom1 to geom2
                n[2] = 0.0
                if np.linalg.norm(n) < 1e-6:
                    continue
                worst, push = c.dist, n / np.linalg.norm(n) * (-c.dist + 0.001)
            if push is None:
                return
            q = d.qpos[b.objects[name]["qadr"]:b.objects[name]["qadr"] + 3]
            q += push
        mujoco.mj_forward(m, d)

    @staticmethod
    def configure(b, setup=None):
        for name in Glasses.TEMPLES:
            if mujoco.mj_name2id(b.model, mujoco.mjtObj.mjOBJ_JOINT, name) >= 0:
                b.reg.levels[name] = {"unfolded": 0.0}
        b.reg.regions[Glasses.DRAWER_REGION] = dict(body=Glasses.DRAWER, lo=[-0.410, -0.193, -0.067], hi=[-0.034, 0.193, 0.039])
        if setup is None:
            return
        if setup not in ("morning", "shelf"):
            raise ValueError(f"unknown glasses_setup {setup!r}")
        if b.info["lite"]:
            raise ValueError("glasses_setup needs the full S01 room")

        if setup == "morning":
            for panel in "ab":            # kit curtain: closed = every slide segment of the panel at its low end (they are coupled i/K)
                for k in range(1, 5):
                    joint = b.model.joint(f"curtains_{panel}_seg{k}_slide")
                    Glasses._set_joint(b, joint, joint.range[0])
        else:
            Glasses._set_drawer_contents(b)

        if setup == "shelf":
            # Put the unfolded glasses in the gap between the tea box and set-top box.
            shelf = b.data.xpos[b.model.body("tv_shelf_shelf").id]
            center = shelf + [-0.095, 0.190, 0.022]     # y 0.190 keeps the right temple out of the photo frame
            Glasses._put_on(b, Glasses.GLASSES, center, center[2], Rotation.identity())
            # The unfolded right temple can still overlap the convex hull of the photo frame's stand (the frame's settled orientation
            # varies slightly, -4 to -9 mm); the shelf has no free spot for the glasses, so the photo frame moves aside to the nearest
            # clear spot (<= 5 cm, only in this setup's opening).
            resolve_overlap(b, ("photo_frame_family",), lift=False, max_shift=0.05)
        else:
            Glasses._put_glasses_in_case(b)


# ---------------------------------------------------------------------------------------------- the bedside: tidying, the spare tissues
class Bedside:
    """bedside_setup: placements for tidying the bedside table (full room only).
        tissue_swap         a working tissue box in the bedside table's bottom drawer; the first-aid pouch, the hearing-aid case
                            and the lamp moved to make room"""
    GLASSES = "eyeglasses"
    COMMODE = "commode"
    TISSUES = "tissue_box"
    EMPTY_TISSUE_BOX = "empty_tissue_box"
    TISSUE_DRAWER = "bedside_table/bottom_drawer"
    BOTTOM_DRAWER_JOINT = "bedside_table_joint_bottomDrawer_01_joint_00"

    @staticmethod
    def register_names(names):
        names["objects"].extend([Bedside.COMMODE, "commode_pail", "commode_pail_lid", Bedside.TISSUES, Bedside.EMPTY_TISSUE_BOX, "bed_handset"])
        names["regions"].append(Bedside.TISSUE_DRAWER)
        names["obs_prefixes"].extend(["commode.", "commode_leg_", "tissue_box.", "bedside_drawer_bottom.", "ceiling_main.", "ceiling_entry.", "ceiling_entry2."])

    @staticmethod
    def _set_free(b, name, position, rotation):
        obj = b.objects[name]
        qa, va = obj["qadr"], obj["dadr"]
        b.data.qpos[qa:qa + 3] = position
        b.data.qpos[qa + 3:qa + 7] = rotation.as_quat(scalar_first=True)
        b.data.qvel[va:va + 6] = 0.0

    @staticmethod
    def _put_on(b, name, center, rotation):
        Bedside._set_free(b, name, center, rotation)
        mujoco.mj_forward(b.model, b.data)
        lo, hi = b.aabb(name)
        obj = b.objects[name]
        q = b.data.qpos[obj["qadr"]:obj["qadr"] + 3]
        q[:2] += center[:2] - (lo[:2] + hi[:2]) / 2
        q[2] += center[2] + 0.0008 - lo[2]
        mujoco.mj_forward(b.model, b.data)

    @staticmethod
    def _stock_drawer(b):
        m, d = b.model, b.data
        drawer = m.body(m.joint(Bedside.BOTTOM_DRAWER_JOINT).bodyid[0])
        b.reg.regions[Bedside.TISSUE_DRAWER] = dict(body=drawer.name, lo=[-0.42, -0.193, -0.124], hi=[-0.03, 0.193, 0.06])
        # The spare takes the southern part of the deep drawer. The soft first-aid
        # pouch goes to the window table; the other drawer items stay in place.
        # placed on the window table at its rest spot, origin z 0.7525 (at 0.747 its lowest piece was 5.1 mm into the table; it rests
        # about 4 mm deep under its own weight, origin 0.746, measured): put on by its aabb
        # at a nominal 0.740 it sat 10.2 mm into the table, and seated by rays it was lifted 75-89 mm and fell (its aabb and lowest
        # point do not describe the soft pouch); test_opening_overlap, final pass
        Bedside._set_free(b, "in_bedside_drawer_bottom_01_firstaid_soft", np.array([0.0, -2.202, 0.7525]), Rotation.from_euler("z", 90, degrees=True))
        mujoco.mj_forward(b.model, b.data)
        # Leave clear space for the rubbish on the top; the hearing aids stay in their case in the top drawer. The paper cup moves to
        # the inner side of the top.
        case = b.objects["hearing_aid_case"]
        qadr = case["qadr"]
        # raised 6 mm so the case and the two hearing aids do not sink into the drawer bottom; 6 mm east so the case's west
        # end does not sit 2.1 mm into the nail clipper lying west of it in the same drawer
        location = b.frame("bedside_table/top_drawer_hearing_case")[0] + np.array([0.006, 0.0, 0.006])
        move_opening_objects(b, ("hearing_aid_case", "hearing_aid_left", "hearing_aid_right"),
                             location - d.qpos[qadr:qadr + 3])
        # 66 mm east of the first choice, where the cup's rim reached the lamp base
        b.reg.frames["bedside_table/spot_s"] = lambda _: (np.array([-1.404, -1.454, .87475]), np.eye(3))
        # the task puts the crushed paper cup from the wastebasket on spot_s keeping its orientation; settled in the basket it
        # lies on its side and rolled 63 mm off the spot. It goes there in its authored (standing) orientation, placed here already
        cup = b.objects.get("in_wastebasket_rubbish_00_paper_cup_crushed")
        if cup is not None:
            ca = cup["qadr"]
            d.qpos[ca + 3:ca + 7] = m.qpos0[ca + 3:ca + 7]
            d.qvel[cup["dadr"]:cup["dadr"] + 6] = 0.0
            mujoco.mj_forward(m, d)
            b.place_object("in_wastebasket_rubbish_00_paper_cup_crushed", "bedside_table/spot_s")   # out of the basket at once: turned
            # upright in the basket it would sit in the bandage and the paper balls until the task moves it
        # south-east corner of the top for the tissue ball in_pedal_bin_05: 3 cm east of the default spot_se, which overlaps the oximeter (about 3 cm
        # from the edge, measured clear on the real geometry)
        b.reg.frames["bedside_table/spot_se"] = lambda _: (np.array([-1.254, -1.612, .876]), np.eye(3))
        lamp_qadr = b.objects["lamp_bedside"]["qadr"]
        d.qpos[lamp_qadr + 1] += 0.030       # 0.030 leaves the lamp base 5.1 mm from the glasses case (measured on the real geometry)
        position = d.xpos[drawer.id] + [-0.25, -0.122, -0.116]
        rotation = Rotation.identity()
        Bedside._set_free(b, Bedside.TISSUES, position, rotation)
        # Match the dispenser's existing weld relpose for all three free sheets.
        for i in range(3):
            joint = m.joint(f"{Bedside.TISSUES}_s{i}_sheet_free")
            qa, va = joint.qposadr[0], joint.dofadr[0]
            d.qpos[qa:qa + 3] = position + [0.0, 0.0, 0.08]
            d.qpos[qa + 3:qa + 7] = rotation.as_quat(scalar_first=True)
            d.qvel[va:va + 6] = 0.0
        mujoco.mj_forward(m, d)

    @staticmethod
    def configure(b, setup=None):
        if setup is None:
            return
        if b.info["lite"]:
            raise ValueError("bedside_setup needs the full S01 room")
        if setup == "tissue_swap":
            Bedside._stock_drawer(b)
        else:
            raise ValueError(f"unknown bedside_setup {setup!r}")


# ---------------------------------------------------------------------------------------------- water at the bedside, the spilled tea
class WaterService:
    """water_service: the overbed table, with everything on it, moved to the bedside (-0.42, -1.18) and braked, the kettle moved off
    the low cabinet, the water the vacuum flask pours into the lidded cup counted, and a 3.6 s settle before episode time zero.
    The two private observations (DIRECT_POUR, CUP_SUPPORTED) are read through S01Backend.obs."""
    WATER_CUP = "lidded_cup"
    WATER_FLASK = "thermos_flask"
    SERVICE_POINT = (-0.72, -1.11)
    DIRECT_POUR = "@s01.flask_to_cup_l"
    CUP_SUPPORTED = "@s01.cup_supported"

    @staticmethod
    def cup_supported(backend):
        """True when the table top actually carries the cup's base and the cup has come to rest after being put down."""
        cup = backend.objects[WaterService.WATER_CUP]
        speed = backend.data.qvel[cup["dadr"]:cup["dadr"] + 6]
        if np.linalg.norm(speed[:3]) > 0.02 or np.linalg.norm(speed[3:]) > 0.15:
            return False
        m, d = backend.model, backend.data
        cup_base = {g for g in cup["geoms"] if m.geom_bodyid[g] == cup["body"]}
        board = m.geom(TABLE_BOARD).id
        upward_load = 0.0
        T = contacts.table(m, d)                   # a cup asleep on the board keeps that contact
        for i in range(T.n):
            a, b = map(int, T.geom[i])
            if a == board and b in cup_base:
                normal_z = float(T.frame[i, 2])
            elif b == board and a in cup_base:
                normal_z = -float(T.frame[i, 2])
            else:
                continue
            if normal_z < 0.7:
                continue
            upward_load += T.normal(i) * normal_z
        weight = m.body_subtreemass[cup["body"]] * abs(m.opt.gravity[2])
        return bool(weight > 0.0 and upward_load >= 0.5 * weight)

    @staticmethod
    def prepare(backend):
        WATER_CUP = WaterService.WATER_CUP
        # The bed handset is not needed here and stays hooked on the bed rail, where it is stable in the settled room. (The top
        # drawer of the bedside table already holds 13 small items; the 32 cm handset does not fit in it.)

        # Clear a service area at the bedside and keep the space the existing things occupy. Everything on the table top (breakfast
        # tray with tableware and food, blister press, blister card and pills, tissue box, including what is stacked on the tray
        # or in the bowl) moves with the table, keeping its relative positions; moving the table alone would drop them on the floor.
        table = backend.objects[SERVICE_TABLE]
        xy = backend.data.qpos[table["qadr"]:table["qadr"] + 2]
        offset = np.r_[np.array([-0.42, -1.18]) - xy, 0.0]
        backend.moved_with_table = WaterService._move_with_table(backend, offset)
        for wheel in (0, 1):
            brake = backend.model.joint(f"overbed_table_caster{wheel}_brake")
            backend.data.qpos[brake.qposadr[0]] = brake.range[1]
            backend.data.qvel[brake.dofadr[0]] = 0.0
        mujoco.mj_forward(backend.model, backend.data)

        # This setup uses the thermos flask. The electric kettle, which shares the low cabinet top, moves to its standby spot by the
        # east wall.
        low, high = backend.aabb("kettle")
        backend.cabinet_clear_xy = (low[:2] + high[:2]) / 2
        offset = np.array([1.55, -1.01, 0.002]) - np.r_[backend.cabinet_clear_xy, low[2]]     # clear of the floor lamp (was 1.61)
        move_opening_objects(backend, ("kettle",), offset)

        # Count only the water from this flask that the target cup actually catches; overflow from a full cup is not counted.
        field = backend.sim.fields["liquid"]
        stream = field.stream
        backend.direct_pour = 0.0

        def record_stream(pos, liters, temp_c=22.0, source=None, **kwargs):
            before = field.s["c"][WATER_CUP]["V"]
            received_by = stream(pos, liters, temp_c, source=source, **kwargs)
            if source == "thermos" and received_by == WATER_CUP:
                backend.direct_pour += max(0.0, field.s["c"][WATER_CUP]["V"] - before)
            return received_by

        field.stream = record_stream
        backend.play_opening = lambda: WaterService.play_opening(backend)

    @staticmethod
    def _move_with_table(backend, offset):
        """Translate the table and the things on its top by the same offset (orientation unchanged, velocities cleared). Returns the
        names of the root bodies moved with it."""
        m, d = backend.model, backend.data
        riders = _on_table_joints(backend)
        move_opening_objects(backend, (SERVICE_TABLE,), offset)
        for j, _ in riders:
            a, v = m.jnt_qposadr[j], m.jnt_dofadr[j]
            d.qpos[a:a + 3] += offset
            d.qvel[v:v + 6] = 0.0
        mujoco.mj_forward(m, d)
        return [n for _, n in riders]

    @staticmethod
    def play_opening(backend, on_step=None):
        """The opening before episode time zero: let the semi-reclined resident and the service area settle for 3.6 s."""
        for tick in range(round(3.6 / backend.dt)):
            backend.step()
            if on_step is not None:
                on_step((tick + 1) * backend.dt)
        if backend.resident_state()["posture"] != "semi":
            raise RuntimeError("water service setup: the resident is not semi-reclined after the opening settle")
        backend.drain_events()


class SpilledTea:
    """spilled_tea: the mop and bucket in the bathroom (room.mop_extras, added by the adapter before the room is built) and
    steeped tea leaves in the enamel mug."""

    @staticmethod
    def prepare(backend):
        backend.sim.behaviors["mug"].prepare_tea_leaves(steep_s=30)


# ---------------------------------------------------------------------------------------------- walking and the wheelchair
class Mobility:
    """Private S01 mobility task geometry and opening state: the walk to the window, the walker docked in front of him
    (walker_docked), the wheelchair at the bed-transfer spot (wheelchair_transfer_start), the stool with his belongings
    (mobility_stool_at: a frame)."""
    # North of the bed, through the east aisle, and then west of the window table.
    WALK_WINDOW_PATH = ((-0.60, 0.18), (-0.125, 0.90), (0.675, 0.95),
                        (1.025, 0.05), (0.875, -1.50), (0.80, -1.58))
    WALK_OBSTACLES = ("paper_ball0", "slipper_left")
    TRANSFER_OBSTACLES = ("wooden_stool", "briefcase")
    TRANSFER_REGIONS = ("floor/wheelchair_approach", "floor/bed_transfer", "floor/entry_door", "floor/bath_door")
    # the seated resident and the walker / wheelchair
    WALKER_STAND_OFF_M = 0.13        # his ankle midpoint sits this far behind the walker's origin when it is docked in front of him
    WALKER_DOCK_TOL_M = 0.22         # "in front of him within reach": the walker's origin within this of the docked pose ...
    WALKER_DOCK_TOL_DEG = 25.0       # ... and its heading within this (the same tolerances the stand-up check used)

    @staticmethod
    def walker_path_clear(backend):
        path = np.asarray(Mobility.WALK_WINDOW_PATH)
        starts = path[:-1]
        segments = path[1:] - starts
        lengths_sq = np.einsum("ij,ij->i", segments, segments)
        for name in Mobility.WALK_OBSTACLES:
            lo, hi = backend.aabb(name)
            center = (lo[:2] + hi[:2]) / 2
            radius = np.linalg.norm(hi[:2] - center)
            t = np.clip(np.einsum("ij,ij->i", center - starts, segments) / lengths_sq, 0, 1)
            distance = np.linalg.norm(center - (starts + t[:, None] * segments), axis=1)
            if lo[2] < 0.25 and np.any(distance < 0.35 + radius):
                return False
        return True

    @staticmethod
    def transfer_path_clear(backend):
        for name in Mobility.TRANSFER_OBSTACLES:
            lo, hi = backend.aabb(name)
            for region in Mobility.TRANSFER_REGIONS:
                limits = backend.region(region)
                if np.all(hi > limits["lo"]) and np.all(lo < limits["hi"]):
                    return False
        return True

    @staticmethod
    def stage_loaded_stool(backend, frame):
        """Move the stool and its supported small objects together for the task opening."""
        stool = backend.objects["wooden_stool"]
        qa = stool["qadr"]
        start = backend.data.qpos[qa:qa + 3].copy()
        backend.place_object("wooden_stool", frame)
        delta = backend.data.qpos[qa:qa + 3] - start
        for name in ("newspaper1", "beanie", "grip_dynamometer_dial"):   # the ball of yarn that used to lie on it is no longer in the room
            if name not in backend.objects:
                continue
            item = backend.objects[name]
            qa, va = item["qadr"], item["dadr"]
            backend.data.qpos[qa:qa + 3] += delta
            backend.data.qvel[va:va + 6] = 0
        mujoco.mj_forward(backend.model, backend.data)

    @staticmethod
    def _yaw(rot):
        """Heading of a body whose local -Y is its forward: fwd = (sin yaw, -cos yaw)."""
        f = np.asarray(rot, float).reshape(3, 3) @ np.array([0.0, -1.0, 0.0])
        return float(np.arctan2(f[0], -f[1]))

    @staticmethod
    def walker_dock_pose(model, data, prefix="p_"):
        """(x, y, yaw) where the walker stands when it is docked in front of the seated resident: ahead of the midpoint of his ankles
        along the direction his pelvis faces."""
        feet = [data.xpos[model.body(prefix + f"foot.{s}").id] for s in "LR"]
        yaw = Mobility._yaw(data.xmat[model.body(prefix + "root").id])
        mid = (feet[0][:2] + feet[1][:2]) / 2
        return np.array([*(mid + np.array([np.sin(yaw), -np.cos(yaw)]) * Mobility.WALKER_STAND_OFF_M), yaw])

    @staticmethod
    def dock_walker(model, data, prefix="p_"):
        """Opening fixture: put the walker at the docked pose in front of the seated resident."""
        want = Mobility.walker_dock_pose(model, data, prefix)
        j = model.joint("walker_cross_frame_free")
        a, v = int(j.qposadr[0]), int(j.dofadr[0])
        data.qpos[a:a + 2] = want[:2]
        data.qpos[a + 3:a + 7] = Rotation.from_euler("z", want[2]).as_quat(scalar_first=True)
        data.qvel[v:v + 6] = 0
        mujoco.mj_forward(model, data)

    @staticmethod
    def walker_in_front(backend):
        """The walker stands in front of the seated resident within reach (docked pose within WALKER_DOCK_TOL_*)."""
        m, d = backend.model, backend.data
        if backend.resident_state()["posture"] not in ("edge", "armchair", "wheelchair"):
            return False
        want = Mobility.walker_dock_pose(m, d)
        b = m.body("walker_cross_frame").id if "walker" not in backend.objects else backend.objects["walker"]["body"]
        pos, yaw = d.xpos[b], Mobility._yaw(d.xmat[b])
        dyaw = abs((yaw - want[2] + np.pi) % (2 * np.pi) - np.pi)
        return bool(np.linalg.norm(pos[:2] - want[:2]) <= Mobility.WALKER_DOCK_TOL_M and np.degrees(dyaw) <= Mobility.WALKER_DOCK_TOL_DEG)

    @staticmethod
    def seat_at_transfer_start(model, data, resident, xy=(0.0102, 0.4357), yaw_deg=255.0):
        """Opening fixture for the wheelchair task: move the wheelchair, its cushion and the resident sitting in it, as one rigid
        group, to the bed-transfer position. Relative poses (the settled sitting contact) are unchanged; the floor is flat."""
        R = Rotation
        if resident.posture != "wheelchair":
            raise ValueError("wheelchair_transfer_start requires the resident to be seated in the wheelchair")
        FREE = mujoco.mjtJoint.mjJNT_FREE
        chair = model.body("wheelchair_frame").id if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "wheelchair_frame") >= 0 else None
        roots = []
        for j in range(model.njnt):
            if model.jnt_type[j] != FREE:
                continue
            b = int(model.jnt_bodyid[j])
            n = model.body(b).name
            if n.startswith("wheelchair") or n == resident.prefix + "root":
                roots.append((b, int(model.jnt_qposadr[j]), int(model.jnt_dofadr[j])))
                if chair is None and n.startswith("wheelchair") and "cushion" not in n:
                    chair = b
        if chair is None:
            raise ValueError("no wheelchair body in the model")
        p0 = data.xpos[chair].copy()
        yaw0 = float(np.degrees(np.arctan2(data.xmat[chair].reshape(3, 3)[1, 0], data.xmat[chair].reshape(3, 3)[0, 0])))
        rot = R.from_euler("z", yaw_deg - yaw0, degrees=True)
        for b, a, v in roots:
            p, q = data.qpos[a:a + 3].copy(), data.qpos[a + 3:a + 7].copy()
            data.qpos[a:a + 3] = np.array([xy[0], xy[1], p0[2]]) + rot.apply(p - p0)
            data.qpos[a + 3:a + 7] = (rot * R.from_quat(q, scalar_first=True)).as_quat(scalar_first=True)
            data.qvel[v:v + 6] = 0
        # the two slippers on the floor north of the bed would end up under the frame: shift them south-west, still on the floor, >= 39 mm clear
        for name in ("slipper_left_body", "slipper_right_body"):
            qa = model.jnt_qposadr[model.body_jntadr[model.body(name).id]]
            data.qpos[qa:qa + 2] += (-0.22, -0.06)
        mujoco.mj_forward(model, data)

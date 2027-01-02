"""Draw sprung upholstery using the fitted support columns, in the carrying body's frame."""

import re

import numpy as np


def _panels(asset, key):
    # Select only the upholstered surfaces of each rigid assembly, including their sewn trim.
    obj = asset.get("object")
    if obj == "bed":
        part = asset.get("part", "")
        return (part + "_0", "sheet_" + part)
    if obj == "wheelchair_cushion":
        return ("cu_body", "cu_piping", "cu_tag", "cu_zip")
    if obj == "armchair":
        if key.endswith("armchair_seat"):
            return ("cushion_seat", "piping_seat")
        if key.endswith("armchair_back"):
            return ("cushion_back",)
    if obj in ("pillow", "pillow_dented"):
        return ("body_0",)
    return ()


def collect(model, assets):
    """Describe rectangular column_surface grids once. Frames then only need their slide coordinates."""
    import mujoco

    owners = {
        model.body(asset["body"]).id: i
        for i, asset in enumerate(assets)
        if asset.get("object") in ("bed", "armchair", "wheelchair_cushion", "pillow", "pillow_dented")
    }
    if not owners:
        return [], []
    groups = {}
    for joint in np.flatnonzero(model.jnt_type == int(mujoco.mjtJoint.mjJNT_SLIDE)):
        b = model.jnt_bodyid[joint]
        if model.body_geomnum[b] != 1:
            continue
        match = re.fullmatch(r"(.+)_proxy_c(\d+)_(\d+)", model.geom(model.body_geomadr[b]).name)
        if match:
            key, x, y = match.groups()
            groups.setdefault((key, model.body_parentid[b]), []).append((int(x), int(y), b, joint))
    surfaces, addresses = [], []
    sections = {}
    for (key, parent), columns in groups.items():
        base = None
        if (
            parent not in owners
            and model.body(parent).name.endswith("_base")
            and model.body_jntnum[parent] == 1
            and model.jnt_type[model.body_jntadr[parent]] == mujoco.mjtJoint.mjJNT_SLIDE
        ):
            # A mattress follows its moving section directly. On fixed furniture the whole pad
            # rides on a shared translating base as well (the common sleep island).
            base = model.body_jntadr[parent]
            parent = model.body_parentid[parent]
        if parent not in owners:
            continue
        index = owners[parent]
        names = _panels(assets[index], key)
        if not names:
            continue
        cols = np.asarray(sorted(columns))
        nx, ny = (len(np.unique(k)) for k in cols[:, :2].T)
        if nx * ny != len(cols) or min(nx, ny) < 2:
            continue
        R = np.empty(9)
        mujoco.mju_quat2Mat(R, model.body_quat[cols[0, 2]])
        R = R.reshape(3, 3)
        centers = (model.body_pos[cols[:, 2]] @ R).reshape(nx, ny, 3)
        offset = len(addresses)
        sections.setdefault(key, {})[cols[0, 0]] = (cols[-1, 0], len(surfaces))
        addresses.extend(model.jnt_qposadr[cols[:, 3]])
        if base is not None:
            addresses.append(model.jnt_qposadr[base])
        surfaces.append(
            dict(
                index=index,
                names=names,
                offset=offset,
                rotation=R.tolist(),
                base=model.jnt_axis[base].tolist() if base is not None else None,
                x=centers[:, 0, 0].tolist(),
                y=centers[0, :, 1].tolist(),
                top=centers[:, :, 2].tolist(),
                sculpted=assets[index]["object"] in ("armchair", "pillow", "pillow_dented"),
            )
        )
    # Rows are numbered continuously across hinged sections. The fabric is continuous at
    # those joins, so blend in the adjacent end row where a panel finishes.
    for parts in sections.values():
        for end, i in parts.values():
            if end + 1 in parts:
                a, b = surfaces[i], surfaces[parts[end + 1][1]]
                a["right"] = b["offset"]
                b["left"] = a["offset"] + len(a["y"]) * (len(a["x"]) - 1)
    return surfaces, addresses


def _weights(axis, coords):
    # Linear interpolation to the outermost column, constant through the surrounding welt.
    a = np.asarray(axis)
    i = np.clip(np.searchsorted(a, coords) - 1, 0, len(a) - 2)
    t = np.clip((coords - a[i]) / (a[i + 1] - a[i]), 0.0, 1.0)
    return i, t


class Panel:
    """Rest vertices and precomputed interpolation for one mesh. No integration between frames."""

    def __init__(self, vertices, transform, surface, bottom):
        self.rest = vertices
        self.smooth = None
        R = np.asarray(surface["rotation"])
        A = transform[:3, :3]
        X = (vertices @ A.T + transform[:3, 3]) @ R
        i, u = _weights(surface["x"], X[:, 0])
        j, v = _weights(surface["y"], X[:, 1])
        n = len(surface["y"])
        self.ids = (i * n + j)[:, None] + np.array([0, n, 1, n + 1])
        self.weights = np.column_stack(((1 - u) * (1 - v), u * (1 - v), (1 - u) * v, u * v))
        height = np.asarray(surface["top"]).ravel()
        top = np.sum(height[self.ids] * self.weights, 1)
        # Anchor the underside to its board. Keep the top sheet and foam moving together.
        layer = np.clip((X[:, 2] - bottom) / np.maximum(top - bottom, 1.0e-6), 0.0, 1.0)
        self.weights *= layer[:, None]
        self.recess = None
        if surface.get("sculpted"):
            # Dented fabric already extends below some column tops. Limit the stroke to the
            # loaded surface including the 45-degree bevels common to these two types.
            self.recess = height[self.ids] - X[:, 2:3]
            self.blend = np.ones(len(vertices))
            overhang = np.zeros_like(self.recess)
            for axis, name in enumerate(("x", "y")):
                c = np.asarray(surface[name])
                half = (c[1] - c[0]) / 2
                center = c[self.ids // n if axis == 0 else self.ids % n]
                overhang = np.maximum(overhang, abs(center - X[:, axis : axis + 1]) - half)
                # Fade to simple compression in the rolled perimeter to preserve folds.
                edge = np.minimum(X[:, axis] - c[0], c[-1] - X[:, axis])
                self.blend = np.minimum(self.blend, np.maximum(edge, 0.0) / (2 * half))
            # A little of the linear response below the top keeps adjacent layers distinct.
            self.blend *= layer * (2 - layer)
            self.recess -= overhang + 0.002  # reserve 2 mm for the upholstery cover at the contact surface
        self.ids += surface["offset"]
        for edge, x in (("left", X[:, 0]), ("right", -X[:, 0])):
            if edge not in surface:
                continue
            width = abs(surface["x"][1] - surface["x"][0]) * 0.5
            mix = 0.5 * np.maximum(1.0 - (x - x.min()) / width, 0.0)
            self.ids = np.column_stack((self.ids, surface[edge] + j, surface[edge] + j + 1))
            cross = (mix * self.weights.sum(1))[:, None] * np.column_stack((1.0 - v, v))
            self.weights = np.column_stack((self.weights * (1.0 - mix[:, None]), cross))
        self.direction = np.linalg.solve(A, R[:, 2])
        base = surface["base"]
        self.base_index = surface["offset"] + len(height)
        self.base = None
        if base is not None:
            self.axial = np.dot(base, R[:, 2])
            self.base = layer[:, None] * (np.linalg.solve(A, base) - self.axial * self.direction)

    def posed(self, q):
        distance = np.sum(q[self.ids] * self.weights, 1)
        offset = 0.0
        if self.base is not None:
            offset = q[self.base_index] * self.axial
            distance += offset * self.weights.sum(1)
        if self.recess is not None:
            limit = np.max(q[self.ids] + self.recess, 1) + offset
            distance += self.blend * np.maximum(0.0, np.minimum(limit, 0.0) - distance)
        if self.smooth is not None:
            for _ in range(8):
                distance = self.smooth @ distance
        vertices = self.rest + distance[:, None] * self.direction
        if self.base is not None:
            vertices += q[self.base_index] * self.base
        if self.smooth is not None:
            vertices = vertices[self.corners]
        return vertices.astype(np.float32)


def _pillow_panel(mesh, vertices, transform, surface, bottom):
    # The pillow stores three separate corners per triangle. Share samples at identical
    # rest positions, diffuse the stroke on the fabric, then restore the original indexing.
    from scipy.sparse import csr_matrix

    points, corners = np.unique(vertices, axis=0, return_inverse=True)
    panel = Panel(points, transform, surface, bottom)
    edges = np.empty(2 * len(mesh.edges), np.int32)
    mesh.edges.foreach_get("vertices", edges)
    e = np.unique(np.sort(corners[edges].reshape(-1, 2), axis=1), axis=0)
    ids = np.arange(len(points))
    i, j = np.r_[e[:, 0], e[:, 1], ids], np.r_[e[:, 1], e[:, 0], ids]
    panel.smooth = csr_matrix((1.0 / np.bincount(i)[i], (i, j)))
    panel.corners = corners
    return panel


def _refine(mesh, transform, surface):
    # This cushion has a single n-gon spanning the seat. Split the native loop triangles
    # along the interpolation grid so contact under the middle can also move the top.
    import bmesh

    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        bmesh.ops.triangulate(bm, faces=list(bm.faces), quad_method="FIXED", ngon_method="EAR_CLIP")
        for i, name in enumerate(("x", "y")):
            axis = np.asarray(surface["rotation"])[:, i]
            normal = transform[:3, :3].T @ axis
            for pos in surface[name]:
                point = normal * ((pos - transform[:3, 3] @ axis) / (normal @ normal))
                bmesh.ops.bisect_plane(
                    bm, geom=[*bm.verts, *bm.edges, *bm.faces], dist=1e-6, plane_co=point, plane_no=normal
                )
        bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 3])
        bm.to_mesh(mesh)
        mesh.update()
    finally:
        bm.free()


def bind(surfaces, holders, local, children):
    """Create private deformable data per placement without changing linked library meshes."""
    bindings = []
    private = set()
    for surface in surfaces:
        i = surface["index"]
        holder = holders[i]
        if holder is None:
            continue
        coll = holder.instance_collection
        M = np.asarray(local[i]).copy()
        if coll is not None:
            if i not in private:
                coll = coll.copy()
                holder.instance_collection = coll
                private.add(i)
            M[:3, 3] -= M[:3, :3] @ np.asarray(coll.instance_offset)
            objects = list(coll.objects)
        else:
            M = M @ np.linalg.inv(np.asarray(holder.matrix_world))
            objects = children[i]
        panels = []
        bottom = None
        for ob in objects:
            name = re.sub(r"\.\d{3}$", "", ob.name)
            if ob.type != "MESH" or name not in surface["names"]:
                continue
            transform = M @ np.asarray(ob.matrix_world)
            if coll is not None:
                source = ob
                ob = source.copy()
                coll.objects.unlink(source)
                coll.objects.link(ob)
            ob.data = ob.data.copy()
            if name == "cu_body":
                _refine(ob.data, transform, surface)
            v = np.empty(len(ob.data.vertices) * 3, np.float32)
            ob.data.vertices.foreach_get("co", v)
            v = v.reshape(-1, 3)
            if name == surface["names"][0]:
                bottom = ((v @ transform[:3, :3].T + transform[:3, 3]) @ np.asarray(surface["rotation"])[:, 2]).min()
            # Mattress sheets already carry authored hinge shape keys. A dedicated relative
            # key adds compression without overwriting those keys or changing their values.
            target = ob.data.vertices
            if ob.data.shape_keys is not None:
                key = ob.shape_key_add(name="Spring compression", from_mix=False)
                key.value = 1.0
                target = key.data
            panels.append((ob.data, target, v, transform))
        if bottom is not None:
            size = len(surface["x"]) * len(surface["y"]) + int(surface["base"] is not None)
            start = surface["offset"]
            watch = list(range(start, start + size))
            for end in ("left", "right"):
                if end in surface:
                    watch.extend(range(surface[end], surface[end] + len(surface["y"])))
            prepared = []
            for mesh, target, v, M in panels:
                if surface["names"][0] == "body_0":
                    panel = _pillow_panel(mesh, v, M, surface, bottom)
                else:
                    panel = Panel(v, M, surface, bottom)
                prepared.append((mesh, target, panel))
            bindings.append((watch, prepared))
    return bindings


def update(bindings, values, previous):
    for region, panels in bindings:
        q = values[region]
        if previous is not None and np.array_equal(q, previous[region]):
            continue
        for mesh, target, panel in panels:
            target.foreach_set("co", panel.posed(values).ravel())
            mesh.update()

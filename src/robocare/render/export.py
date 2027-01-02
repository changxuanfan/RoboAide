"""Export the MuJoCo scene for Unreal: the static part (meshes, materials) once, then only poses and skin vertices per frame."""

import hashlib
import json
import os

import mujoco
import numpy as np
import trimesh

from robocare.render import support_surfaces
from robocare.render.object_visuals import local_targets, read_metadata

G = mujoco.mjtGeom


def _primitive(gtype, size):
    """Returns (vertices, faces, bevelled, smooth)."""
    if gtype == G.mjGEOM_BOX:
        m = trimesh.creation.box(extents=2 * size)
        return m.vertices, m.faces, True, False
    if gtype == G.mjGEOM_SPHERE:
        m = trimesh.creation.icosphere(subdivisions=3, radius=size[0])
    elif gtype == G.mjGEOM_ELLIPSOID:
        m = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
        m.vertices *= size
    elif gtype == G.mjGEOM_CAPSULE:
        m = trimesh.creation.capsule(height=2 * size[1], radius=size[0])
    elif gtype == G.mjGEOM_CYLINDER:
        m = trimesh.creation.cylinder(radius=size[0], height=2 * size[1], sections=48)
        return m.vertices, m.faces, True, True
    elif gtype == G.mjGEOM_PLANE:
        sx, sy = (size[0] or 20.0), (size[1] or 20.0)
        v = np.array([[-sx, -sy, 0], [sx, -sy, 0], [sx, sy, 0], [-sx, sy, 0]], float)
        return v, np.array([[0, 1, 2], [0, 2, 3]]), False, False
    else:
        return None
    return m.vertices, m.faces, False, True


def _material(model, matid, rgba):
    if matid < 0:
        return "", [float(x) for x in rgba]
    name = model.material(matid).name
    col = model.mat_rgba[matid].astype(float).copy()
    texids = np.atleast_1d(model.mat_texid[matid])
    texids = texids[texids >= 0]
    if len(texids):  # textured materials take the texture's mean colour
        t = int(texids[0])
        n = model.tex_height[t] * model.tex_width[t] * model.tex_nchannel[t]
        px = model.tex_data[model.tex_adr[t] : model.tex_adr[t] + n].reshape(-1, model.tex_nchannel[t])
        col[:3] *= px[:, :3].mean(0) / 255.0
    return name, [float(x) for x in col]


class Exporter:
    def __init__(self, model, max_group=2):
        self.model = model
        self.geoms = [g for g in range(model.ngeom) if model.geom_group[g] <= max_group]
        # speed.split_static / split_world copy a colliding geom into a split body under its own name and keep the original as
        # <name>__off (no collision, same look, same pose): render one of the two. Two coincident boxes shadow each other in a render
        # (S06's north wall rendered black with both drawn)
        names = {model.geom(g).name for g in self.geoms}
        self.geoms = [
            g
            for g in self.geoms
            if not ((model.geom(g).name or "").endswith("__off") and model.geom(g).name[:-5] in names)
        ]
        self.asset_bodies = []
        self.support_qadr = []
        self.stretch, self.use_stretch = (
            [],
            True,
        )  # multi-state fabrics are scaled along their track between two shapes (off with look["state_stretch"]=False)
        self.scn = mujoco.MjvScene(model, maxgeom=10)
        self.opt = mujoco.MjvOption()
        self.cam = mujoco.MjvCamera()

    def write_static(self, out_dir, look=None):
        m = self.model
        arrays, objs = {}, []
        kept = []
        for g in self.geoms:
            gtype = m.geom_type[g]
            bevel, smooth = False, True
            if gtype == G.mjGEOM_MESH:
                mid = m.geom_dataid[g]
                v = m.mesh_vert[m.mesh_vertadr[mid] : m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
                f = m.mesh_face[m.mesh_faceadr[mid] : m.mesh_faceadr[mid] + m.mesh_facenum[mid]]
            else:
                prim = _primitive(gtype, m.geom_size[g])
                if prim is None:
                    continue
                v, f, bevel, smooth = prim
            name = m.geom(g).name or f"geom{g}"
            mat, rgba = _material(m, m.geom_matid[g], m.geom_rgba[g])
            arrays[f"gv{g}"], arrays[f"gf{g}"] = np.asarray(v, np.float32), np.asarray(f, np.int32)
            ml = mat.lower()
            soft = 0.0
            if gtype == G.mjGEOM_BOX and any(k in ml for k in ("fabric", "pillow", "mattress", "cushion")):
                soft = 0.05 if "pillow" in ml else 0.03
            objs.append(
                dict(
                    name=name,
                    v=f"gv{g}",
                    f=f"gf{g}",
                    material=mat,
                    rgba=rgba,
                    bevel=bevel,
                    soft=soft,
                    smooth=smooth,
                    min_size=float(np.min(m.geom_size[g][m.geom_size[g] > 0])) if (m.geom_size[g] > 0).any() else 1.0,
                )
            )
            kept.append(g)
        self.geoms = kept
        skins = []
        for s in range(m.nskin):
            f = m.skin_face[m.skin_faceadr[s] : m.skin_faceadr[s] + m.skin_facenum[s]]
            arrays[f"sf{s}"] = np.asarray(f, np.int32)
            name = m.skin(s).name
            skins.append(
                dict(
                    name=name,
                    f=f"sf{s}",
                    nvert=int(m.skin_vertnum[s]),
                    material=name,
                    rgba=[float(x) for x in m.skin_rgba[s]],
                )
            )
        look = dict(look or {})
        self.use_stretch = bool(look.get("state_stretch", True))
        look["assets"], self.state_qadr, look["targets"] = self._asset_meta(look.get("assets", []), look.get("targets"))
        self.asset_bodies = [m.body(a["body"]).id for a in look.get("assets", [])]
        surfaces, self.support_qadr = support_surfaces.collect(m, look["assets"])
        if surfaces:
            look["support_surfaces"] = surfaces
        self.asset_names = [a["body"] for a in look.get("assets", [])]
        self.hidden = tuple(
            look.get("hidden", ())
        )  # external models starting with these prefixes are not rendered; may change at any time
        os.makedirs(out_dir, exist_ok=True)
        np.savez(os.path.join(out_dir, "static.npz"), **arrays)
        # Hash the ordered geometry once. MuJoCo may renumber the named NPZ
        # slots when props are added, even though the meshes stay identical.
        geometry = hashlib.sha256()
        for label, array in arrays.items():
            if label == "sf0":
                self.rigid_hash = geometry.hexdigest()
            geometry.update(str(array.shape).encode("ascii"))
            geometry.update(np.ascontiguousarray(array, dtype=array.dtype.newbyteorder("<")))
        with open(os.path.join(out_dir, "static.json"), "w") as file:
            json.dump(dict(objects=objs, skins=skins, look=look, geometry_sha256=geometry.hexdigest()), file)

    def _asset_meta(self, assets, targets):
        """Read two tables from each object's description and hand them to the render process:

        targets: {name: {kind: text/emission/image, object: object-local visual name, body: body key in the asset, ...}}
            display targets (screens, indicator lights). Full name = the asset's prefix in the scene + name, e.g.
            call_panel_led_call. Other keys (emit, color, text, value, pivot, ...) are passed through to the render process.
        states: {joint, values, collections} (or a list of such dicts, optionally with body naming the body the collections follow,
            the root body by default)
            multi-state assets (one set of folds each for curtains open/closed, towels hung/folded, ...). The joint's position in
            qpos is recorded here; every frame writes the joint position into the pose file and the render process shows the
            collection with the nearest value.
        Same-named targets written by the scene in look["targets"] take precedence."""
        m = self.model
        out, qadr, metas = [], [], {}
        found = {}
        self.stretch = []
        for a in assets:
            a = dict(a)
            src = a.get("file")
            if not src:
                out.append(a)
                continue
            d = os.path.dirname(src)
            if d not in metas:
                metas[d] = read_metadata(os.path.join(d, "object.json"))
            meta = metas[d]
            key = a.get("part", "")
            prefix = a["body"][: -len(key)] if key and a["body"].endswith(key) else a["body"] + "_"
            root = next((k for k, b in meta.get("bodies", {}).items() if not b.get("parent")), key)
            kit = meta.get("kit") or {}
            if kit.get("mount") == "ceiling" and kit.get("cutout_mm") and key in ("", root):
                # a recessed ceiling fitting (kit downlight: 75 mm cut-out): the render process opens the ceiling over its cut-out,
                # otherwise the ceiling plane caps the opening and the cone and the lit lens are never seen
                a["ceiling_cutout"] = dict(r=float(kit["cutout_mm"]) / 2000.0, z=float(kit.get("ceiling_plane_z", 0.0)))
            for name, target in local_targets(a, meta):
                found.setdefault(name, []).append(target)
            st = meta.get("states")
            if a.get("states"):  # the scene wrote states on the look entry directly (joint by its full model name)
                for e in a["states"]:
                    jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, e.get("joint", ""))
                    qadr.append(int(m.jnt_qposadr[jid]) if jid >= 0 else -1)
                    e.setdefault("initial", float(e["values"][0]))
            elif st:
                mine = []
                for e in st if isinstance(st, list) else [st]:
                    if e.get("body", root) != key:
                        continue
                    jid = -1
                    for jn in (prefix + e["joint"], e["joint"]):
                        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn)
                        if jid >= 0:
                            break
                    if jid < 0:
                        print(
                            f"multi-state asset {a['body']}: the model has no joint {prefix + e['joint']}, showing only the first state"
                        )
                    mine.append(
                        dict(
                            values=[float(v) for v in e["values"]],
                            collections=list(e["collections"]),
                            initial=float(e["values"][int(e.get("default", 0))]),
                        )
                    )
                    qadr.append(int(m.jnt_qposadr[jid]) if jid >= 0 else -1)
                    if (
                        e.get("stretch") and jid >= 0
                    ):  # scaled along the track between the two shapes, so the fixed end does not shift with the body
                        st_ = e["stretch"]
                        self.stretch.append(
                            (
                                len(out),
                                int(m.jnt_qposadr[jid]),
                                np.asarray(e["values"], float),
                                np.asarray(st_["center"], float),
                                np.asarray(st_["axis"], float),
                                float(st_["length0"]),
                            )
                        )
                if mine:
                    a["states"] = mine
            out.append(a)
        self.meta_targets = dict(found)
        found.update(targets or {})
        return out, qadr, found

    def write_frame(self, data, path, *, fit_clothing_if=None, filter_skin=None):
        arrays = self.frame_arrays(data, fit_clothing_if=fit_clothing_if, filter_skin=filter_skin)
        np.savez(path, **arrays)

    def frame_arrays(self, data, *, fit_clothing_if=None, filter_skin=None):
        """Render inputs in the caller's address space, valid through the next skin update."""
        m = self.model
        from robocare.resident.posed_garments import update_skin_scene

        # Geometry poses come directly from MjData. Only the skin buffers are needed here.
        mujoco.mjv_updateScene(m, data, self.opt, None, self.cam, 0, self.scn)
        if fit_clothing_if is None or fit_clothing_if(self.scn.skinvert.reshape(-1, 3)):
            update_skin_scene(m, data, self.scn)
        bpos, bmat = data.xpos[self.asset_bodies].copy(), data.xmat[self.asset_bodies].copy()
        if self.use_stretch:
            for i, qa, values, c, ax, L0 in self.stretch:
                q = float(data.qpos[qa])
                k = int(np.argmin(np.abs(values - q)))
                f = float(np.clip((L0 + q) / max(L0 + values[k], 1e-6), 0.7, 1.4))
                S = np.eye(3) + (f - 1.0) * np.outer(ax, ax)
                R = bmat[i].reshape(3, 3)
                bpos[i] += R @ (c - S @ c)
                bmat[i] = (R @ S).ravel()
        vis = m.geom_rgba[self.geoms, 3] > 0
        bhide = np.array([n.startswith(tuple(self.hidden)) if self.hidden else False for n in self.asset_names], bool)
        extra = dict(support_q=data.qpos[self.support_qadr]) if self.support_qadr else {}
        if m.nflex:
            extra["flex"] = data.flexvert_xpos.copy()
        skin = np.asarray(self.scn.skinvert[: 3 * int(m.skin_vertnum.sum())], np.float32)
        if filter_skin is not None:
            skin = filter_skin(skin)
        return dict(
            **extra,
            pos=data.geom_xpos[self.geoms],
            mat=data.geom_xmat[self.geoms],
            vis=vis,
            bpos=bpos,
            bmat=bmat,
            bhide=bhide,
            sq=np.array([data.qpos[q] if q >= 0 else np.nan for q in self.state_qadr], float),
            skin=skin,
        )

    def camera(self, data, name):
        cid = self.model.camera(name).id
        return dict(
            pos=data.cam_xpos[cid].tolist(), mat=data.cam_xmat[cid].tolist(), fovy=float(self.model.cam_fovy[cid])
        )

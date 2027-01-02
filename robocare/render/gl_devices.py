"""Body-mounted display surfaces for the diagnostic MuJoCo camera.

A room supplies measured surface geometry. Only the camera scene changes. Lamps are
small emissive primitives. LCDs use the actual camera frustum and optical depth so
a screen is clipped by occluders and hidden when viewed from behind.
"""

import json
from functools import lru_cache
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

from robocare import paths
from robocare.render import device_screens


def _local_maps():
    for room in sorted(Path(paths.BENCHMARK).glob("s0[1-6]")):
        path = room / "data" / "gl_devices.json"
        if path.is_file():
            yield room.name, json.loads(path.read_text())


def _available(model, body):
    return mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, body) >= 0


def prepare(m, scene_root=None, meta=None):
    """Compile a registry for a specific model. Explicit gl_devices override room metadata."""
    meta = meta or {}
    table = meta.get("gl_devices")
    if table is None and any(":" in k for k in meta):
        table = meta
    if table is None:
        table = {}
        room_id = str(scene_root or "").lower()
        if room_id not in {"home", *(f"s0{i}" for i in range(1, 7))}:
            room_id = next((p for p in Path(room_id).parts if p in {"home", *(f"s0{i}" for i in range(1, 7))}), "")
        maps = dict(_local_maps())
        if not room_id:
            # Anonymous film fixtures lack an adapter. Match the available physical mount names.
            names = [m.body(j).name for j in range(m.nbody)]
            if any(s.startswith("s03/") for s in names):
                room_id = "home"
            elif maps:
                room_id = max(
                    maps, key=lambda k: sum(_available(m, p["body"]) for row in maps[k].values() for p in row)
                )
        for room, rows in maps.items():
            if room_id not in (room, "home"):
                continue
            prefix = room + "/" if room_id == "home" and room != "s01" else ""
            for key, parts in rows.items():
                kind, name = key.split(":", 1)
                for part in parts:
                    body = prefix + part["body"]
                    if _available(m, body):
                        table.setdefault(f"{kind}:{prefix}{name}", []).append(dict(part, body=body))
        table.update(meta.get("object_displays", {}))
    return Registry(m, table, meta.get("images", {}))


def _unit(x):
    norm = np.linalg.norm(x)
    if not norm > 1e-8:
        raise ValueError("A display requires nonzero and independent right and up axes")
    return np.asarray(x) / norm


def _axes(right, up):
    right = _unit(right)
    normal = _unit(np.cross(right, up))
    return np.column_stack((right, np.cross(normal, right), normal))


@lru_cache(maxsize=32)
def _picture(key, override=None):
    if override:
        path = override
    elif key.startswith("intercom:"):
        path = device_screens.intercom_status_images().get(key)
    else:
        path = device_screens.resolve_screen(key)
        if path == key:  # unknown channels do not inherit the previous frame
            return None
    if not path or not Path(path).is_file():
        return None
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


@lru_cache(maxsize=64)
def _text(text, width, fg, bg):
    img = Image.new("RGB", (width, 160), bg)
    if text:
        draw = ImageDraw.Draw(img)
        for px in range(130, 5, -5):
            font = device_screens.font(px, "Bold")
            x0, y0, x1, y1 = draw.multiline_textbbox((0, 0), text, font=font, align="center")
            if x1 - x0 <= width - 8 and y1 - y0 <= 150:
                break
        draw.multiline_text(((width - x1 - x0) / 2, (160 - y1 - y0) / 2), text, font=font, fill=fg, align="center")
    return np.asarray(img)


def _color(value):
    return tuple(int(round(255 * np.clip(v, 0, 1))) for v in value)


def _pixels(camera, shape, center, axes, size):
    """Return image indices, normalized texture coordinates and optical depth for a clipped front face."""
    h, w = shape[:2]
    cam = _axes(np.cross(camera.forward, camera.up), camera.up)
    cam[:, 2] *= -1
    c = (center - camera.pos) @ cam
    basis = axes.T @ cam
    near = camera.frustum_near
    top, bottom = camera.frustum_top, camera.frustum_bottom
    step = (top - bottom) / h
    left = camera.frustum_center - (camera.frustum_width or (w * step)) / 2
    corners = c + (np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]]) * (0.5 * size)) @ basis[:2]
    if corners[:, 2].max() <= near or (basis[2, 2] if camera.orthographic else c @ basis[2]) >= 0:
        return None
    if corners[:, 2].min() <= near:
        x0, x1, y0, y1 = 0, w, 0, h
    else:
        xy = corners[:, :2]
        if not camera.orthographic:
            xy = xy * (near / corners[:, 2:3])
        x, y = (xy[:, 0] - left) / step, (top - xy[:, 1]) / step
        x0, x1 = max(0, int(np.floor(x.min()))), min(w, int(np.ceil(x.max())))
        y0, y1 = max(0, int(np.floor(y.min()))), min(h, int(np.ceil(y.max())))
    if x1 <= x0 or y1 <= y0:
        return None
    j, i = np.mgrid[y0:y1, x0:x1]
    x, y = left + (i + 0.5) * step, top - (j + 0.5) * step
    if camera.orthographic:
        origin = np.stack([x, y, np.zeros_like(x)], axis=-1)
        direction = np.asarray([0.0, 0.0, 1.0])
    else:
        origin = 0.0
        direction = np.stack([x / near, y / near, np.ones_like(x)], axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = ((c - origin) @ basis[2]) / (direction @ basis[2])
        uv = (origin + z[..., None] * direction - c) @ basis[:2].T / size
    valid = (np.abs(uv) <= 0.5).all(axis=-1) & (z >= near) & (z < camera.frustum_far)
    if not valid.any():
        return None
    return j[valid], i[valid], uv[valid], z[valid]


class Registry:
    def __init__(self, model, table, images):
        self.images = images
        self.mounts, self.screens = [], []
        for key, parts in table.items():
            kind = key.partition(":")[0]
            if kind not in {"text", "image", "emission", "surface"}:
                raise ValueError(key)
            for p in parts:
                body = model.body(p["body"]).id
                axes = np.eye(3) if "radius" in p else _axes(p["right"], p["up"])
                self.mounts.append((key, kind, body, np.array(p["center"]), axes, p))

    def add(self, sc, m, d, visual):
        """Run after every scene update, including frames with no illuminated devices."""
        self.screens.clear()
        for key, kind, b, offset, local, p in self.mounts:
            if kind != "surface" and key not in visual:
                continue
            v = visual.get(key, 1.0)
            rotation = d.xmat[b].reshape(3, 3)
            center = d.xpos[b] + rotation @ offset
            axes = rotation @ local
            if kind in ("text", "image"):
                self.screens.append((key, kind, center, axes, np.array(p["size"]), p))
                continue
            if sc.ngeom >= sc.maxgeom:
                continue
            if isinstance(v, (list, tuple, np.ndarray)):
                power, rgb = v[0], v[1:4]
            else:
                power, rgb = v, p.get("color", [1.0, 0.85, 0.6])
            if "radius" in p:
                typ, size = mj.mjtGeom.mjGEOM_SPHERE, [p["radius"], 0.0, 0.0]
            else:
                typ, size = mj.mjtGeom.mjGEOM_BOX, [p["size"][0] / 2, p["size"][1] / 2, 0.00015]
            level = float(np.clip(power, 0, 1))
            tint = (0.08 + 0.92 * level) * np.asarray(rgb)
            geom = sc.geoms[sc.ngeom]
            mj.mjv_initGeom(
                geom, typ, np.asarray(size), center, axes.reshape(-1), np.asarray([*tint, 1], dtype=np.float32)
            )
            geom.emission = 0.0 if kind == "surface" else level
            geom.castshadow = 0
            sc.ngeom += 1

    def draw(self, renderer, rgb, visual):
        """Map true native output onto front-facing display pixels only, respecting intervening geometry."""
        if not self.screens:
            return rgb
        camera = mj.mjv_averageCamera(*renderer.scene.camera)
        depth = None
        for key, kind, center, axes, size, p in self.screens:
            pixels = _pixels(camera, rgb.shape, center, axes, size)
            if pixels is None:
                continue
            if depth is None:
                renderer.enable_depth_rendering()
                try:
                    depth = renderer.render()
                finally:
                    renderer.disable_depth_rendering()
            j, i, uv, z = pixels
            # Tolerance covers finite depth precision for a plane coincident with its housing.
            good = z <= depth[j, i] + 0.0002
            if not good.any():
                continue
            j, i, uv = j[good], i[good], uv[good]
            value = visual[key]
            if not value and p.get("hide_when_empty"):
                continue
            if kind == "text":
                width = int(np.clip(160 * size[0] / size[1], 64, 2048))
                tex = _text(
                    str(value or ""),
                    width,
                    _color(p.get("fg", [0.9, 1.0, 0.95])),
                    _color(p.get("bg", [0.03, 0.04, 0.05])),
                )
            else:
                tex = _picture(value, self.images.get(value)) if value and value != "off" else None
            if tex is None:
                rgb[j, i] = 0
            else:
                h, w = tex.shape[:2]
                x = np.clip(((uv[:, 0] + 0.5) * w).astype(int), 0, w - 1)
                y = np.clip(((0.5 - uv[:, 1]) * h).astype(int), 0, h - 1)
                rgb[j, i] = tex[y, x]
                depth[j, i] = z[good]
        return rgb


class CollisionProxy:
    """Opt-in diagnostics only. Render invisible collision hulls in muted per-body colors.

    MuJoCo hides group 3 by default. Expose
    those hulls only while populating the diagnostic camera. Never expose resident
    contact bodies, force helpers, control sites, or observer state.
    """

    def __init__(self, model):
        import zlib

        groups = model.geom_group == 3
        collision = (model.geom_conaffinity | model.geom_contype) != 0
        bodies = model.geom_bodyid
        excluded = np.array(
            [model.body(i).name.startswith(("mc_", "ma_", "mb_", "p_", "robot_", "robot/")) for i in range(model.nbody)]
        )
        self.ids = np.flatnonzero(groups)
        proxy = collision & ~excluded[bodies] & (model.geom_rgba[:, 3] > 0)
        self.visible = proxy[self.ids]
        palette = np.array(
            [
                [0.72, 0.62, 0.50],
                [0.62, 0.52, 0.42],
                [0.78, 0.74, 0.66],
                [0.55, 0.60, 0.62],
                [0.66, 0.70, 0.60],
                [0.80, 0.70, 0.58],
                [0.58, 0.55, 0.62],
                [0.70, 0.66, 0.58],
            ]
        )
        colors = [zlib.crc32(model.body(i).name.encode()) % len(palette) for i in range(model.nbody)]
        self.colors = palette[np.asarray(colors)[model.body_rootid[bodies[self.ids]]]]
        self.options = mj.MjvOption()
        self.options.geomgroup[3] = 1
        self.options.sitegroup[:] = 0
        self.options.flags[mj.mjtVisFlag.mjVIS_TENDON] = 0

    def update(self, r, model, data, camera):
        records = model.geom_rgba[self.ids].copy()
        try:
            model.geom_rgba[self.ids, :3] = self.colors
            model.geom_rgba[self.ids, 3] = self.visible
            r.update_scene(data, camera=camera, scene_option=self.options)
        finally:
            model.geom_rgba[self.ids] = records

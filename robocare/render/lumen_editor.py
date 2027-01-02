"""RoboCareRenderer offscreen worker. Runs in UE's Python interpreter, never the robot process."""

import json
import math
import os
import select
import socket
import time
import traceback
from collections import deque
from pathlib import Path

import unreal as ue

root = Path(os.environ["ROBOCARE_FRAME_DIR"])
channel = socket.socket(socket.AF_UNIX)
channel.connect("\0" + os.environ["ROBOCARE_SOCKET"])
if marker := os.environ.get("ROBOCARE_SHADER_READY"):
    # The editor has loaded the common shaders. Scene import is independent.
    Path(marker).touch()
incoming = bytearray()
pending = deque()
callback = None


class NativeSaveError(RuntimeError):
    """The editor imported a group but failed to persist its packages."""


def publish(name, data):
    tmp = root / (name + ".part")
    tmp.write_text(json.dumps(data))
    tmp.replace(root / name)


def transform(actor, p):
    actor.set_actor_location_and_rotation(ue.Vector(*p[:3]), ue.Rotator(pitch=p[3], yaw=p[4], roll=p[5]), False, True)
    if len(p) == 9:
        actor.set_actor_scale3d(ue.Vector(*p[6:]))


def spawn(cls):
    return editor.spawn_actor_from_class(cls, ue.Vector(), ue.Rotator(), True)


def layered_sheet(asset):
    # Sub-millimetre printing can merge into the backing under Nanite.
    # Use the local import bounds (cm), independent of placement and rotation.
    box = asset.get_bounding_box()
    spans = box.max - box.min
    thin, width, _ = sorted((spans.x, spans.y, spans.z))
    return thin <= 3.0 and thin * 4 <= width


def lumen_pigment(rgb, metal, rough):
    """Lift dark coloured finishes in linear light while keeping their hue."""
    y = sum(a * b for a, b in zip(rgb, (0.2126, 0.7152, 0.0722)))
    peak = max(rgb)
    if not 0.004 < y < 0.14 or peak >= 0.36:
        return None
    # Fade to zero at the midtones and on neutral paint. Dark rough
    # metals also lose their colour when indirect reflections are weak.
    saturation = (peak - min(rgb)) / peak
    weight = saturation**2
    if metal >= 0.8 and rough >= 0.25:
        weight = max(weight, 0.8)
    scale = min(4.8, 0.36 / peak, 1 + weight * (0.14 - y) ** 2 / (0.14 * y))
    if scale <= 1.03:
        return None
    return tuple(v * scale for v in rgb)


# Linear RGB multipliers for kit diffuse textures. Lift cool channels a
# little more on warm woods to retain brown grain under warm indoor lamps.
# Keep floor planks, white cloth, printed surfaces and custom tints intact.
_INTERIOR_GAIN = {
    "walnut_oiled": (2.00, 2.30, 2.65),
    "walnut_worn": (1.85, 2.15, 2.50),
    "walnut_matte": (1.75, 2.05, 2.25),
    "oak_matte": (1.06, 1.14, 1.24),
    "oak_oiled": (1.12, 1.22, 1.32),
    "oak_rift_oiled": (1.10, 1.22, 1.36),
    "teak_oiled": (1.34, 1.50, 1.56),
    "leather_cognac": (1.25, 1.40, 1.50),
    "wool_herringbone": (1.22, 1.25, 1.28),
    "wool_boucle": (1.18, 1.20, 1.22),
    "linen_natural": (1.15, 1.16, 1.17),
}


# Fixed fittings use their local wiring names in both standalone and
# connected scenes. Keep this separate from movable emitters and LEDs.
_FIXTURE_OUTPUT = {
    "cove_living_n": 3.0,
    "pendant_main": 3.0,
    "shelf_light": 4.2,
    "bath_mirror_under": 4.2,
    "bath_mirror_halo": 4.2,
}


# Fixed task-room lighting, in addition to the shared fixture response.
# Preserve the sun, movable reading lamps, status LEDs and task dimmers.
_RT_OUTPUT = {
    "ceiling_main": 8.1,
    "ceiling_bed": 12.3,
    "ceiling_armchair": 3.57,
    "ceiling_entry": 9.8,
    "ceiling_entry2": 9.8,
    "ceiling_w": 14.0,
    "ceiling_e": 14.0,
    "cove_living_n": 4.72,
    "dining_pendant": 4.0,
    "bath_main": 2.72,
    "bath_slot_vanity": 4.08,
}
_SOFTWARE_OUTPUT = {
    "balcony_ceiling": 12.0,
    "balcony_wall": 8.0,
    "porch_lantern": 60.0,
    "ceiling_main": 6.3,
    "ceiling_bed": 23.04,
    "ceiling_armchair": 7.843,
    "ceiling_entry": 19.2,
    "ceiling_entry2": 19.2,
    "ceiling_w": 21.675,
    "ceiling_e": 21.675,
    "bath_main": 4.944,
    "cove_living_n": 3.8,
}


def fixture_output(name, hardware=False, *, cone=None, width=None):
    local = name.rsplit("/", 1)[-1]
    if local.startswith("downlight_"):
        # The narrow 70-degree spots and broad 80-degree spots have the
        # same wiring names. Use the authored beam, including in one room.
        if hardware:
            return 4.16
        return 8.64 if cone == 70 else 0.72
    # The compact ceiling bowls in bedrooms share a name with the
    # larger kitchen panel. Keep the response independent of room ids.
    if local == "ceiling_main" and not hardware and width is not None and abs(width - 0.3) < 0.001:
        return 14.4
    if local.startswith("downlights_living_") or name.startswith("context/"):
        return 15.84 if hardware else 22.842
    if local.startswith("bath_dl_"):
        return 5.5488 if hardware else 5.304
    if local.startswith("foyer_downlight_"):
        # The door is recessed. Taper the lift towards the console window.
        gain = {"foyer_downlight_door": 4.0, "foyer_downlight_bench": 2.6, "foyer_downlight_console": 1.65}.get(
            local, 1.0
        )
        return (1.0 if hardware else 1.65) * gain
    gains = _RT_OUTPUT if hardware else _SOFTWARE_OUTPUT
    return _FIXTURE_OUTPUT.get(local, 1.0) * gains.get(local, 1.0)


def bingo_finish(mesh, index, mat, body, material):
    """Apply the frame finish and deepen only the numbered colour prints."""
    part = body.removeprefix("asset_").rsplit("/", 1)[-1]
    if part in ("bingo_cage_cage", "bingo_cage_base") and material in {
        "S05_midnight",
        "S05_teal",
        "S05_Play_brass.001",
        "S05_gold",
        "ab_brass",
        "bg_wire",
    }:
        coating = mesh.create_dynamic_material_instance(index)
        coating.set_vector_parameter_value("BaseColorFactor", ue.LinearColor(0.80, 0.745, 0.625, 1.0))
        coating.set_scalar_parameter_value("RoughnessFactor", 0.37)
        coating.set_scalar_parameter_value("MetallicFactor", 0.15)
        return True
    if not part.startswith("bingo_b_"):
        return False
    number = part[8:].removesuffix("_ball")
    if not number.isdecimal() or material != f"ball_ball_{number}" or 31 <= int(number) <= 45:
        return False
    # Each ball has its own print. Adjust its private editor texture at
    # scene load, keeping the white number field and black ink neutral.
    texture = ue.MaterialEditingLibrary.get_material_instance_texture_parameter_value(mat, "BaseColorTexture")
    if not texture or texture.get_name() == "T_White_srgb":
        return False
    texture.set_editor_properties(dict(adjust_saturation=1.45, adjust_rgb_curve=1.24))
    return True


_WEAVES = {"sweater": ("knit", 0.48), "sweater_rib": ("rib", 0.32), "pants": ("wool", 0.30)}


# Scale only authored maps. The kit expresses roughness and normals in
# texture space; leave painted, emissive and single-colour slots alone.
_RELIEF = {
    "oak_matte": (0.55, 0.98),
    "oak_oiled": (0.60, 0.95),
    "oak_rift_oiled": (0.68, 0.94),
    "walnut_oiled": (0.73, 0.95),
    "walnut_worn": (0.72, 1.0),
    "travertine_honed": (0.50, 0.98),
    "ceramic_white": (0.22, 0.91),
    "wool_herringbone": (1.12, 0.97),
    "linen_natural": (1.04, 0.98),
}


def sweater_colour(cloth, part):
    if part in ("mc_sweater", "ma_sweater"):
        cloth.set_vector_parameter_value("BaseColorFactor", ue.LinearColor(0.20, 0.46, 0.58, 1.0))
        cloth.set_scalar_parameter_value("RoughnessFactor", 0.83)


def static_finish(mesh, index, mat, material, diffuse=None):
    """Share a local finish without changing source textures or the native asset."""
    edit = ue.MaterialEditingLibrary
    gain = _INTERIOR_GAIN.get(diffuse)
    relief = _RELIEF.get(diffuse)
    brushed = material.startswith(("bronze_brushed_w", "steel_brushed_w"))
    if brushed:
        relief = (0.80, 0.94)
    if relief:
        for slot in ("NormalTexture", "MetallicRoughnessTexture"):
            detail = edit.get_material_instance_texture_parameter_value(mat, slot)
            if not detail or detail.get_name().startswith(("T_Generic_", "T_White")):
                relief = None
                break
    if gain or relief:
        instance = mesh.create_dynamic_material_instance(index)
        if gain:
            instance.set_vector_parameter_value("BaseColorFactor", ue.LinearColor(*gain, 1.0))
        if brushed and relief:
            instance.set_scalar_parameter_value("AnisotropyStrength", 0.38)
        if relief:
            instance.set_scalar_parameter_value("NormalScale", relief[0])
            instance.set_scalar_parameter_value("RoughnessFactor", relief[1])
        return instance

    texture = edit.get_material_instance_texture_parameter_value(mat, "BaseColorTexture")
    if not texture or texture.get_name() != "T_White_srgb":
        return None
    base = edit.get_material_instance_vector_parameter_value(mat, "BaseColorFactor")
    glow = edit.get_material_instance_vector_parameter_value(mat, "EmissiveFactor")
    if base.a < 0.999 or max(glow.r, glow.g, glow.b) > 0:
        return None
    metal = edit.get_material_instance_scalar_parameter_value(mat, "MetallicFactor")
    rough = edit.get_material_instance_scalar_parameter_value(mat, "RoughnessFactor")
    rgb = lumen_pigment((base.r, base.g, base.b), metal, rough)
    brass = "brass" in material.lower() and metal > 0.60
    if not brass and rgb is None:
        return None
    instance = mesh.create_dynamic_material_instance(index)
    if brass:
        # A little diffuse response keeps fine wire legible between
        # highlights. The shared ab_brass source is nearly black olive.
        if material == "ab_brass":
            rgb = (0.46, 0.23, 0.065)
            rough = 0.39
        instance.set_scalar_parameter_value("MetallicFactor", 0.60)
        instance.set_scalar_parameter_value("RoughnessFactor", max(rough, 0.39))
    if rgb is not None:
        instance.set_vector_parameter_value("BaseColorFactor", ue.LinearColor(*rgb, base.a))
    return instance


def plant_tint(material):
    """Linear colour for the three moisture states and the unglazed plant dish."""
    if material == "pl_saucer_s":
        return (0.42, 0.119, 0.045)
    if not material or not material.startswith("pl_pothos_"):
        return None
    part, _, state = material.removeprefix("pl_pothos_").partition("_")
    if part == "leaf":
        return {"ok": (0.057, 0.213, 0.041), "droop": (0.12, 0.175, 0.039), "wilt": (0.210, 0.122, 0.036)}.get(state)
    return {"stem": (0.027, 0.082, 0.012), "yel": (0.24, 0.245, 0.02)}.get(part)


def mirror_finish(material, asset):
    """Keep flat mirrors sharp and soften missing rays on compact curved reflectors."""
    if material not in ("mirror_silver", "magnifier_glass", "m_opaque__glass__glossy_mirror_a01"):
        return None
    box = asset.get_bounding_box()
    spans = box.max - box.min
    # An identical silver material is shared by a magnifier and a cabinet
    # in some layouts. Classify in local cm, never by a room or actor ID.
    if max(spans.x, spans.y, spans.z) <= 25:
        return 0.14, 0.72
    return 0.018, 1.0


def dot(a, b):
    return a.x * b.x + a.y * b.y + a.z * b.z


def unit(v):
    return v * (1 / max(math.sqrt(dot(v, v)), 1e-8))


def reflection(v, normal):
    return v - normal * (2 * dot(v, normal))


def projection(distance, half, side, top):
    """Off-axis frustum in UE row order, with reversed Z just beyond the glass."""

    def plane(x, y, z, w):
        row = ue.Plane()
        row.x, row.y, row.z, row.w = x, y, z, w
        return row

    scale = distance / half
    return ue.Matrix(
        plane(scale, 0.0, 0.0, 0.0),
        plane(0.0, scale, 0.0, 0.0),
        plane(-side / half, -top / half, 0.0, 1.0),
        plane(0.0, 0.0, distance + 0.7, 0.0),
    )


def mirror_coverage(points, width, height):
    """Clip the ordered four corners of a mirror to the camera rectangle."""
    for axis, bound, side in ((0, 0.0, 1), (1, 0.0, 1), (0, width, -1), (1, height, -1)):
        if not points:
            return 0.0, 0.0
        clipped = []
        a = points[-1]
        for b in points:
            da, db = side * (a[axis] - bound), side * (b[axis] - bound)
            if (da >= 0) != (db >= 0):
                t = da / (da - db)
                clipped.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))
            if db >= 0:
                clipped.append(b)
            a = b
        points = clipped
    if len(points) < 3:
        return 0.0, 0.0
    area = abs(sum(a[0] * b[1] - a[1] * b[0] for a, b in zip(points, points[1:] + points[:1]))) * 0.5
    extent = max(max(axis) - min(axis) for axis in zip(*points))
    return extent, area


def mirror_resolution(pixels, curved, previous):
    """Bound the HDR pool and avoid oscillation at a size threshold."""
    if curved:
        return 384 if pixels > (180 if previous == 384 else 230) else 256
    if pixels > (630 if previous == 896 else 740):
        return 896
    if pixels < (260 if previous == 320 else 210):
        return 320
    return 640


class Mirror:
    """A reflected view of one local mesh section. Units are UE centimetres."""

    @classmethod
    def from_section(cls, mesh, slot):
        asset = mesh.get_editor_property("static_mesh")
        if slot >= asset.get_num_sections(0):
            return None
        # RoboCareRenderer runs inside the editor, where CPU mesh buffers are resident.
        # Cooked builds would need the CPU Access flag on these assets.
        vertices, indices, normals, _, _ = ue.ProceduralMeshLibrary.get_section_from_static_mesh(asset, 0, slot)
        if len(vertices) < 3 or len(normals) != len(vertices) or len(indices) % 3:
            return None
        coords = [[getattr(v, axis) for v in vertices] for axis in "xyz"]
        spans = [max(values) - min(values) for values in coords]
        thin, width, height = sorted(spans)
        if width < 8 or thin > min(width * 0.06, 1.5):
            return None
        # GLB deduplication can alias the cabinet and magnifier to either
        # material name. Use the actual section size and depth in both layouts.
        curved = height <= 25 and thin > width * 0.01
        axis = spans.index(thin)
        center = [(min(v) + max(v)) / 2 for v in coords]
        center[axis] = min(coords[axis]) if curved else max(coords[axis])
        # A one-sided insert can be mounted either way. For a closed solid
        # the two normal fields cancel, so use its authored positive face.
        facing = sum(getattr(v, "xyz"[axis]) for v in normals)
        sign = -1.0 if facing < -len(normals) * 0.5 else 1.0
        if sign < 0:
            center[axis] = max(coords[axis]) if curved else min(coords[axis])
        face = ue.Vector(*(sign if i == axis else 0.0 for i in range(3)))
        return cls(mesh, vertices, indices, normals, ue.Vector(*center), face, height, curved)

    def __init__(self, mesh, vertices, indices, normals, center, face, size, curved):
        self.mesh, self.vertices, self.indices, self.normals = mesh, vertices, indices, normals
        self.center, self.face, self.size, self.curved = center, face, size, curved
        self.layer = self.view = None
        self.previous = None
        self.pixels = 0
        self.area = 0
        self.targets = {}
        self.corners = []
        if vertices:
            axes = [a for a in "xyz" if not getattr(face, a)]
            lo, hi = [[op(getattr(v, a) for v in vertices) for a in axes] for op in (min, max)]
            for x, y in ((0, 0), (1, 0), (1, 1), (0, 1)):
                point = {axes[0]: (lo, hi)[x][0], axes[1]: (lo, hi)[y][1]}
                self.corners.append(ue.Vector(*(point.get(a, getattr(center, a)) for a in "xyz")))

    def visible(self, camera, width, height, hfov):
        tf = self.mesh.get_world_transform()
        center = tf.transform_location(self.center)
        delta = center - camera.get_actor_location()
        normal = unit(tf.transform_direction(self.face))
        distance = -dot(delta, normal)
        depth = dot(delta, camera.get_actor_forward_vector())
        if distance < 5 or depth <= 0:
            return None
        # Use image coverage so a distant mirror remains active through a doorway.
        # A smaller exit threshold prevents toggling along a viewport edge.
        threshold = 36 if self.previous is not None else 48
        half = depth * math.tan(math.radians(hfov * 0.5))
        if (
            self.size * width < 2 * half * threshold
            or abs(dot(delta, camera.get_actor_right_vector())) > half + self.size * 0.7
            or abs(dot(delta, camera.get_actor_up_vector())) > half * height / width + self.size * 0.7
        ):
            return None
        # Estimate visible coverage after clipping to the viewport. A nearby
        # edge-on strip should not displace a smaller, front-facing mirror.
        right, up = camera.get_actor_right_vector(), camera.get_actor_up_vector()
        forward = camera.get_actor_forward_vector()
        eye = camera.get_actor_location()
        focal = depth * width / (2 * half)
        points = []
        for corner in self.corners:
            v = tf.transform_location(corner) - eye
            scale = focal / max(1.0, dot(v, forward))
            points.append((width * 0.5 + scale * dot(v, right), height * 0.5 + scale * dot(v, up)))
        self.pixels, self.area = mirror_coverage(points, width, height)
        if self.pixels < threshold or self.area < threshold**2 / 4:
            return None
        return tf, center, normal, distance

    def open(self, main, shared=None):
        if shared is not None:
            self.actor, self.view, self.texture = shared.actor, shared.view, shared.texture
            self.targets = shared.targets
        else:
            self.actor = spawn(ue.SceneCapture2D)
            cap = self.actor.get_component_by_class(ue.SceneCaptureComponent2D)
            size = 256 if self.curved else 640
            self.texture = ue.RenderingLibrary.create_render_target2d(
                world, size, size, ue.TextureRenderTargetFormat.RTF_RGBA16F
            )
            self.targets[size] = self.texture
            for key, value in dict(
                capture_every_frame=False,
                capture_on_movement=False,
                always_persist_rendering_state=True,
                capture_source=ue.SceneCaptureSource.SCS_SCENE_COLOR_HDR,
                texture_target=self.texture,
                override_custom_near_clipping_plane=True,
                post_process_settings=main.get_editor_property("post_process_settings"),
            ).items():
                cap.set_editor_property(key, value)
            self.view = cap
        # Reuse the engine's unlit texture material. Only the mirror face is
        # overlaid. Preserve the original frame, handles and movable parts.
        self.layer = ue.RoboCareCapture.stream_layer(self.mesh)
        self.mesh.set_visibility(True)
        self.layer.set_cast_shadow(False)
        self.layer.set_material(0, ue.load_asset("/Engine/EngineMaterials/Widget3DPassThrough_Opaque"))
        self.surface = self.layer.create_dynamic_material_instance(0)
        self.surface.set_texture_parameter_value("SlateUI", self.texture)
        # Calibrated gain for UE's linear scene capture sampled through the
        # unlit pass. The main camera still applies its own tone curve.
        self.surface.set_vector_parameter_value("TintColorAndOpacity", ue.LinearColor(3.8, 3.8, 3.8, 1.0))

    def update(self, main, state, camera, name):
        if state is None:
            if self.layer is not None:
                self.layer.set_visibility(False)
            self.previous = None
            return
        if self.view is None:
            self.open(main)
        tf, center, normal, distance = state
        if self.targets:
            size = mirror_resolution(self.pixels, self.curved, getattr(self, "last_size", None))
            if size not in self.targets:
                self.targets[size] = ue.RenderingLibrary.create_render_target2d(
                    world, size, size, ue.TextureRenderTargetFormat.RTF_RGBA16F
                )
            texture = self.targets[size]
            if self.texture != texture:
                self.texture = texture
                self.surface.set_texture_parameter_value("SlateUI", texture)
                self.previous = None
            # A shared capture can have been used by a different mirror.
            if self.view.get_editor_property("texture_target") != texture:
                self.view.set_editor_property("texture_target", texture)
                self.previous = None
            self.last_size = size
        eye = camera.get_actor_location()
        # Flat glass uses a virtual eye behind the plane. The magnifier
        # approximates its divergent rays from a single centre of projection.
        if self.curved:
            origin = center + normal * 0.45
            forward = reflection(unit(center - eye), normal)
        else:
            origin = eye - normal * (2 * distance)
            forward = normal
        self.actor.set_actor_location_and_rotation(
            origin,
            ue.Rotator(
                pitch=math.degrees(math.asin(max(-1.0, min(1.0, forward.z)))),
                yaw=math.degrees(math.atan2(forward.y, forward.x)),
                roll=0.0,
            ),
            False,
            True,
        )
        right, up = self.actor.get_actor_right_vector(), self.actor.get_actor_up_vector()
        half = self.size * 0.53
        # The capture reads these fields on every draw. Editor notifications
        # recreate the render state when the projection changes and erase
        # indirect light history on every frame of a moving reflection.
        quiet = ue.PropertyAccessChangeNotifyMode.NEVER
        if self.curved:
            self.view.set_editor_property("custom_near_clipping_plane", 1.0, quiet)
            # Fit the reflected cone at the edge of this lens. At close range
            # a fixed field of view samples outside the target and wraps.
            tangent = min(2.0, max(0.28, 0.06 + self.size * 0.55 / distance))
            self.view.set_editor_property("fov_angle", 2 * math.degrees(math.atan(tangent)), quiet)
        else:
            side, top = dot(center - origin, right), dot(center - origin, up)
            # Culling still uses the symmetric frustum. Enclose the offset rectangle.
            bound = max(abs(side), abs(top)) + half * 1.5
            self.view.set_editor_property("fov_angle", 2 * math.degrees(math.atan(bound / distance)), quiet)
            self.view.set_editor_property("custom_near_clipping_plane", distance + 0.7, quiet)
            self.view.set_editor_property("custom_projection_matrix", projection(distance, half, side, top), quiet)
            self.view.set_editor_property("use_custom_projection_matrix", True, quiet)

        vertices, normals, coords = [], [], []
        for point, direction in zip(self.vertices, self.normals):
            pos, n = tf.transform_location(point), unit(tf.transform_direction(direction))
            ray = pos - center
            scale = 0.5 / half
            if self.curved:
                ray = reflection(unit(pos - eye), n) + ray * 0.01
                scale = 0.5 / (tangent * max(0.1, dot(ray, forward)))
            u, v = 0.5 + dot(ray, right) * scale, 0.5 - dot(ray, up) * scale
            coords.append(ue.Vector2D(min(0.999, max(0.001, u)), min(0.999, max(0.001, v))))
            vertices.append(pos + normal * 0.12)
            normals.append(n)
        self.layer.create_mesh_section_linear_color(
            0, vertices, self.indices, normals, coords, [], [], [], [], [], False
        )
        self.layer.set_visibility(False)
        cut = self.previous != name
        if cut:
            self.view.set_editor_property("camera_cut_this_frame", True, quiet)
        self.previous = name
        self.view.capture_scene()
        self.layer.set_visibility(True)
        return cut


# Change the update budget only while a view is uncovering new surfaces.
# Keep reflection resolution, shadow quality and native RGB size unchanged.
_MOTION_LIGHTING = {
    "r.LumenScene.DirectLighting.UpdateFactor": 2,
    "r.LumenScene.Radiosity.UpdateFactor": 4,
    "r.Lumen.ScreenProbeGather.RadianceCache.NumProbesToTraceBudget": 1200,
    "r.LumenScene.SurfaceCache.CardCapturesPerFrame": 1500,
    "r.LumenScene.Radiosity.Temporal.MaxFramesAccumulated": 1,
    "r.Lumen.ScreenProbeGather.Temporal.MaxFramesAccumulated": 2,
}


def hardware_lumen_enabled():
    # UE validates the full Vulkan RT profile at startup. An RTX model name
    # alone is insufficient, e.g. with an incompatible headless driver.
    if not (root / "lumen-rt").exists() or path_samples:
        return False
    try:
        with (root / "console.log").open("rb") as f:
            startup = f.read(2 << 20)
    except OSError:
        return False
    return (
        b"LogRendererCore: Ray tracing is enabled." in startup
        and b"LogRendererCore: Ray tracing shaders are enabled." in startup
    )


class Renderer:
    def __init__(self):
        self.hardware_lumen = hardware_lumen_enabled()
        self.assets = {}
        self.preloaded = {}
        self.chunks = []
        self.views = {}
        self.view = None
        self.opening_mirrors = ()
        self.new_camera()
        self.actors = {}
        self.lights = {}
        self.last = {}
        self.surfaces = {}
        self.layers = {}
        self.fabric_layers = set()
        self.mirrors = {}
        self.offline = False
        self.follow_up = False
        self.primary_view = None
        self.previous_surface = {}
        self.textures = {}
        self.previous_lights = {}
        self.ready = False
        self.warm = 0
        self.motion_budget = {}
        self.settling = {}
        self.lighting_restore = {}
        probe_spacing = 6 if self.hardware_lumen or (root / "shared-gpu").exists() else 4
        for var, value in [
            ("r.Shadow.Virtual.OnePassProjection.MaxLightsPerPixel", 32),
            ("r.AntiAliasingMethod", 2),
            ("r.MaxAnisotropy", 16),
            ("r.Lumen.Reflections.HiResSurface", 1),
            ("r.Lumen.ScreenProbeGather.DownsampleFactor", 8 if path_samples else probe_spacing),
            ("r.Lumen.ScreenProbeGather.TracingOctahedronResolution", 8),
            # Trace at output resolution to keep narrow glossy edges visible.
            ("r.Lumen.Reflections.DownsampleFactor", 1),
            ("r.TemporalAACurrentFrameWeight", 0.32 if path_samples else 0.12),
            ("mi.MemoryResetDelay", 250),
            ("t.MaxFPS", 0),
        ]:
            ue.SystemLibrary.execute_console_command(world, f"{var} {value}")

        if not path_samples:
            # The full apartment exceeds the 32-light one-pass filter limit.
            # Keep the lights and project their shadows separately.
            for var, value in [
                ("r.Shadow.Virtual.OnePassProjection", 0),
                ("r.Tonemapper.Sharpen", 0.14),
                ("r.Shadow.Virtual.SMRT.RayCountLocal", 12),
                ("r.Shadow.Virtual.SMRT.RayCountDirectional", 12),
                ("r.Shadow.Virtual.SMRT.AdaptiveRayCount", 0),
            ]:
                ue.SystemLibrary.execute_console_command(world, f"{var} {value}")
        if self.hardware_lumen:
            # SceneCapture2D opts out by default even with project RT enabled.
            for var, value in [
                ("r.RayTracing.SceneCaptures", 1),
                ("r.Lumen.HardwareRayTracing", 1),
                ("r.Lumen.HardwareRayTracing.LightingMode", 1),
                ("r.ExposureOffset", 1.43),
            ]:
                ue.SystemLibrary.execute_console_command(world, f"{var} {value}")

    def new_camera(self):
        self.camera = spawn(ue.SceneCapture2D)
        self.capture = self.camera.get_component_by_class(ue.SceneCaptureComponent2D)
        for key, value in dict(
            capture_every_frame=False,
            capture_on_movement=False,
            always_persist_rendering_state=True,
            capture_source=ue.SceneCaptureSource.SCS_FINAL_COLOR_LDR,
            post_process_blend_weight=1.0,
        ).items():
            self.capture.set_editor_property(key, value)
        if not ue.RoboCareCapture.set_temporal(self.capture, True):
            raise RuntimeError("TAA unavailable")
        self.resolution = None
        self.exposure = None
        self.rt = None

    def adjust_lighting(self, view, motion):
        # CVars belong to this editor process. Restore the actual scalability
        # values before any other camera renders, including a batched wrist.
        if motion:
            # Software Lumen needs longer to relight newly exposed surfaces.
            # This changes the next requests for this view, never their count.
            self.motion_budget[view] = 6 if self.hardware_lumen else 24
        remaining = self.motion_budget.get(view, 0)
        if remaining:
            self.motion_budget[view] = remaining - 1
            if not self.lighting_restore:
                for key, value in _MOTION_LIGHTING.items():
                    self.lighting_restore[key] = ue.SystemLibrary.get_console_variable_string_value(key)
                    ue.SystemLibrary.execute_console_command(world, f"{key} {value}")
        elif self.lighting_restore:
            for key, value in self.lighting_restore.items():
                ue.SystemLibrary.execute_console_command(world, f"{key} {value}")
            self.lighting_restore.clear()

    def select_camera(self, name):
        if name == self.view:
            return
        if self.view is not None:
            self.views[self.view] = self.camera, self.capture, self.resolution, self.exposure, self.rt
            if name in self.views:
                self.camera, self.capture, self.resolution, self.exposure, self.rt = self.views.pop(name)
            elif len(self.views) < 3:
                self.new_camera()
            else:
                # Reuse the oldest target with a camera cut. Never grow beyond three.
                evicted = next(iter(self.views))
                self.motion_budget.pop(evicted, None)
                self.settling.pop(evicted, None)
                self.camera, self.capture, self.resolution, self.exposure, self.rt = self.views.pop(evicted)
                self.capture.set_editor_property("camera_cut_this_frame", True)
                self.warm = max(self.warm, 60)
        self.view = name

    def colour_target(self, size):
        # Each capture owns its view state. Only the final colour buffer can
        # be reused: SubmitRgb queues its copy before the next view draws.
        for _, _, extent, _, target in self.views.values():
            if extent == size and target is not None:
                return target
        return ue.RenderingLibrary.create_render_target2d(world, *size, ue.TextureRenderTargetFormat.RTF_RGBA8)

    def import_chunk(self, filename):
        # Import meshes as assets only. Creating level actors during import
        # makes each subsequent material build visit the growing scene.
        params = ue.ImportAssetParameters()
        params.set_editor_property("is_automated", True)
        manager = ue.InterchangeManager.get_interchange_manager_scripted()
        pipeline = ue.load_asset("/Interchange/Pipelines/DefaultGLTFAssetsPipeline")
        settings = pipeline.get_editor_property("MeshPipeline")
        collision = settings.get_editor_property("bCollision")
        try:
            settings.set_editor_property("bCollision", False)
            source = manager.create_source_data(str(root / filename))
            items = manager.import_asset("/Game/Online", source, params)
        finally:
            settings.set_editor_property("bCollision", collision)
        if not items:
            raise RuntimeError("Could not import glTF " + filename)
        for asset in items:
            if isinstance(asset, ue.StaticMesh):
                label = asset.get_name()
                if label in self.assets:
                    raise RuntimeError(f"Duplicate Lumen mesh {label}")
                self.assets[label] = asset
        self.chunks.append(filename)
        del items, source
        ue.RoboCareCapture.finish_assets()
        ue.collect_garbage()

    def resident_finish(self, mesh, index, label, part, maps):
        """Set local finishes before the streamed layer inherits its source slot."""
        prefix, _, item = part.partition("_")
        if prefix not in ("p", "mc", "ma"):
            return False
        if item in _WEAVES and hasattr(ue.RoboCareCapture, "fabric_normal"):
            weave, strength = _WEAVES[item]
            if weave not in maps:
                file = root / "weaves" / f"{weave}_normal.png"
                maps[weave] = ue.RoboCareCapture.fabric_normal(str(file)) if file.is_file() else None
            if not maps[weave]:
                return False
            cloth = mesh.create_dynamic_material_instance(index)
            cloth.set_texture_parameter_value("NormalTexture", maps[weave])
            cloth.set_scalar_parameter_value("NormalScale", strength)
            self.fabric_layers.add(label)
            sweater_colour(cloth, part)
            return True
        if item == "eyes":
            eyes = mesh.create_dynamic_material_instance(index)
            eyes.set_scalar_parameter_value("RoughnessFactor", 0.13)
            return True
        if part == "p_skin" and hasattr(ue.RoboCareCapture, "skin_roughness"):
            skin = mesh.create_dynamic_material_instance(index)
            if "skin" not in maps:
                maps["skin"] = ue.RoboCareCapture.skin_roughness()
            skin.set_texture_parameter_value("MetallicRoughnessTexture", maps["skin"])
            skin.set_scalar_parameter_value("RoughnessFactor", 1.0)
            # Warm ceiling lights and the original albedo compound at close range.
            tint = (0.86, 0.92, 1.01) if self.hardware_lumen else (1.03, 1.16, 1.25)
            skin.set_vector_parameter_value("BaseColorFactor", ue.LinearColor(*tint, 1.0))
            return True
        return False

    def setup(self, packet):
        registry = root / "meshes.json"
        alias_file = root / "aliases.json"
        aliases = json.loads(alias_file.read_bytes()) if alias_file.exists() else {}
        if registry.is_file():
            for label, path in json.loads(registry.read_bytes()).items():
                asset = self.preloaded.get(path) or ue.load_asset(path)
                if not asset:
                    raise RuntimeError(f"Missing prepared Unreal mesh {path}")
                self.assets[label] = asset
        else:
            chunks = packet["chunks"]
            if self.chunks != chunks[: len(self.chunks)]:
                raise RuntimeError("Lumen export changed during import")
            for filename in chunks[len(self.chunks) :]:
                self.import_chunk(filename)
            if packet.get("save_assets") and ue.EditorAssetLibrary.save_directory("/Game/Online", False, True):
                publish("meshes.json", {name: asset.get_path_name() for name, asset in self.assets.items()})
        self.preloaded.clear()
        placements = self.assets
        for label, parent in packet.get("instances", {}).items():
            placements[label] = placements[parent]
            if parent in aliases:
                aliases[label] = aliases[parent]
        if placements.keys() != packet["objects"].keys():
            missing = packet["objects"].keys() - placements.keys()
            extra = placements.keys() - packet["objects"].keys()
            raise RuntimeError(
                f"Imported scene mismatch: missing {len(missing)} {sorted(missing)[:5]}, extra {sorted(extra)[:5]}"
            )
        actors = ue.RoboCareCapture.place_meshes(world, list(placements.values()))
        if len(actors) != len(placements):
            raise RuntimeError("Failed to place Lumen meshes")
        # Lumen's low-resolution reflection rays leave dark speckles on
        # the smooth metal finger links. Share one satin finish per source.
        meta = json.loads((root / "lumen-meta.json").read_bytes())
        names = meta["materials"]
        actors_by_id = dict(meta["actors"])
        diffuse = meta.get("diffuse_finishes", {})
        self.backdrop = next((key for key, name in meta["actors"] if name == "backdrop"), None)
        self.lawn = any(name.startswith("shell_ground_") for _, name in meta["actors"])
        # The panorama contains display-referred colour. With the sun on,
        # keep its daylight radiance above that of illuminated indoor walls.
        # Scope this to the backdrop actor, never a shared material name.
        sunny = any(light[1] == "SUN" and light[4] > 0 for light in packet.get("lights", ()))
        regular = set(packet.get("regular_meshes", ()))
        glass = set(packet["translucent"])
        brushed = {}
        finishes = {}
        maps = {}
        for label, actor in zip(placements, actors):
            mesh = actor.get_component_by_class(ue.StaticMeshComponent)
            if label in regular:
                # The static mesh component is already registered. The setter
                # refreshes its render proxy as well as the component flag.
                mesh.set_force_disable_nanite(True)
            elif label in glass or (mesh.get_num_materials() > 1 and layered_sheet(placements[label])):
                mesh.set_editor_property("disallow_nanite", True)
            # A panorama represents radiance outside the house. Receiving
            # or casting sunlight on its shell washes out windows or blocks
            # the sun. The building, trees and blinds still cast shadows.
            if label == self.backdrop:
                mesh.set_cast_shadow(False)
                mesh.set_editor_property("lighting_channels", ue.LightingChannels(False, False, False))
            self.actors[label] = actor
            blades = []
            for i in range(mesh.get_num_materials()):
                mat = mesh.get_material(i)
                if not mat:
                    continue
                name = aliases.get(label, {}).get(mat.get_name(), mat.get_name())
                # RB-Y1's thin wrist bands flicker between Nanite clusters.
                # The original mesh keeps both bands at a fixed precision.
                if names.get(name) == "robot/69,69,69":
                    mesh.set_force_disable_nanite(True)
                material = names.get(name)
                if not path_samples and name not in packet["materials"]:
                    if label in glass and material in ("s04/shell_glass_clear", "shell_glass_clear"):
                        pane = mesh.create_dynamic_material_instance(i)
                        c = pane.get_vector_parameter_value("BaseColorFactor")
                        pane.set_vector_parameter_value("BaseColorFactor", ue.LinearColor(c.r, c.g, c.b, 0.1044))
                        continue
                    part = actors_by_id.get(label, "").rsplit("/", 1)[-1]
                    if label in packet.get("layers", {}) and self.resident_finish(mesh, i, label, part, maps):
                        continue
                    if material == "p_skin_hair":
                        hair = mesh.create_dynamic_material_instance(i)
                        hair.set_scalar_parameter_value("RoughnessFactor", 0.64)
                        hair.set_vector_parameter_value("BaseColorFactor", ue.LinearColor(0.81, 0.83, 0.86, 1.0))
                        continue
                tint = plant_tint(material)
                if tint is not None:
                    plant = mesh.create_dynamic_material_instance(i)
                    plant.set_vector_parameter_value("BaseColorFactor", ue.LinearColor(*tint, 1.0))
                    leaf = material.startswith(("pl_pothos_leaf_", "pl_pothos_yel_"))
                    plant.set_scalar_parameter_value("RoughnessFactor", 0.55 if leaf else 0.66)
                    if leaf and not path_samples and hasattr(ue.RoboCareCapture, "leaf_colour"):
                        if "leaf" not in maps:
                            maps["leaf"] = ue.RoboCareCapture.leaf_colour()
                        plant.set_texture_parameter_value("BaseColorTexture", maps["leaf"])
                        plant.set_vector_parameter_value("BaseColorTexture_OffsetScale", ue.LinearColor(0, 0, 1, 0.5))
                        blades.append(i)
                    continue
                finish = None if path_samples else mirror_finish(names.get(name), placements[label])
                if (
                    not path_samples
                    and name not in packet["materials"]
                    and bingo_finish(mesh, i, mat, actors_by_id.get(label, ""), names.get(name))
                ):
                    continue
                if finish is not None and name not in packet["materials"]:
                    reflector = Mirror.from_section(mesh, i)
                    if reflector is not None:
                        self.mirrors[label] = reflector
                    mirror = mesh.create_dynamic_material_instance(i)
                    mirror.set_scalar_parameter_value("RoughnessFactor", finish[0])
                    mirror.set_scalar_parameter_value("MetallicFactor", finish[1])
                elif names.get(name) in ("island_tree_01_leaves", "island_tree_02_leaves", "tree_small_02_leaves"):
                    leaves = mesh.create_dynamic_material_instance(i)
                    leaves.set_scalar_parameter_value("RoughnessFactor", 0.86)
                    leaves.set_vector_parameter_value("BaseColorFactor", ue.LinearColor(0.36, 0.53, 0.24, 1.0))
                elif (
                    label in glass
                    and name not in packet["materials"]
                    and actors_by_id.get(label, "").endswith(("_feeder_housing", "_aquarium_tank", "_aquarium_lid"))
                    and isinstance(mat, ue.MaterialInstanceConstant)
                    and 0
                    < ue.MaterialEditingLibrary.get_material_instance_vector_parameter_value(mat, "BaseColorFactor").a
                    <= 0.10
                ):
                    # Native libraries deduplicate the tank, hopper and some window glass.
                    # Only instance clear slots of the named fixtures. Preserve opaque caps.
                    pane = mesh.create_dynamic_material_instance(i)
                    c = pane.get_vector_parameter_value("BaseColorFactor")
                    acrylic = actors_by_id[label].endswith("_feeder_housing")
                    tint = (0.54, 0.72, 0.80, 0.27) if acrylic else (c.r, c.g, c.b, 0.12)
                    pane.set_vector_parameter_value("BaseColorFactor", ue.LinearColor(*tint))
                    pane.set_scalar_parameter_value("RoughnessFactor", 0.21 if acrylic else 0.10)
                elif label in ("EntryRim", "EntryBacking"):
                    viewer = mesh.create_dynamic_material_instance(i)
                    rim = label == "EntryRim"
                    rgb = (0.32, 0.33, 0.35) if rim else (0.007, 0.014, 0.022)
                    viewer.set_vector_parameter_value("BaseColorFactor", ue.LinearColor(*rgb, 1.0))
                    viewer.set_scalar_parameter_value("MetallicFactor", 0.78 if rim else 0.0)
                    viewer.set_scalar_parameter_value("RoughnessFactor", 0.32 if rim else 0.12)
                elif actors_by_id.get(label, "").rsplit("/", 1)[-1] in ("mc_sweater", "ma_sweater"):
                    # Keep the original knit map and darker ribbing. Only
                    # these two pale garments lost contrast against skin.
                    cloth = mesh.create_dynamic_material_instance(i)
                    sweater_colour(cloth, actors_by_id[label].rsplit("/", 1)[-1])
                elif label == "WetGarment":
                    # Only the procedural cloth uses this tint. Its parent
                    # fabric has no UV atlas and remains untouched.
                    jersey = mesh.create_dynamic_material_instance(i)
                    jersey.set_vector_parameter_value("BaseColorFactor", ue.LinearColor(0.055, 0.18, 0.36, 1.0))
                    jersey.set_scalar_parameter_value("RoughnessFactor", 0.77)
                elif names.get(name) == "robot/metal":
                    if mat not in brushed:
                        brushed[mat] = mesh.create_dynamic_material_instance(i)
                        brushed[mat].set_scalar_parameter_value("RoughnessFactor", 0.52)
                        brushed[mat].set_scalar_parameter_value("MetallicFactor", 0.80)
                    else:
                        mesh.set_material(i, brushed[mat])
                elif name == "Water":
                    # The two visible sides of a stream stack their opacity.
                    water = mesh.create_dynamic_material_instance(i)
                    rgba = packet.get("liquid_tints", {}).get(label, (0.15, 0.33, 0.45, 0.23))
                    water.set_vector_parameter_value("BaseColorFactor", ue.LinearColor(*rgba))
                elif name in packet["materials"]:
                    instance = mesh.create_dynamic_material_instance(i)
                    # Device packets update RGB only. Keep the imported
                    # opacity of each transparent surface across updates.
                    alpha = 1.0
                    if label in glass:
                        alpha = instance.get_vector_parameter_value("BaseColorFactor").a
                    key = packet.get("surface_keys", {}).get(label, {}).get(name, name)
                    # Opal glass scatters reflections. Do not modify shared
                    # source materials, clear lenses, displays or metal trim.
                    if key in packet.get("opal_lenses", ()) and label not in glass:
                        instance.set_scalar_parameter_value("RoughnessFactor", 0.58)
                        instance.set_scalar_parameter_value("MetallicFactor", 0.0)
                    daylight = sunny and label == self.backdrop
                    self.surfaces.setdefault(key, []).append((instance, alpha, {}, daylight))
                elif (
                    not path_samples
                    and label not in glass
                    and names.get(name)
                    and isinstance(mat, ue.MaterialInstanceConstant)
                ):
                    # Different logical finishes may alias the same native asset.
                    key = (mat, names[name], diffuse.get(name))
                    if key not in finishes:
                        finishes[key] = static_finish(mesh, i, *key)
                    elif finishes[key] is not None:
                        mesh.set_material(i, finishes[key])
            if blades and hasattr(ue.RoboCareCapture, "refine_leaves"):
                if not ue.RoboCareCapture.refine_leaves(mesh, blades):
                    mesh.set_force_disable_nanite(True)
        self.assets.clear()
        ue.RoboCareCapture.finish_assets()
        report = {}
        for name, instances in self.surfaces.items():
            mat = instances[0][0].get_editor_property("parent")
            report[name] = dict(
                textures=[str(k) for k in ue.MaterialEditingLibrary.get_texture_parameter_names(mat)],
                vectors=[str(k) for k in ue.MaterialEditingLibrary.get_vector_parameter_names(mat)],
            )
        publish("parameters.json", report)
        self.ready = True
        self.warm = 60
        publish("imported.json", dict(actors=len(self.actors), sample=next(iter(self.actors))))

    def deform(self, changes):
        if not changes:
            return

        def vector_array(kind, count):
            data = ue.Array.cast(kind, [kind()] * count)
            view = memoryview(data).cast("B")
            if stream.readinto(view) != len(view):
                raise RuntimeError("Incomplete vertex buffer")
            return data

        with (root / f"deform{self.slot}.bin").open("rb") as stream:
            for label, (count, size) in changes.items():
                if not count and label not in self.layers:
                    continue
                if label not in self.layers:
                    actor = self.actors[label]
                    actor.set_actor_hidden_in_game(False)
                    source = actor.get_component_by_class(ue.StaticMeshComponent)
                    self.layers[label] = ue.RoboCareCapture.stream_layer(source)
                layer = self.layers[label]
                if not count:
                    layer.clear_all_mesh_sections()
                    continue
                xyz = vector_array(ue.Vector, count)
                normals = vector_array(ue.Vector, count)
                uv = vector_array(ue.Vector2D, count)
                idx = vector_array(int, size)
                if label in self.fabric_layers:
                    if not ue.RoboCareCapture.update_fabric(layer, xyz, idx, normals, uv):
                        raise RuntimeError(f"Invalid fabric mesh {label}")
                else:
                    layer.create_mesh_section_linear_color(0, xyz, idx, normals, uv, [], [], [], [], [], False)
            if stream.read(1):
                raise RuntimeError("Unexpected vertex data")

    def displays(self, materials):
        for name, values in materials.items():
            if values == self.previous_surface.get(name):
                continue
            base, glow, picture = values
            if picture and picture not in self.textures:
                tex = ue.RenderingLibrary.import_file_as_texture2d(world, str(root / (picture + ".png")))
                if not tex:
                    raise RuntimeError(f"Cannot upload {name}")
                if len(self.textures) >= 64:
                    self.textures.pop(next(iter(self.textures)))
                self.textures[picture] = tex
            for instance, alpha, original, daylight in self.surfaces.get(name, []):
                if picture:
                    for key in ["BaseColorTexture", "EmissiveTexture"]:
                        if key not in original:
                            original[key] = instance.get_texture_parameter_value(key)
                        instance.set_texture_parameter_value(key, self.textures[picture])
                elif original:
                    # Removed display channels must reveal the original face,
                    # even when another copy still shows the replacement.
                    for key, texture in original.items():
                        instance.set_texture_parameter_value(key, texture)
                    original.clear()
                albedo = (0.0, 0.0, 0.0) if daylight else base
                instance.set_vector_parameter_value("BaseColorFactor", ue.LinearColor(*albedo, alpha))
                sky_gain = 4.0 if path_samples else (1.90 if self.hardware_lumen else 4.95)
                emission = [sky_gain * c for c in glow] if daylight else glow
                instance.set_vector_parameter_value("EmissiveFactor", ue.LinearColor(*emission, 1.0))
        self.previous_surface = materials

    def illuminate(self, lights):
        # A single moving lamp or switch can change the entire list packet.
        # JSON decoding gives each packet independent rows. Avoid touching
        # unchanged actors, including the sun, regardless of packet order.
        for row in lights:
            if self.previous_lights.get(row[0]) == row:
                continue
            name, kind, position, rgb, power, size, *shape = row
            # Existing six-field packs have point lights for spots and
            # square area lights. Extended packs specify the source shape.
            params = shape[0] if shape else {}
            spot = kind == "SPOT" and "spot" in params
            if name not in self.lights:
                cls = (
                    ue.SpotLight if spot else dict(SUN=ue.DirectionalLight, AREA=ue.RectLight).get(kind, ue.PointLight)
                )
                actor = spawn(cls)
                light = actor.get_component_by_class(ue.LightComponent)
                light.set_mobility(ue.ComponentMobility.MOVABLE)
                if kind == "SUN":
                    light.set_editor_property("light_source_angle", 1.3 if path_samples else 2.85)
                    light.set_editor_property("contact_shadow_length", 0.012)
                    # Lift diffuse daylight without raising the direct beam
                    # on window frames, bright floors and outdoor surfaces.
                    light.set_editor_property("indirect_lighting_intensity", 1.35 if path_samples else 1.72)
                else:
                    light.set_intensity_units(ue.LightUnits.CANDELAS if spot else ue.LightUnits.LUMENS)
                    light.set_attenuation_radius(335.0)
                    if self.hardware_lumen and kind in ("POINT", "SPOT"):
                        light.set_source_radius(min(4.0, size * 25.0))
                if kind == "AREA":
                    light.set_source_width(max(2.0, size * 88.6))
                    light.set_source_height(max(2.0, params.get("height", size) * 88.6))
                if spot:
                    outer = params["spot"] / 2
                    cosine = math.cos(math.radians(outer))
                    inner = math.acos(cosine + params["blend"] * (1 - cosine))
                    light.set_outer_cone_angle(outer)
                    light.set_inner_cone_angle(math.degrees(inner))
                self.lights[name] = actor, light
            actor, light = self.lights[name]
            transform(actor, position[:6])
            light.set_light_color(ue.LinearColor(*rgb, 1.0), False)
            # Spot power already includes the cone correction in presets.
            # Preserve on-axis intensity as the beam narrows.
            if spot:
                power /= 4 * math.pi
            if not path_samples:
                if kind == "SUN":
                    # Direct daylight is calibrated separately for each GI path.
                    power *= 0.355 if self.hardware_lumen else 0.655
                else:
                    power *= fixture_output(name, self.hardware_lumen, cone=params.get("spot"), width=size)
            light.set_intensity(power * (32 if kind == "SUN" else 10))
            self.previous_lights[name] = row

    def primary_draws(self, packet):
        """One full-resolution draw for a settled view. Count output poses, not UE ticks."""
        # A world update can arrive through a different camera. Preserve
        # the extra samples until each primary view has seen that update.
        if "lights" in packet or "materials" in packet:
            for view in self.settling:
                self.settling[view] = 12
        motion = packet.get("motion", 0)
        if packet.get("wrist"):
            return (1, 2, 3)[motion]
        view = packet.get("view")
        remaining = self.settling.get(view, 6)
        if packet.get("cut") or motion or packet["size"] != self.resolution:
            remaining = max(remaining, 6)
        elif not packet.get("steady"):
            remaining = max(remaining, 2)
        self.settling[view] = max(remaining - 1, 0)
        if motion == 2:
            # Newly visible surfaces relight more slowly on software Lumen.
            # All draws use this pose and the same simulation time.
            return 3 if self.hardware_lumen else 5
        return 2 if remaining else 1

    def update(self, packet):
        opening = not self.ready
        if opening:
            # Only the optional path tracer has a separate accumulation
            # policy. Ordinary Lumen playback uses the live camera response.
            self.offline = bool(path_samples)
            self.primary_view = packet.get("view")
            self.setup(packet)
        large_change = opening
        for name, p in packet["objects"].items():
            if name in self.last and p == self.last[name]:
                continue
            if not large_change:
                prior = self.last.get(name)
                large_change = prior is None or p is None or math.dist(prior[:3], p[:3]) > 4.0
            actor = self.actors[name]
            actor.set_actor_hidden_in_game(p is None)
            if p is not None:
                if name == self.backdrop and self.lawn:
                    # The projected ground and physical lawn are coplanar.
                    # Move only the visual backdrop below the lawn (UE cm).
                    p = list(p)
                    p[2] -= 5.0
                transform(actor, p)
        if large_change:
            for view in self.settling:
                self.settling[view] = max(2, self.settling[view])
        self.last.update(packet["objects"])
        if "lights" in packet:
            self.illuminate(packet["lights"])
        if "materials" in packet:
            self.displays(packet["materials"])
        self.deform(packet.get("layers", {}))
        mounted = packet.get("view")
        if mounted:
            self.select_camera(mounted)
        cap = self.capture
        # UE defaults to 10 cm, clipping grippers inside the D405 working range.
        wrist = packet.get("wrist", False)
        quiet = ue.PropertyAccessChangeNotifyMode.NEVER
        cap.set_editor_property("override_custom_near_clipping_plane", wrist, quiet)
        if wrist:
            cap.set_editor_property("custom_near_clipping_plane", 3.0, quiet)
        motion = packet.get("motion", 0)
        if not path_samples:
            self.warm = max(self.warm, self.primary_draws(packet))
            self.adjust_lighting(mounted, motion)
            if packet.get("cut"):
                cap.set_editor_property("camera_cut_this_frame", True)
                self.warm = max(self.warm, 80 if self.offline else 60)
        transform(self.camera, packet["camera"])
        cap.set_editor_property("fov_angle", packet["hfov"])
        if self.resolution != packet["size"]:
            self.resolution = packet["size"]
            self.rt = self.colour_target(self.resolution)
            cap.set_editor_property("texture_target", self.rt)
            # Each mount has independent exposure and temporal history. Give
            # new wrist views the same settling time as the first (head) view.
            self.warm = max(self.warm, 80 if self.offline else 60)
        # The private project fixes histogram units to linear luminance.
        # Bound the gain to retain dark rooms and make bright transitions
        # settle quickly even on cameras that are only queried occasionally.
        # Stop the histogram from undoing a light switch. Limit the gain
        # in unlit rooms, but still adapt to views aimed at a bright window.
        bounds = (7.6, 17.0) if self.hardware_lumen else (2.1, 15.0)
        if path_samples:
            bounds = (0.45, 8.32)
        if "ev" in packet:
            bounds = (packet["ev"],) * 2
        if bounds != self.exposure:
            pp = cap.get_editor_property("post_process_settings")
            for key in ["dynamic_global_illumination_method", "reflection_method"]:
                pp.set_editor_property("override_" + key, True)
                pp.set_editor_property(key, type(pp.get_editor_property(key)).LUMEN)
            values = dict(
                auto_exposure_min_brightness=bounds[0],
                auto_exposure_max_brightness=bounds[1],
                auto_exposure_speed_up=30.0,
                auto_exposure_speed_down=20.0,
                # Separate metering for the two indirect lighting paths.
                auto_exposure_bias=0.245 if path_samples else (0.765 if self.hardware_lumen else 0.955),
                motion_blur_amount=0.0,
                bloom_intensity=0.05,
                vignette_intensity=0.0,
                lens_flare_intensity=0.0,
                film_toe=0.415 if path_samples else 0.46,
                film_slope=0.802 if path_samples else 0.755,
                film_shoulder=0.20 if path_samples else 0.13,
                # One camera response for all rooms. Preserve the warmth of
                # indoor lamps while reducing the yellow cast on neutrals.
                color_gain=ue.Vector4(0.967, 1.0, 1.065, 1.0),
                color_contrast=ue.Vector4(1.0, 1.0, 1.0, 0.92),
                color_saturation=ue.Vector4(1.0, 1.0, 1.0, 0.83),
            )
            if not path_samples:
                values.update(
                    # Soft daylight balance for wood and cream interiors.
                    # Preserve the warmer practical lamps and task light colours.
                    color_gain=ue.Vector4(0.923, 1.0, 1.145, 1.0),
                    color_contrast=ue.Vector4(1.0, 1.0, 1.0, 0.965),
                    color_saturation=ue.Vector4(1.0, 1.0, 1.0, 1.0),
                    color_gain_highlights=ue.Vector4(1.0, 1.0, 1.0, 0.90),
                    film_white_clip=0.0,
                    color_gamma_shadows=ue.Vector4(1.0, 1.0, 1.0, 1.26 if self.hardware_lumen else 1.24),
                    color_correction_shadows_max=0.12,
                )
            for key, v in values.items():
                pp.set_editor_property("override_" + key, True)
                pp.set_editor_property(key, v)
            cap.set_editor_property("post_process_settings", pp)
            self.exposure = bounds
        if opening and not self.offline:
            self.prime_reflections(cap)
        self.update_mirrors(packet, cap, mounted)

    def prime_reflections(self, cap):
        # Live views are mutually exclusive. Warm a single shared camera
        # and its HDR buffer before the first observation, rather than on
        # the first turn toward a mirror. No auxiliary image is published.
        shared = None
        for mirror in self.mirrors.values():
            if mirror.curved:
                continue
            mirror.open(cap, shared)
            mirror.layer.set_visibility(False)
            if shared is None:
                shared = mirror
                shared.actor.set_actor_location_and_rotation(
                    self.camera.get_actor_location(), self.camera.get_actor_rotation(), False, True
                )
                shared.view.capture_scene()

    def update_mirrors(self, packet, cap, mounted):
        # On-demand groups carry a continuation flag. Streaming cameras
        # render in separate ticks and share the head's auxiliary budget.
        candidates = {}
        first = (
            not packet.get("wrist")
            and not self.follow_up
            and (packet.get("supersample") or mounted == self.primary_view)
        )
        if self.offline or first:
            for label, mirror in self.mirrors.items():
                if self.last.get(label) is None:
                    continue
                state = mirror.visible(self.camera, *self.resolution, packet["hfov"])
                if state is not None:
                    candidates[mirror] = state
        # Unmounted snapshots share a camera. Reserve None for an inactive layer.
        view = mounted or ""
        if not self.offline and len(candidates) > 1:
            # A close magnifier often shares the frame with a flat cabinet.
            # Keep one view of each kind when both have meaningful coverage.
            def priority(mirror):
                return mirror.area * (1.12 if mirror.previous == view else 1.0)

            best = max(candidates, key=priority)
            other = max((m for m in candidates if m.curved != best.curved), key=priority, default=None)
            selected = {best: candidates[best]}
            if other is not None and other.area >= 0.012 * math.prod(self.resolution):
                selected[other] = candidates[other]
            candidates = selected
        # Remove stale overlays before capturing a different mirror with
        # the same live target. Never sample it during its own update.
        for mirror in self.mirrors.values():
            if mirror not in candidates:
                mirror.update(cap, None, self.camera, mounted)
        for mirror, state in candidates.items():
            if packet.get("cut"):
                mirror.previous = None
            if mirror.update(cap, state, self.camera, view):
                # Prime the newly visible section before publishing it. This
                # also covers a change of HDR target during a continuous move.
                self.warm = max(self.warm, 3)
        if not self.offline and self.warm >= 60:
            self.opening_mirrors = tuple(candidates)
        self.follow_up = packet.get("more_views", False)

    def settle_reflections(self):
        # The first reflection can predate material streaming. Refresh it
        # while the main view still has time to integrate the corrected image.
        if not self.opening_mirrors or self.warm not in (16, 12, 8):
            return
        if self.warm == 16:
            ue.RoboCareCapture.finish_assets()
        for mirror in self.opening_mirrors:
            mirror.layer.set_visibility(False)
            try:
                if self.warm == 16:
                    mirror.view.set_editor_property(
                        "camera_cut_this_frame", True, ue.PropertyAccessChangeNotifyMode.NEVER
                    )
                mirror.view.capture_scene()
            finally:
                mirror.layer.set_visibility(True)
        if self.warm == 8:
            self.opening_mirrors = ()


def finish():
    ue.unregister_slate_post_tick_callback(callback)
    ue.RoboCareCapture.release_rgb()
    channel.close()
    ue.EditorPythonScripting.set_keep_python_script_alive(False)


def reply(data):
    channel.sendall(json.dumps(data).encode() + b"\n")


def flush_ready():
    while pending:
        seq, slot, code, start, async_copy = pending[0]
        if code == "pending":
            code = ue.RoboCareCapture.poll_rgb(slot)
            if code == "pending":
                break
        if len(code) != 8:
            raise RuntimeError("Incomplete RGB")
        reply(
            dict(
                seq=seq,
                crc=code,
                path_samples=path_samples,
                hardware_lumen=renderer.hardware_lumen,
                readback_ms=1000 * (time.perf_counter() - start),
                async_copy=async_copy,
            )
        )
        pending.popleft()


def capture_view(*, follow_up):
    if not renderer.warm:
        while b"\n" not in incoming:
            # Socket input wakes immediately. Poll unfinished imports
            # frequently, then let idle editors sleep between requests.
            timeout = 0 if follow_up or pending else (1.0 if renderer.ready else 0.15)
            if not select.select([channel], [], [], timeout)[0]:
                return
            data = channel.recv(262144)
            if not data:
                finish()
                return
            incoming.extend(data)
        end = incoming.index(10)
        packet = json.loads(incoming[:end])
        del incoming[: end + 1]
        renderer.more_views = packet.get("more_views", False)
        renderer.seq = packet["seq"]
        renderer.slot = packet["slot"]
        renderer.probe_depth = packet.get("probe_depth", False)
        renderer.asynchronous = packet["asynchronous"]
        renderer.update(packet)
        if path_samples:
            # A new Motion pose starts a new accumulation, even when
            # only emissive surfaces or a skinned mesh changed.
            # Editing a capture property can re-register it with the archetype
            # show flags. Set the cut before enabling path tracing on this view.
            renderer.capture.set_editor_property("camera_cut_this_frame", True)
            if not ue.RoboCareCapture.enable_path_tracing(renderer.capture, path_samples):
                raise RuntimeError("Unreal could not enable path tracing")
            renderer.warm = path_samples
    renderer.settle_reflections()
    probe = renderer.probe_depth and renderer.warm <= 1
    if probe:
        ue.RoboCareCapture.arm_depth(renderer.capture)
    renderer.capture.capture_scene()
    if path_samples and renderer.warm in (path_samples, 1):
        actual = ue.RoboCareCapture.path_samples(renderer.capture)
        expected = path_samples + 1 - renderer.warm
        if actual != expected:
            raise RuntimeError(f"Unreal path tracer returned {actual} samples, expected {expected}")
    if renderer.warm:
        renderer.warm -= 1
        if renderer.warm:
            return
    start = time.perf_counter()
    code = ue.RoboCareCapture.submit_rgb(renderer.rt, renderer.slot, renderer.asynchronous)
    if probe and not ue.RoboCareCapture.save_depth():
        raise RuntimeError("No scene depth for this RGB view")
    pending.append((renderer.seq, renderer.slot, code, start, code == "pending"))

    # A synchronous copy has published the RGB and its CRC already. Let
    # the host encode it during the next draw. Never bypass an older slot.
    if code != "pending":
        flush_ready()
    return renderer.more_views and not pending


def save_native_group(filename):
    # UE can transiently reject the reopen of a package for its saved hash.
    # Re-save the complete directory, including clean assets. Never publish
    # a group on the strength of a partial save or a dirty-only pass.
    directory = "/Game/Online/" + Path(filename).stem
    for attempt in range(2):
        if (root / "stop").exists():
            raise RuntimeError("Build cancelled")
        publish("building.json", dict(group=filename, phase="saving", attempt=attempt + 1))
        if ue.EditorAssetLibrary.save_directory(directory, False, True):
            return
        if not attempt:
            time.sleep(0.25)
    raise NativeSaveError("Cannot save native meshes: " + filename)


def tick(delta):
    try:
        if (root / "stop").exists() or os.getppid() == 1:
            finish()
            return
        if path_samples and not renderer.ready:
            if not hasattr(ue.RoboCareCapture, "enable_path_tracing"):
                raise RuntimeError("Rebuild RoboCareRenderer to enable offline path tracing")
            if not ue.RoboCareCapture.enable_path_tracing(renderer.capture, path_samples):
                raise RuntimeError(
                    "Unreal path tracing unavailable. Check the Vulkan ray tracing profile, driver and Unreal build. No Lumen fallback."
                )
        if preload:
            # Hints can include unused meshes and omit instances. Wait for
            # the opening packet to register actors so no editor frame can
            # draw a temporary pile of meshes at the origin.
            for _ in range(min(128, len(preload))):
                path = preload.popleft()
                asset = ue.load_asset(path)
                if not asset:
                    raise RuntimeError(f"Missing prepared Unreal mesh {path}")
                renderer.preloaded[path] = asset
            if not preload:
                ue.RoboCareCapture.finish_assets()
            return
        if builds:
            # Authoring only. Import one batch of new objects, save it before
            # actor placement and release references before the next batch.
            filename = builds.popleft()
            publish("building.json", dict(group=filename, phase="importing"))
            renderer.import_chunk("RoboCareRenderer/Content/Inputs/" + filename)
            save_native_group(filename)
            publish(filename + ".json", {name: obj.get_path_name() for name, obj in renderer.assets.items()})
            renderer.assets.clear()
            ue.collect_garbage()
            if not builds:
                publish("built.json", dict(version=ue.SystemLibrary.get_engine_version()))
                finish()
            return
        if transient and not renderer.ready:
            # Stage.write_chunk closes file N before opening N+1. Only import
            # that closed prefix here. The first pose commits the full list.
            i = len(renderer.chunks)
            if (root / f"lumen{i + 1:03d}.glb").is_file():
                renderer.import_chunk(f"lumen{i:03d}.glb")
                return
        flush_ready()
        # Only distinct mounted views of one snapshot may share a tick.
        # Never wait for another camera or advance a settling view twice.
        for index in range(3):
            if not capture_view(follow_up=index > 0):
                break
    except Exception as exc:
        error = dict(error=traceback.format_exc())
        if isinstance(exc, NativeSaveError):
            error["failed_save"] = filename
        publish("error.json", error)
        try:
            reply(error)
        finally:
            finish()


sample_file = root / "path-samples"
path_samples = int(sample_file.read_text()) if sample_file.exists() else 0
preview = root / "preload.json"
preload = deque(json.loads(preview.read_bytes()) if preview.is_file() else [])
builds = deque(sorted(p.name for p in (root / "RoboCareRenderer/Content/Inputs").glob("*.glb")))
transient = (root / "early-import").is_file()
if not hasattr(ue.RoboCareCapture, "place_meshes"):
    reply(
        dict(
            error="Loaded a stale RoboCareRenderer module. Rebuild the bridge and check for another RoboCareRenderer project in the UE tree."
        )
    )
    raise RuntimeError("Incompatible RoboCareRenderer module")

editor = ue.get_editor_subsystem(ue.EditorActorSubsystem)
world = ue.get_editor_subsystem(ue.UnrealEditorSubsystem).get_editor_world()
if not builds and not path_samples:
    # The disposable editor's level viewport otherwise keeps its own Lumen
    # scene, reflection history and render targets alongside the robot rig.
    ue.get_editor_subsystem(ue.EditorUtilitySubsystem).close_tab_by_id("LevelEditorViewport")
renderer = Renderer()
ue.EditorPythonScripting.set_keep_python_script_alive(True)
callback = ue.register_slate_post_tick_callback(tick)
publish("ready.json", dict(engine=ue.SystemLibrary.get_engine_version()))

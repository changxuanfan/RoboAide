"""Authoring regressions for installed body-local GLBs. No editor or simulation required."""

from pathlib import Path

import numpy as np
import pytest

from robocare import paths
from robocare.render.gltf import Chunk
from tools.check_visual_assets import arrays


def _asset(owner):
    path = Path(paths.ASSETS) / "objects" / owner / "mesh.glb"
    if not path.is_file():
        pytest.skip("Requires the installed visual pack")
    return Chunk(path)


def _geometry(owner):
    source = _asset(owner)
    return {m["name"]: [arrays(source, p) for p in m["primitives"]] for m in source.doc["meshes"]}


def _clearance(display, shell, axis):
    """Probe the display interior along its outward normal, including transparent covers."""
    v, n, uv, _ = display
    assert (n[:, axis] > 0.9999).all()
    assert np.ptp(v[:, axis]) < 1.0e-6
    np.testing.assert_allclose(np.ptp(uv, axis=0), 1)
    plane = [i for i in range(3) if i != axis]
    low, high = v[:, plane].min(0), v[:, plane].max(0)
    samples = np.array(np.meshgrid(*np.linspace(low, high, 13)[1:-1].T)).reshape(2, -1)
    outer = np.full(samples.shape[1], -np.inf)
    for vertices, _, _, faces in shell:
        triangles = vertices[faces].astype(float)
        mask = (triangles.min(1)[:, plane] < high) & (triangles.max(1)[:, plane] > low)
        for a, b, c in triangles[mask.all(1)]:
            ab, ac = b - a, c - a
            transform = np.column_stack((ab[plane], ac[plane]))
            if abs(np.linalg.det(transform)) < 1.0e-12:
                continue
            u, w = np.linalg.solve(transform, samples - a[plane, None])
            hit = (u >= -1.0e-6) & (w >= -1.0e-6) & (u + w <= 1.000001)
            depth = a[axis] + ab[axis] * u + ac[axis] * w
            outer[hit] = np.maximum(outer[hit], depth[hit])
    return v[0, axis] - outer


@pytest.mark.parametrize(
    "owner,body,screen,axis",
    [
        ("ac_split_wall", "body", "body~1", 0),
        ("ac_split_wall", "body~3", "body~4", 0),
        ("rice_bin_lever", "body", "body~1", 2),
        ("rice_bin_lever", "body~2", "body~1", 2),
        ("intercom_monitor", "housing", "housing~1", 0),
    ],
)
def test_display_faces_clear_the_housing(owner, body, screen, axis):
    meshes = _geometry(owner)
    # In metres. Sub-millimetre separations can disappear during mesh import.
    # Keep a visible margin while retaining a flush, mounted display.
    gap = _clearance(meshes[screen][0], meshes[body], axis)
    assert 0.0004 < gap.min() <= gap.max() < 0.0015, (gap.min(), gap.max())


@pytest.mark.parametrize(
    "owner,mesh,slot,axis",
    [
        ("mirror_cabinet_round_af2", "door", 1, 0),
        ("microwave_builtin", "housing~2", 0, 2),
        ("oven_builtin", "housing~2", 0, 2),
    ],
)
def test_reflective_panels_have_flat_normals(owner, mesh, slot, axis):
    vertices, normals, _, faces = _geometry(owner)[mesh][slot]
    a, b, c = vertices[faces].astype(float).transpose(1, 0, 2)
    cross = np.cross(b - a, c - a)
    unit = cross / np.linalg.norm(cross, axis=1)[:, None]
    # Only the broad faces must be planar. Keep the curved rim smooth.
    panel = np.abs(unit[:, axis]) > 0.9999
    assert panel.any()
    np.testing.assert_allclose(normals[faces[panel]], np.repeat(unit[panel, None], 3, axis=1), atol=1.0e-5)


@pytest.mark.parametrize("name,start,axis", [("body", 3, 2), ("body~2", 4, 2), ("lid", 2, 1)])
def test_rice_dispenser_labels_clear_the_enamel_and_moulded_ticks(name, start, axis):
    parts = _geometry("rice_bin_lever")[name]
    for slot in range(start, start + (1 if name == "lid" else 3)):
        shell = parts[:slot] + parts[slot + 1 :]
        gap = _clearance(parts[slot], shell, axis)
        assert 0.0004 < gap.min() <= gap.max() < 0.0015, (gap.min(), gap.max())


def test_room_finish_clears_walls_and_openings():
    details = _geometry("room_details")["details"]
    # Bedroom walls in body-local glTF metres. The finish must clear the shell
    # after import, yet stay behind the trim and the mural.
    for index, axis, low, high in [(8, 0, -1.8, 2.0), (9, 2, -2.7, 2.7)]:
        vertices, normals, _, _ = details[index]
        gap = np.where(normals[:, axis] > 0, vertices[:, axis] - low, high - vertices[:, axis])
        assert 0.0006 < gap.min() <= gap.max() < 0.002
    vertices, _, _, faces = details[9]
    # Window, entry door and the paper decoration attached to the entry wall.
    triangles = vertices[faces]
    for sign, left, right, bottom, top in [
        (1, -0.9, 0.9, 0.9, 2.2),
        (-1, 0.6, 1.6, 0.0, 2.1),
        (-1, -0.14, 0.30, 1.56, 2.0),
    ]:
        wall = triangles[(sign * triangles[:, :, 2] > 0).all(1), :, :2]
        assert len(wall)
        overlap = np.minimum(wall.max(1), [right, top]) - np.maximum(wall.min(1), [left, bottom])
        assert not (overlap > 1.0e-5).all(1).any()


def test_insect_screen_transmits_light_without_fading_the_frame():
    window = _asset("window_sliding")
    screen = next(m for m in window.doc["meshes"] if m["name"] == "screen")
    for i, part in enumerate(screen["primitives"]):
        material = window.doc["materials"][part["material"]]
        if i == 2:
            assert material["alphaMode"] == "BLEND"
            assert 0 < material["pbrMetallicRoughness"]["baseColorFactor"][3] < 1
        else:
            assert material.get("alphaMode", "OPAQUE") == "OPAQUE"


@pytest.mark.parametrize(
    "part,slot",
    [
        ("baby_bouncer", 4),
        ("bed_single", 7),
        ("bandana_bib", 0),
        ("bib_sage", 0),
        ("comforter_muslin", 0),
        ("bodysuit_longsleeve_folded", 0),
        ("bench_entry", 2),
        ("tube_toothpaste", 3),
    ],
)
def test_prints_cover_two_texture_axes(part, slot):
    src = _asset(part)
    printed = [p for mesh in src.doc["meshes"] for p in mesh["primitives"] if p["material"] == slot]
    assert printed
    for primitive in printed:
        material = src.doc["materials"][primitive["material"]]
        assert "baseColorTexture" in material["pbrMetallicRoughness"]
        _, _, uv, faces = arrays(src, primitive)
        a, b, c = uv[faces].transpose(1, 0, 2)
        u, v = b - a, c - a
        assert np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]).sum() > 0.01


def test_tank_water_has_its_own_translucent_material():
    src = _asset("aquarium_tank")
    meshes = {m["name"]: m["primitives"] for m in src.doc["meshes"]}
    slot = meshes["tank~1"][0]["material"]
    assert all(p["material"] != slot for p in meshes["tank"])
    material = src.doc["materials"][slot]
    assert material["alphaMode"] == "BLEND"
    red, green, blue, alpha = material["pbrMetallicRoughness"]["baseColorFactor"]
    assert 0 < red < green < blue and 0.12 < alpha < 0.4


@pytest.mark.parametrize(
    "key,value",
    [
        ("baseColorFactor", [1, 1, 1]),
        ("roughnessFactor", float("nan")),
        ("metallicFactor", -1),
        ("emissiveFactor", [0, 0, 1.1]),
        ("alphaMode", "Blend"),
    ],
)
def test_invalid_material_factors(key, value):
    from tools.check_visual_assets import check_material

    pbr = {}
    material = dict(name="sample", pbrMetallicRoughness=pbr)
    check_material(material)
    (material if key in {"alphaMode", "emissiveFactor"} else pbr)[key] = value
    with pytest.raises(ValueError, match=key):
        check_material(material)


def test_clear_glazing_does_not_change_opaque_parts_or_obscured_glass():
    def alphas(owner, mesh):
        src = _asset(owner)
        panes = next(m for m in src.doc["meshes"] if m["name"] == mesh)
        return [
            src.doc["materials"][p["material"]]["pbrMetallicRoughness"]["baseColorFactor"][3]
            for p in panes["primitives"]
        ]

    for owner, mesh in (
        ("window_slider_s02n", "sash_in"),
        ("door_glass_kitchen", "leaf0"),
        ("window_sliding", "sash_out"),
        ("window_casement_s06e", "sash0"),
    ):
        layers = alphas(owner, mesh)
        assert 0 < min(layers) < 0.04 and max(layers) == 1
    assert min(alphas("window_casement_s04w", "sash0")) > 0.04


@pytest.mark.parametrize("turns", range(4))
def test_camera_rotates_raw_pixels_before_the_only_lossy_encoding(turns):
    from PIL import Image

    from robocare.render.presets import agent_jpeg, encode_frame

    pixels = np.random.default_rng(31).integers(0, 256, (25, 33, 3), dtype=np.uint8)
    metadata = dict(turned_quarters=turns)
    frame = encode_frame(Image.fromarray(pixels), metadata)
    assert frame.jpeg == agent_jpeg(Image.fromarray(np.rot90(pixels, turns)))
    assert frame.calibration == metadata


def test_mounted_camera_delivery_profiles():
    import io

    from PIL import Image, JpegImagePlugin

    from robocare.harness.observe import SIZES
    from robocare.render.presets import encode_frame
    from robocare.robots import cameras

    for robot in ("tiago_dual", "g1", "rby1a"):
        head, left, right = cameras.colour_names(robot)
        for name in (head, left, right):
            assert cameras.colour_size(robot, name) == (1280, 720)
            assert cameras.colour_size(robot, name, SIZES["camera_lowres"]) == (320, 180)
        assert {stream[:2] for stream in cameras.depth_table(robot).values()} == {(424, 240)}

    assert cameras.colour_size("stretch3", "d405_rgb") == (854, 480)

    for size, quality in [((1280, 720), 90), ((854, 480), 85), ((320, 180), 85)]:
        reference = io.BytesIO()
        src = Image.new("RGB", size)
        src.save(reference, "JPEG", quality=quality, subsampling=0)
        with Image.open(reference) as expected:
            for rotation in (0, 1):
                jpeg = encode_frame(src, dict(turned_quarters=rotation)).jpeg
                with Image.open(io.BytesIO(jpeg)) as decoded:
                    assert decoded.quantization == expected.quantization
                    assert JpegImagePlugin.get_sampling(decoded) == 0

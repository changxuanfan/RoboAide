"""SPOT lights get their lumens through the cone (roboaide/render/presets.py power_from_lumens(lm, cct, cone, blend)).
Cycles gives a spot of P W the on-axis intensity of a point light of P W and only masks it by the cone, so a spot
converted like a point light would deliver (1 - cos(cone/2)) / 2 x (1 - blend/2) of its lumens: 5-12% for the 60-90° downlights.
Renders a spot 1 m above a large white plane in Cycles (direct light only) and integrates the illuminance on the plane.
Run: PYTHONPATH=. .venv/bin/python tests/unit/render/test_spot_power.py"""
import math
import os
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import bpy

from roboaide.render import presets
from tests.helpers import Check

N, SIZE, H = 160, 8.0, 1.0           # pixels per side, plane edge (m), light height (m)


def render(power, typ, cone=None, blend=0.0):
    """Illuminance (lux, Y-weighted as presets: lux = pi x 683 x Y(diffuse direct)) on the plane under the light."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"; sc.cycles.device = "CPU"; sc.cycles.samples = 64; sc.cycles.max_bounces = 0
    sc.cycles.use_denoising = False
    sc.render.resolution_x = sc.render.resolution_y = N
    bpy.ops.mesh.primitive_plane_add(size=SIZE, location=(0, 0, 0))
    ld = bpy.data.lights.new("l", typ); ld.energy = power; ld.shadow_soft_size = 0.0; ld.color = (1.0, 1.0, 1.0)
    if typ == "SPOT":
        ld.spot_size, ld.spot_blend = math.radians(cone), blend
    lo = bpy.data.objects.new("l", ld); lo.location = (0, 0, H); sc.collection.objects.link(lo)
    cd = bpy.data.cameras.new("c"); cd.type = "ORTHO"; cd.ortho_scale = SIZE
    co = bpy.data.objects.new("c", cd); co.location = (0, 0, 0.5); sc.collection.objects.link(co); sc.camera = co
    w = bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True; w.node_tree.nodes["Background"].inputs[1].default_value = 0.0
    bpy.context.view_layer.use_pass_diffuse_direct = True
    sc.use_nodes = False
    with tempfile.TemporaryDirectory() as td:
        sc.render.filepath = os.path.join(td, "x.png")
        bpy.ops.render.render(write_still=False)
        img = bpy.data.images["Render Result"]
        # read the pass through a multilayer save: the Render Result's pixels are not exposed to Python
        s = sc.render.image_settings
        s.media_type = "MULTI_LAYER_IMAGE"; s.file_format = "OPEN_EXR_MULTILAYER"; s.color_depth = "32"; s.exr_codec = "NONE"
        p = os.path.join(td, "x.exr"); img.save_render(p)
        px = _diffdir(p)
    Y = 0.2126 * px[..., 0] + 0.7152 * px[..., 1] + 0.0722 * px[..., 2]
    return math.pi * presets.LM_PER_W * Y.astype(np.float64)


def _diffdir(path):
    from tests.unit.render._exr import read_exr
    d = read_exr(path)
    key = [k for k in d if k.endswith("Diffuse Direct.R") or k.endswith("DiffDir.R")][0][:-2]
    return np.stack([d[key + ".R"], d[key + ".G"], d[key + ".B"]], -1)


C = Check("spot light power from lumens")
LM, K = 800.0, 4000                   # 4000 K: CCT_RGB white, Y = 1, so lux on the plane = lumens through it / area
pix = (SIZE / N) ** 2
for cone, blend in ((80.0, 0.5), (60.0, 0.4), (presets.SPOT_CONE_DEFAULT, presets.SPOT_BLEND_DEFAULT)):
    pw = presets.power_from_lumens(LM, K, cone=cone, blend=blend)
    E = render(pw, "SPOT", cone, blend)
    flux = float(E.sum() * pix)
    c = N // 2
    on_axis = float(E[c - 2:c + 2, c - 2:c + 2].mean())
    want_axis = pw * presets.LM_PER_W / (4 * math.pi) / H ** 2                  # point-light intensity on the axis
    C.ok(f"cone {cone:.0f}° blend {blend}: the plane receives the lamp's lumens (±2%)", abs(flux / LM - 1) < 0.02, f"{flux:.0f} lm of {LM:.0f}")
    C.ok(f"cone {cone:.0f}° blend {blend}: on-axis illuminance = P x 683 / 4π / h² (±2%)", abs(on_axis / want_axis - 1) < 0.02,
         f"{on_axis:.0f} lx, expected {want_axis:.0f}")
# without the cone, a spot gets point-light power and delivers only its cone's share (the bug this guards)
pw0 = presets.power_from_lumens(LM, K)
E0 = render(pw0, "SPOT", 80.0, 0.5)
f0 = float(E0.sum() * pix)
C.ok("spot without cone: only (1 - cos 40°)/2 x 0.75 = 8.8% of the lumens arrive (why every spot must pass its cone)",
     abs(f0 / LM - presets.spot_flux_fraction(80.0, 0.5)) < 0.005, f"{f0:.0f} lm = {f0 / LM:.3f}")
C.ok("point lights are unchanged (cone None)", presets.power_from_lumens(LM, K) == LM / presets.LM_PER_W)
sys.exit(1 if C.fail else 0)

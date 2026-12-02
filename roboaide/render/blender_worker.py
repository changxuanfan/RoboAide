"""The Blender-side render process (runs on an interpreter that has bpy: render/blender.py, BPY_PYTHON).

Usage: python blender_worker.py <scene directory>
At start it reads static.json / static.npz and builds the scene; then it reads requests (JSON) line by line from standard input,
and for every finished frame prints a line "@@STAT <JSON timings>" and a line "@@DONE <image path>" on standard output.

Requests (each one line of JSON):
  {"frame": pose file, "camera": {...}, "out": image, "res": [width, height], "samples": N,
   "settings": {...}, "state": {"emission:name": value, ...}, "views": [{"camera": {...}, "out": ...}, ...]}
  {"op": "look", "look": {...}}      rebuild only lights, sky and exterior (no process restart when changing the lighting)
  {"op": "exec", "code": "..."}      for debugging: run a piece of Python and send the variable _ back as "@@RESULT <JSON>"
  {"quit": true}
All settings keys and their defaults are in DEFAULTS below; the presets are in roboaide/render/presets.py.
"""
import hashlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path
import numpy as np
import bpy
from mathutils import Euler, Matrix, Vector

T_START = time.time()
STAGES = {}                       # time of each start-up stage (s)
_t_stage = time.time()


def stage(name):
    global _t_stage
    STAGES[name] = round(STAGES.get(name, 0.0) + time.time() - _t_stage, 3)
    _t_stage = time.time()


scene_dir = sys.argv[1]
spec = json.load(open(os.path.join(scene_dir, "static.json")))
arr = np.load(os.path.join(scene_dir, "static.npz"))
look = spec.get("look", {})
SCENE_VERSION = "10"              # increment when the scene-building code changes; stored models become invalid
GLB_VERSION = "9"                 # the same for the per-file glTF libraries (glb_cache_path)
REPOSITORY = str(Path(__file__).resolve().parents[2])
DEFAULT_RENDER_CACHE = Path(REPOSITORY) / "out" / "runtime" / "render-cache"
MACHINE = look.get("machine", {})                   # the machine's settings for rendering, from the scene options (the batch file's machine section);
CACHE_DIR = MACHINE.get("cache_dir") or str(DEFAULT_RENDER_CACHE)      # look["render"] is something else: the picture settings of the preset
# The external models of a scene (S01: 858 of them, the same for every robot and all but one or two for every task) take two and a
# half minutes to load from their files and 45 s to read back from one stored .blend of about 2 GB. So they are stored once: a
# scene opens the stored file that shares most models with it, removes the few it does not have and loads the few that are
# missing. What MuJoCo exports (the robot, plain geoms, the resident's skin) is built anew every time, in about a second. Beyond
# the limit the files used longest ago are removed.
CACHE_GB = float(MACHINE.get("cache_gb", 80))
USE_CACHE = not look.get("no_cache")
ASSETS = look.get("assets", [])


def _file_id(f):
    st = os.stat(f) if os.path.exists(f) else None
    return f"{f}:{st.st_mtime_ns if st else 0}:{st.st_size if st else 0}"


def plan_assets():
    """What every external model gets when the scene is built from nothing, decided without loading anything: plan[i] = dict(key =
    the model it shows (file, collection), states = [(slot, collection)] the state collections put under it, sig = fingerprint of
    both). A collection of a file is given out once: the first model that names it gets it, later models of the same key are copies
    of the first (without state collections), exactly as build_assets does it."""
    plan = [None] * len(ASSETS)
    by_blend = {}
    for i, a in enumerate(ASSETS):
        if a.get("blend"):
            by_blend.setdefault(a["blend"], []).append(i)
        else:
            plan[i] = dict(key=("glb", a["file"]), main=True, states=[])
    for blend, idx in by_blend.items():
        taken, mains = set(), {}
        for i in idx:
            a = ASSETS[i]
            key = (blend, a["collection"])
            if key not in mains:                          # the first of its kind takes the collection, unless an earlier model has it as a state
                mains[key] = a["collection"] not in taken
                taken.add(a["collection"])
            main = mains[key]
            states = []
            for k, st in enumerate(a.get("states", [])):
                for j, cname in enumerate(st["collections"]):
                    if cname not in taken:
                        taken.add(cname)
                        states.append((f"{k}:{j}", cname))
            plan[i] = dict(key=key, main=main, states=states)
    ids = {}
    for q in plan:
        f = q["key"][1] if q["key"][0] == "glb" else q["key"][0]
        if f not in ids:
            ids[f] = _file_id(f)
        q["sig"] = hashlib.sha1(json.dumps([SCENE_VERSION, ids[f], q["key"][0] == "glb" or q["key"][1], q["main"], q["states"]]).encode()).hexdigest()[:20]
    return plan


def glb_cache_path(path):
    """Cache of a single glTF: after one import the objects are saved as a .blend library and read directly next time (the glTF
    importer takes about 0.5 s per file, and S01 has over three hundred)."""
    if not USE_CACHE:
        return None
    st = os.stat(path)
    k = hashlib.sha1(f"{GLB_VERSION}:{path}:{st.st_mtime_ns}:{st.st_size}".encode()).hexdigest()[:20]
    return os.path.join(CACHE_DIR, "glb", k[:2], k + ".blend")


def stored_models(sigs):
    """The stored file that shares most models with this scene: (path, how many of this scene's models it holds), or (None, 0) when
    none holds half of them. Each stored file has a list of its models' fingerprints beside it (.json)."""
    from collections import Counter
    need, best = Counter(sigs), (None, 0)
    if not USE_CACHE or not os.path.isdir(CACHE_DIR):
        return best
    for name in sorted(os.listdir(CACHE_DIR)):
        if not name.endswith(".json"):
            continue
        try:
            side = json.load(open(os.path.join(CACHE_DIR, name)))
        except Exception:
            continue
        blend = os.path.join(CACHE_DIR, name[:-5] + ".blend")
        if side.get("version") != SCENE_VERSION or not os.path.exists(blend):
            continue
        n = sum((need & Counter(side["models"])).values())
        if n > best[1]:
            best = (blend, n)
    return best if best[1] * 2 >= len(sigs) and best[1] else (None, 0)


PLAN = plan_assets()
BASE, N_STORED = stored_models([q["sig"] for q in PLAN])
if BASE:
    try:
        bpy.ops.wm.open_mainfile(filepath=BASE, load_ui=False)
        os.utime(BASE)
    except Exception as e:
        print("reading the stored models failed, building them again:", e)
        BASE, N_STORED = None, 0
if not BASE:
    bpy.ops.wm.read_factory_settings(use_empty=True)
CACHE_HIT = bool(BASE)            # reported in the timings: the models came from a stored file
sc = bpy.context.scene
coll = sc.collection
stage("open")


def lin(c):  # sRGB -> linear
    c = np.clip(np.asarray(c[:3], float), 0, 1)
    return tuple(np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)) + (1.0,)


_mats = {}


def material(name, rgba):
    key = (name, tuple(round(x, 3) for x in rgba))
    if key in _mats:
        return _mats[key]
    mat = bpy.data.materials.new(name or "plain")
    mat.use_nodes = True
    nt = mat.node_tree
    b = nt.nodes["Principled BSDF"]
    col = lin(rgba)
    b.inputs["Base Color"].default_value = col
    n = name.lower()
    rough, metal = 0.5, 0.0
    tex = look.get("textures", {}).get(name)
    if tex:  # scanned material texture, box-projected in object coordinates
        tc = nt.nodes.new("ShaderNodeTexCoord")
        mp = nt.nodes.new("ShaderNodeMapping")
        sc_ = tex.get("scale", 1.0)
        mp.inputs["Scale"].default_value = (sc_, sc_, sc_)
        mp.inputs["Rotation"].default_value = tex.get("rot", (0, 0, 0))
        nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])

        def img(path, colorspace):
            node = nt.nodes.new("ShaderNodeTexImage")
            node.image = bpy.data.images.load(path, check_existing=True)
            node.image.colorspace_settings.name = colorspace
            node.projection = "BOX"
            node.projection_blend = 0.2
            nt.links.new(mp.outputs["Vector"], node.inputs["Vector"])
            return node

        d = img(tex["diff"], "sRGB")
        tint = tex.get("tint")
        if tint:
            mix = nt.nodes.new("ShaderNodeMix")
            mix.data_type = "RGBA"
            mix.blend_type = "MULTIPLY"
            mix.inputs["Factor"].default_value = 1.0
            mix.inputs["B"].default_value = tuple(tint) + (1,)
            nt.links.new(d.outputs["Color"], mix.inputs["A"])
            nt.links.new(mix.outputs["Result"], b.inputs["Base Color"])
        else:
            nt.links.new(d.outputs["Color"], b.inputs["Base Color"])
        nt.links.new(img(tex["rough"], "Non-Color").outputs["Color"], b.inputs["Roughness"])
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nm.inputs["Strength"].default_value = tex.get("normal", 0.6)
        nt.links.new(img(tex["nor"], "Non-Color").outputs["Color"], nm.inputs["Color"])
        nt.links.new(nm.outputs["Normal"], b.inputs["Normal"])
        _mats[key] = mat
        return mat

    def bump(src, strength, dist=0.002):
        bn = nt.nodes.new("ShaderNodeBump")
        bn.inputs["Strength"].default_value = strength
        bn.inputs["Distance"].default_value = dist
        nt.links.new(src, bn.inputs["Height"])
        nt.links.new(bn.outputs["Normal"], b.inputs["Normal"])

    def obj_coords(scale, rot=(0, 0, 0)):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        mp = nt.nodes.new("ShaderNodeMapping")
        mp.inputs["Scale"].default_value = scale
        mp.inputs["Rotation"].default_value = rot
        nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
        return mp.outputs["Vector"]

    if "wood" in n:
        rough = 0.45
        noise = nt.nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = 2.5
        noise.inputs["Detail"].default_value = 10
        noise.inputs["Distortion"].default_value = 1.5
        nt.links.new(obj_coords((1, 1, 14)), noise.inputs["Vector"])
        ramp = nt.nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].position, ramp.color_ramp.elements[1].position = 0.35, 0.7
        ramp.color_ramp.elements[0].color = tuple(c * 0.72 for c in col[:3]) + (1,)
        ramp.color_ramp.elements[1].color = tuple(min(c * 1.12, 1) for c in col[:3]) + (1,)
        nt.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
        nt.links.new(ramp.outputs["Color"], b.inputs["Base Color"])
        bump(noise.outputs["Fac"], 0.08)
    elif "tile" in n:
        rough = 0.22
        br = nt.nodes.new("ShaderNodeTexBrick")
        br.offset = 0.0
        size = 0.15 if "wall" in n else 0.45
        br.inputs["Scale"].default_value = 1.0
        br.inputs["Brick Width"].default_value = size
        br.inputs["Row Height"].default_value = size
        br.inputs["Mortar Size"].default_value = 0.004
        br.inputs["Color1"].default_value = col
        br.inputs["Color2"].default_value = tuple(c * 0.93 for c in col[:3]) + (1,)
        br.inputs["Mortar"].default_value = tuple(c * 0.55 for c in col[:3]) + (1,)
        nt.links.new(obj_coords((1, 1, 1), (math.pi / 2, 0, 0) if "wall" in n else (0, 0, 0)), br.inputs["Vector"])
        nt.links.new(br.outputs["Color"], b.inputs["Base Color"])
        inv = nt.nodes.new("ShaderNodeInvert")
        nt.links.new(br.outputs["Fac"], inv.inputs["Color"])
        bump(inv.outputs["Color"], 0.4, 0.001)
    elif any(k in n for k in ("steel", "metal", "chrome")):
        rough, metal = 0.28, 1.0
    elif "glass_clear" in n:
        rough = 0.02
        b.inputs["Transmission Weight"].default_value = 1.0
        b.inputs["IOR"].default_value = 1.45
    elif "emit" in n:
        b.inputs["Emission Color"].default_value = col
        b.inputs["Emission Strength"].default_value = look.get("emit_strength", 6.0)
    elif "glass" in n:
        rough = 0.06
    elif any(k in n for k in ("ceramic", "enamel", "appliance")):
        rough = 0.18
    elif any(k in n for k in ("wall", "paint", "ceiling")):
        rough = 0.92
    elif any(k in n for k in ("shirt", "pants", "fabric")):
        rough = 0.95
        b.inputs["Sheen Weight"].default_value = 0.4
        noise = nt.nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = 900
        nt.links.new(obj_coords((1, 1, 1)), noise.inputs["Vector"])
        bump(noise.outputs["Fac"], 0.25, 0.0005)
    elif n.endswith("skin"):
        rough = 0.55
        b.inputs["Subsurface Weight"].default_value = 0.06
        b.inputs["Subsurface Radius"].default_value = (0.01, 0.004, 0.002)
    elif "hair" in n:
        rough = 0.75
    elif any(k in n for k in ("shoes", "rubber")):
        rough = 0.7
    elif "counter" in n or "stone" in n:
        rough = 0.25
        noise = nt.nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = 60
        noise.inputs["Detail"].default_value = 6
        nt.links.new(obj_coords((1, 1, 1)), noise.inputs["Vector"])
        ramp = nt.nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].color = tuple(c * 0.85 for c in col[:3]) + (1,)
        ramp.color_ramp.elements[1].color = tuple(min(c * 1.08, 1) for c in col[:3]) + (1,)
        nt.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
        nt.links.new(ramp.outputs["Color"], b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    _mats[key] = mat
    return mat


def make_mesh(name, v, f, smooth):
    me = bpy.data.meshes.new(name)
    me.from_pydata(v.tolist(), [], f.tolist())
    me.update()
    if smooth:
        me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
        me.set_sharp_from_angle(angle=math.radians(40))
    ob = bpy.data.objects.new(name, me)
    coll.objects.link(ob)
    return ob


def set_matrix(ob, p, m, local=None):
    M = Matrix.Identity(4)
    R = np.asarray(m, float).reshape(3, 3)
    for r in range(3):
        for c in range(3):
            M[r][c] = R[r, c]
        M[r][3] = p[r]
    ob.matrix_world = M @ local if local is not None else M


def strip_suffix(name):
    """Remove the .001 suffix Blender adds to data blocks with duplicate names."""
    return re.sub(r"\.\d{3}$", "", name)


def build_geoms():
    for i, o in enumerate(spec["objects"]):
        ob = make_mesh(o["name"], arr[o["v"]], arr[o["f"]], o["smooth"])
        ob["geom_index"] = i
        ob.data.materials.append(material(o["material"], o["rgba"]))
        if "glass_clear" in o["material"].lower():
            ob.visible_shadow = False
        if o.get("soft"):
            md = ob.modifiers.new("bevel", "BEVEL")
            md.width = min(o["soft"], o["min_size"] * 0.85)
            md.segments = 4
            md.limit_method = "ANGLE"
            sub = ob.modifiers.new("subsurf", "SUBSURF")
            sub.levels = sub.render_levels = 1
            ob.data.polygons.foreach_set("use_smooth", [True] * len(ob.data.polygons))
        elif o["bevel"] and o["min_size"] > 0.004:
            md = ob.modifiers.new("bevel", "BEVEL")
            md.width = min(0.003, o["min_size"] * 0.3)
            md.segments = 2
            md.limit_method = "ANGLE"


def skin_material(name, L):
    """Materials of body parts: skin, eyeballs, cloth, hair (hair cards with an alpha channel), glasses."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    b = nt.nodes["Principled BSDF"]
    kind = L.get("kind", "cloth")
    col = None
    if L.get("diffuse"):
        d = nt.nodes.new("ShaderNodeTexImage")
        d.image = bpy.data.images.load(L["diffuse"], check_existing=True)
        col = d.outputs["Color"]
        if "sat" in L or "tint" in L:
            hs = nt.nodes.new("ShaderNodeHueSaturation")
            hs.inputs["Saturation"].default_value = L.get("sat", 1.0)
            hs.inputs["Value"].default_value = L.get("gain", 1.0)
            nt.links.new(col, hs.inputs["Color"])
            mix = nt.nodes.new("ShaderNodeMix")
            mix.data_type, mix.blend_type = "RGBA", "MULTIPLY"
            mix.inputs["Factor"].default_value = 1.0
            mix.inputs["B"].default_value = lin(L.get("tint", (1, 1, 1)))
            nt.links.new(hs.outputs["Color"], mix.inputs["A"])
            col = mix.outputs["Result"]
        nt.links.new(col, b.inputs["Base Color"])
        if kind in ("hair", "glasses", "eye") or L.get("alpha"):
            nt.links.new(d.outputs["Alpha"], b.inputs["Alpha"])
    elif "color" in L:
        b.inputs["Base Color"].default_value = lin(L["color"])
    if L.get("normal"):
        n = nt.nodes.new("ShaderNodeTexImage")
        n.image = bpy.data.images.load(L["normal"], check_existing=True)
        n.image.colorspace_settings.name = "Non-Color"
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nm.inputs["Strength"].default_value = L.get("normal_strength", 1.0)
        nt.links.new(n.outputs["Color"], nm.inputs["Color"])
        nt.links.new(nm.outputs["Normal"], b.inputs["Normal"])
    elif kind == "skin" and col is not None:  # without a normal map, the colour's brightness gives the skin a little relief
        bw = nt.nodes.new("ShaderNodeRGBToBW")
        nt.links.new(col, bw.inputs["Color"])
        bn = nt.nodes.new("ShaderNodeBump")
        bn.inputs["Strength"].default_value = 0.6          # wrinkles painted darker in the texture become furrows in the relief
        bn.inputs["Distance"].default_value = 0.003
        nt.links.new(bw.outputs["Val"], bn.inputs["Height"])
        nt.links.new(bn.outputs["Normal"], b.inputs["Normal"])
    if kind == "skin":
        b.inputs["Roughness"].default_value = 0.62             # old skin is dry, with weak diffuse highlights (0.48 looks waxy)
        b.inputs["Specular IOR Level"].default_value = 0.35
        b.inputs["Subsurface Weight"].default_value = 0.05
        b.inputs["Subsurface Radius"].default_value = (0.012, 0.005, 0.003)
        b.inputs["Subsurface Scale"].default_value = 0.5
        if L.get("head_fx"):                              # skin detail of the resident: pores and fine lines, flush, lips, nails, moisture, subsurface scattering (resident_detail.py)
            import resident_detail
            resident_detail.bl_skin_material(mat, L)
    elif kind == "eye":
        b.inputs["Roughness"].default_value = 0.08
        b.inputs["Coat Weight"].default_value = 1.0
        b.inputs["Coat Roughness"].default_value = 0.02
        if L.get("cornea"):                               # the resident's eyes: transparent cornea shell, moist coat layer, AO at the lids (resident_detail.py)
            import resident_detail
            resident_detail.bl_eye_material(mat, L)
    elif kind == "hair" and L.get("grey") and L.get("diffuse"):
        # grizzled hair: desaturating the brown photo texture and multiplying it by 3.6 makes it uniformly white, like a grey
        # helmet. Instead: the texture's brightness is stretched and mapped between a "dark grey root colour" and a "white hair
        # colour" (the strands keep their light and dark, the grizzle has depth); AO darkens between hair cards (depth in the
        # hair); anisotropic highlights along the strands; the alpha is tightened a little (sparser edges at the hairline and
        # sideburns, no hard transition); the normal map comes from the look parameters.
        dark, light = L["grey"]
        bw = nt.nodes.new("ShaderNodeRGBToBW")
        nt.links.new(d.outputs["Color"], bw.inputs["Color"])
        mr = nt.nodes.new("ShaderNodeMapRange")
        mr.inputs["From Min"].default_value, mr.inputs["From Max"].default_value = L.get("lum", (0.015, 0.09))
        mr.clamp = True
        nt.links.new(bw.outputs["Val"], mr.inputs["Value"])
        mix = nt.nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.inputs["A"].default_value = lin(dark)
        mix.inputs["B"].default_value = lin(light)
        nt.links.new(mr.outputs["Result"], mix.inputs["Factor"])
        ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
        ao.inputs["Distance"].default_value = L.get("ao_dist", 0.015)
        aof = nt.nodes.new("ShaderNodeMapRange")
        aof.inputs["To Min"].default_value = L.get("ao_floor", 0.35)
        nt.links.new(ao.outputs["AO"], aof.inputs["Value"])
        mul = nt.nodes.new("ShaderNodeMix")
        mul.data_type, mul.blend_type = "RGBA", "MULTIPLY"
        mul.inputs["Factor"].default_value = 1.0
        nt.links.new(mix.outputs["Result"], mul.inputs["A"])
        cm = nt.nodes.new("ShaderNodeCombineColor")
        for k in ("Red", "Green", "Blue"):
            nt.links.new(aof.outputs["Result"], cm.inputs[k])
        nt.links.new(cm.outputs["Color"], mul.inputs["B"])
        nt.links.new(mul.outputs["Result"], b.inputs["Base Color"])
        pw = nt.nodes.new("ShaderNodeMath")
        pw.operation = "POWER"
        pw.inputs[1].default_value = L.get("alpha_pow", 1.6)
        nt.links.new(d.outputs["Alpha"], pw.inputs[0])
        nt.links.new(pw.outputs["Value"], b.inputs["Alpha"])
        b.inputs["Roughness"].default_value = L.get("rough", 0.5)
        b.inputs["Specular IOR Level"].default_value = 0.4
        b.inputs["Anisotropic"].default_value = L.get("aniso", 0.6)
        b.inputs["Sheen Weight"].default_value = 0.25
        b.inputs["Sheen Roughness"].default_value = 0.4
    elif kind == "hair":
        b.inputs["Roughness"].default_value = 0.45
        b.inputs["Specular IOR Level"].default_value = 0.3
    elif kind == "glasses":
        b.inputs["Roughness"].default_value = 0.15
    else:
        b.inputs["Roughness"].default_value = L.get("rough", 0.9)
        b.inputs["Sheen Weight"].default_value = L.get("sheen", 0.3)
        if "sheen_rough" in L:
            b.inputs["Sheen Roughness"].default_value = L["sheen_rough"]
        if L.get("rough_map"):        # in-house clothes come with a roughness map: raised yarn slightly shinier, seams rougher
            r = nt.nodes.new("ShaderNodeTexImage")
            r.image = bpy.data.images.load(L["rough_map"], check_existing=True)
            r.image.colorspace_settings.name = "Non-Color"
            nt.links.new(r.outputs["Color"], b.inputs["Roughness"])
    return mat


def build_skins():
    skin_look = look.get("skins", {})
    for i, s in enumerate(spec["skins"]):
        ob = make_mesh(s["name"], np.zeros((s["nvert"], 3), np.float32), arr[s["f"]], True)
        ob["skin_index"] = i
        L = skin_look.get(s["name"])
        if L:
            uv = np.load(L["uv"]).reshape(-1, 2)
            layer = ob.data.uv_layers.new(name="uv")
            layer.data.foreach_set("uv", uv.ravel().tolist())
            ob.data.materials.append(skin_material(s["name"], L))
            if L.get("kind") in ("hair", "glasses"):
                ob.visible_shadow = L.get("kind") != "glasses"
            if L.get("hide_render"):                      # textured-shell hair and eyebrow / lash cards not drawn once strands replace them (still in MuJoCo)
                ob.hide_render = True
            if L.get("head_fx"):                          # the resident's head detail: strands, skin region masks (resident_detail.py)
                import resident_detail
                resident_detail.bl_build(ob, L, i, coll)
        else:
            ob.data.materials.append(material(s["material"], s["rgba"]))


def _clone(objs, holder, src_holder):
    """A second copy of the same asset: objects copied, meshes and materials shared (less memory; meshes without modifiers are
    instances in Cycles)."""
    m = {}
    for o in objs:
        c = o.copy()
        coll.objects.link(c)
        m[o] = c
    for o, c in m.items():
        c.parent = holder if o.parent == src_holder else m.get(o.parent, holder)
    return list(m.values())


def _under(holder_set):
    """{holder: [objects below it]} for the given holders."""
    out = {h: [] for h in holder_set}
    for ob in bpy.data.objects:
        p = ob
        while p.parent is not None:
            p = p.parent
        if p is not ob and p in out:
            out[p].append(ob)
    return out


def build_assets():
    """External models (collections in a .blend, or glTF): look only, following the pose of the matching MuJoCo body.
    Each .blend is opened once; a collection / file placed several times is read once and the rest are copies sharing meshes.
    With a stored file open (BASE), the models it holds are taken over, those this scene does not have are removed, and only the
    missing ones are loaded. Returns (models loaded or copied now, models removed)."""
    assets = ASSETS
    holders = [None] * len(assets)
    first = {}                                  # (file, collection) -> (holder, its own objects): what a further copy is made from
    n_removed = 0
    if BASE:
        stored = {}
        for ob in bpy.data.objects:
            if "asset_sig" in ob:
                stored.setdefault(ob["asset_sig"], []).append(ob)
        for i, q in enumerate(PLAN):
            if stored.get(q["sig"]):
                holders[i] = stored[q["sig"]].pop()
        gone = {h for hs in stored.values() for h in hs}
        if gone:
            for h, objs in _under(gone).items():
                for o in objs + [h]:
                    bpy.data.objects.remove(o, do_unlink=True)
            n_removed = len(gone)
            bpy.data.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)
        kept = _under({h for h in holders if h is not None})
        for i, h in enumerate(holders):
            if h is not None:
                h.name, h["holder_index"] = "asset_" + assets[i]["body"], i
                if PLAN[i]["main"]:
                    first.setdefault(PLAN[i]["key"], (h, [o for o in kept[h] if o.get("asset_own")]))
    todo = [i for i, h in enumerate(holders) if h is None]
    for i in todo:
        h = bpy.data.objects.new("asset_" + assets[i]["body"], None)
        h["holder_index"], h["asset_sig"] = i, PLAN[i]["sig"]
        coll.objects.link(h)
        holders[i] = h
    by_blend = {}
    for i in todo:
        if assets[i].get("blend"):
            by_blend.setdefault(assets[i]["blend"], []).append(i)
    t_b0 = time.time()
    n_glb = [0]

    def attach(i, objs_fn):
        key = PLAN[i]["key"]
        if key in first:
            _clone(first[key][1], holders[i], first[key][0])
            return
        objs = objs_fn()
        for o in objs:
            o["asset_own"] = 1
            if o.parent is None:
                o.parent = holders[i]
        first[key] = (holders[i], objs)

    for blend, idx in by_blend.items():
        want = []
        for i in idx:
            if PLAN[i]["key"] not in first and PLAN[i]["main"]:
                want.append(assets[i]["collection"])
            want.extend(cname for _, cname in PLAN[i]["states"])
        want = list(dict.fromkeys(want))
        cmap = {}
        if want:
            with bpy.data.libraries.load(blend, link=False) as (src, dst):
                have = [n for n in want if n in src.collections]
                dst.collections = list(have)
            cmap = dict(zip(have, dst.collections))
        absent = [n for n in want if n not in cmap]
        if absent:                                  # a part without its look would silently vanish from every picture (a door, a phone)
            raise RuntimeError(f"{blend} has no collection {absent[:6]}; the look file does not belong to this description")

        def take(cname):
            out = []
            for o in cmap.pop(cname).objects if cname in cmap else ():
                coll.objects.link(o)
                out.append(o)
            return out

        for i in idx:
            a = assets[i]
            attach(i, lambda a=a, i=i: take(a["collection"]) if PLAN[i]["main"] else [])
            for slot, cname in PLAN[i]["states"]:                 # multi-state fabric: one collection per state under the same holder, only one shown per frame
                for o in take(cname):
                    o.parent = holders[i]
                    o["state_slot"] = slot
    t_blend, t_glb0 = time.time() - t_b0, time.time()
    for i in todo:
        a = assets[i]
        if a.get("blend"):
            continue

        def imp(a=a):
            lib = glb_cache_path(a["file"])
            if lib and os.path.exists(lib):
                try:
                    with bpy.data.libraries.load(lib, link=False) as (src, dst):
                        dst.objects = list(src.objects)
                    for o in dst.objects:
                        coll.objects.link(o)
                    n_glb[0] += 1
                    return list(dst.objects)
                except Exception as e:
                    print("reading the glTF cache failed, importing again:", e)
            before = set(bpy.data.objects)
            bpy.ops.import_scene.gltf(filepath=a["file"])
            new = [o for o in bpy.data.objects if o not in before]
            if lib:
                try:
                    os.makedirs(os.path.dirname(lib), exist_ok=True)
                    tmp = lib[:-6] + f".tmp{os.getpid()}.blend"
                    bpy.data.libraries.write(tmp, set(new), fake_user=False)
                    os.replace(tmp, lib)
                except Exception as e:
                    print("saving the glTF cache failed:", e)
            return new
        attach(i, imp)
    STAGES["assets_blend"], STAGES["assets_glb"], STAGES["glb_from_cache"] = round(t_blend, 2), round(time.time() - t_glb0, 2), n_glb[0]
    return len(todo), n_removed


def store_models():
    """Save the models as they are now (before anything of this scene's own is built) with the list of their fingerprints, and
    remove what the folder holds beyond its limit or from an earlier version."""
    sigs = sorted(q["sig"] for q in PLAN)
    path = os.path.join(CACHE_DIR, hashlib.sha1(json.dumps([SCENE_VERSION, sigs]).encode()).hexdigest()[:20] + ".blend")
    os.makedirs(CACHE_DIR, exist_ok=True)
    bpy.context.preferences.filepaths.save_version = 0          # no .blend1 backups
    tmp = path[:-6] + f".tmp{os.getpid()}.blend"
    bpy.ops.wm.save_as_mainfile(filepath=tmp, copy=True, compress=False, relative_remap=False)
    os.replace(tmp, path)                                        # write a temporary file, then rename: processes preparing the same scene at once never read half a file
    with open(path[:-6] + f".tmp{os.getpid()}.json", "w") as f:
        json.dump(dict(version=SCENE_VERSION, models=sigs), f)
    os.replace(path[:-6] + f".tmp{os.getpid()}.json", path[:-6] + ".json")
    files = sorted((os.path.join(CACHE_DIR, f) for f in os.listdir(CACHE_DIR) if f.endswith(".blend") and ".tmp" not in f), key=os.path.getmtime, reverse=True)
    total, cap = 0, CACHE_GB * 1e9
    for f in files:
        side = f[:-6] + ".json"
        try:
            current = json.load(open(side)).get("version") == SCENE_VERSION
        except Exception:
            current = False
        total += os.path.getsize(f) if current else 0
        if f != path and (not current or total > cap):
            os.remove(f)
            if os.path.exists(side):
                os.remove(side)


N_LOADED, N_REMOVED = build_assets()
stage("assets")
# stored when loading took long: a scene of a few objects builds in seconds and a stored file would only take space; a stored file
# that needed only a few more models is left as it is
if USE_CACHE and STAGES["assets"] >= 15.0:
    try:
        store_models()
    except Exception as e:
        print("storing the models failed:", e)
    stage("cache_save")
build_geoms()
stage("geoms")
build_skins()
stage("skins")

# ---- after building or reading back: find the objects again by their tags
geoms = [None] * len(spec["objects"])
skins = [None] * len(spec["skins"])
holders = [None] * len(look.get("assets", []))
for ob in bpy.data.objects:
    if "geom_index" in ob:
        geoms[ob["geom_index"]] = ob
    elif "skin_index" in ob:
        skins[ob["skin_index"]] = ob
    elif "holder_index" in ob:
        holders[ob["holder_index"]] = ob
skins = [(ob, s["nvert"]) for ob, s in zip(skins, spec["skins"])]
import resident_detail  # noqa: E402  the resident's head detail: per-frame head registration, expression, strand poses
HEAD_FX = resident_detail.bl_setup(skins, look.get("skins", {}))
h_index = {h: i for i, h in enumerate(holders)}
h_objs = [[] for _ in holders]                 # all objects under each holder
for ob in bpy.data.objects:
    p = ob
    while p.parent is not None:
        p = p.parent
    if p is not ob and p in h_index:
        h_objs[h_index[p]].append(ob)
h_local = []
h_prefix = []                                  # this asset's name prefix in MuJoCo (body name = prefix + body key in the asset)
for a in look.get("assets", []):
    h_local.append(Matrix.Translation(a.get("pos", (0, 0, 0))) @ Euler(a.get("euler", (0, 0, 0))).to_matrix().to_4x4() @ Matrix.Scale(a.get("scale", 1.0), 4))
    key = a.get("part", "")
    h_prefix.append(a["body"][:-len(key)] if key and a["body"].endswith(key) else a["body"] + "_")
body_holder = {a["body"]: i for i, a in enumerate(look.get("assets", []))}
obj_hidden0 = {}                               # parts the asset itself does not render (collision helpers), never shown
for objs in h_objs:
    for o in objs:
        obj_hidden0[o] = bool(o.hide_render)
stage("index")


def force_instancing():
    """Make every mesh an "instance" in Cycles.
    For final renders Cycles uses a static BVH: a mesh used by a single object has its transform baked into the vertices and
    merged into one big BVH of the whole scene, so whenever anything moves or any material changes, the whole tree (S01 has over
    ten million triangles) is rebuilt, 30–60 s measured. Meshes shared by two or more objects get their own BVH that stays
    resident, and moving objects only rebuilds the top level (a few thousand nodes, milliseconds).
    So every mesh with a single user gets a "shadow object" sharing the same mesh, scaled to 1/10000 and placed 500 m below
    ground. The image is unaffected."""
    twins = bpy.data.collections.new("skin_twins")
    sc.collection.children.link(twins)
    # objects with modifiers (bevel, subdivision) recompute their mesh every frame and cannot share it: apply the modifiers to plain meshes first
    skin_obs = {ob for ob in bpy.data.objects if "skin_index" in ob}
    mods = [ob for ob in bpy.data.objects if ob.type == "MESH" and len(ob.modifiers) and ob not in skin_obs]
    if mods:
        try:
            dg = bpy.context.evaluated_depsgraph_get()
            for ob in mods:
                me = bpy.data.meshes.new_from_object(ob.evaluated_get(dg), preserve_all_data_layers=True, depsgraph=dg)
                ob.modifiers.clear()
                ob.data = me
        except Exception as e:
            print("applying modifiers failed (rendering is unaffected; these objects only sync more slowly when they move):", e)
    users = {}
    for ob in bpy.data.objects:
        if ob.type == "MESH":
            users[ob.data] = users.get(ob.data, 0) + 1
    n = 0
    for me, k in users.items():
        if k > 1 or len(me.polygons) == 0:
            continue
        tw = bpy.data.objects.new("skin_twin", me)
        tw.location = (0.0, 0.0, -500.0)
        tw.scale = (1e-4, 1e-4, 1e-4)
        tw.visible_camera = False
        tw.visible_glossy = False
        tw.visible_transmission = False
        twins.objects.link(tw)
        n += 1
    return n


N_TWINS = force_instancing() if look.get("instancing", True) else 0
stage("instancing")


# ====================================================================== material fixes (in the render process only; asset files are not changed)
def principled(mat):
    if mat is None or not mat.use_nodes or mat.node_tree is None:
        return []
    return [n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"]


def _surface_link(mat):
    out = next((n for n in mat.node_tree.nodes if n.type == "OUTPUT_MATERIAL" and n.is_active_output), None)
    if out is None or not out.inputs["Surface"].is_linked:
        return None, None
    return out, out.inputs["Surface"].links[0].from_socket


def fix_glass_shadow(mat):
    """With caustics off, solid glass (bottles, cups, lenses) casts pitch-black shadows.
    Shadow rays treat it as a tinted transparent sheet instead: the shadow's depth and colour come close to reality without
    computing caustics."""
    if mat.get("glass_shadow_set"):
        return False
    bs = [b for b in principled(mat) if b.inputs["Transmission Weight"].is_linked or b.inputs["Transmission Weight"].default_value >= 0.5]
    if not bs:
        return False
    b = bs[0]
    nt = mat.node_tree
    out, src = _surface_link(mat)
    if out is None or src.node != b:
        return False
    lp = nt.nodes.new("ShaderNodeLightPath")
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    col = b.inputs["Base Color"].default_value
    k = 0.88                                    # about 4% reflected at each of the two surfaces, plus a little absorption
    tr.inputs["Color"].default_value = (0.25 + 0.75 * col[0] * k, 0.25 + 0.75 * col[1] * k, 0.25 + 0.75 * col[2] * k, 1)
    if b.inputs["Base Color"].is_linked:
        tr.inputs["Color"].default_value = (k, k, k, 1)
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lp.outputs["Is Shadow Ray"], mix.inputs[0])
    nt.links.new(src, mix.inputs[1])
    nt.links.new(tr.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])
    mat["glass_shadow_set"] = True
    return True


def add_smudge(mat, amount=0.3, scale=18.0, image=None, size=0.3):
    """Fingerprints / dust: a layer of variation on the roughness (amount is the largest roughness increase). For mirrors, screens,
    stainless steel, glossy plastic. With image, that imperfection texture is used (e.g. the Color map of ambientCG's Fingerprints /
    Smear / SurfaceImperfections, CC0), box-projected in object coordinates, size being the edge length (m) of one tile; without
    it, two layers of procedural noise."""
    if mat.get("smudge_set"):
        return False
    done = False
    nt = mat.node_tree
    for b in principled(mat):
        if image and os.path.exists(image):
            tc = nt.nodes.new("ShaderNodeTexCoord")
            mp = nt.nodes.new("ShaderNodeMapping")
            mp.inputs["Scale"].default_value = (1.0 / size,) * 3
            nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
            tex = nt.nodes.new("ShaderNodeTexImage")
            tex.image = bpy.data.images.load(image, check_existing=True)
            tex.image.colorspace_settings.name = "Non-Color"
            tex.projection, tex.projection_blend = "BOX", 0.2
            nt.links.new(mp.outputs["Vector"], tex.inputs["Vector"])
            add = nt.nodes.new("ShaderNodeMath")
            add.operation, add.use_clamp = "MULTIPLY_ADD", True
            nt.links.new(tex.outputs["Color"], add.inputs[0])
            add.inputs[1].default_value = amount
            r = b.inputs["Roughness"]
            if r.is_linked:
                nt.links.new(r.links[0].from_socket, add.inputs[2])
            else:
                add.inputs[2].default_value = r.default_value
            nt.links.new(add.outputs[0], r)
            done = True
            continue
        tc = nt.nodes.new("ShaderNodeTexCoord")
        n1 = nt.nodes.new("ShaderNodeTexNoise")
        n1.inputs["Scale"].default_value = scale
        n1.inputs["Detail"].default_value = 6.0
        n1.inputs["Roughness"].default_value = 0.65
        nt.links.new(tc.outputs["Object"], n1.inputs["Vector"])
        n2 = nt.nodes.new("ShaderNodeTexNoise")              # larger handprint areas
        n2.inputs["Scale"].default_value = scale * 0.22
        n2.inputs["Detail"].default_value = 2.0
        nt.links.new(tc.outputs["Object"], n2.inputs["Vector"])
        mr = nt.nodes.new("ShaderNodeMapRange")
        mr.inputs["From Min"].default_value, mr.inputs["From Max"].default_value = 0.48, 0.72
        nt.links.new(n1.outputs["Fac"], mr.inputs["Value"])
        mr2 = nt.nodes.new("ShaderNodeMapRange")
        mr2.inputs["From Min"].default_value, mr2.inputs["From Max"].default_value = 0.42, 0.62
        nt.links.new(n2.outputs["Fac"], mr2.inputs["Value"])
        mul = nt.nodes.new("ShaderNodeMath")
        mul.operation = "MULTIPLY"
        nt.links.new(mr.outputs[0], mul.inputs[0])
        nt.links.new(mr2.outputs[0], mul.inputs[1])
        add = nt.nodes.new("ShaderNodeMath")
        add.operation = "MULTIPLY_ADD"                       # roughness = noise * amount + original roughness
        add.use_clamp = True
        nt.links.new(mul.outputs[0], add.inputs[0])
        add.inputs[1].default_value = amount
        r = b.inputs["Roughness"]
        if r.is_linked:
            nt.links.new(r.links[0].from_socket, add.inputs[2])
        else:
            add.inputs[2].default_value = r.default_value
        nt.links.new(add.outputs[0], r)
        if "Coat Roughness" in b.inputs and b.inputs["Coat Weight"].default_value > 0 and not b.inputs["Coat Roughness"].is_linked:
            add2 = nt.nodes.new("ShaderNodeMath")
            add2.operation = "MULTIPLY_ADD"
            add2.use_clamp = True
            nt.links.new(mul.outputs[0], add2.inputs[0])
            add2.inputs[1].default_value = amount
            add2.inputs[2].default_value = b.inputs["Coat Roughness"].default_value
            nt.links.new(add2.outputs[0], b.inputs["Coat Roughness"])
        done = True
    mat["smudge_set"] = done
    return done


def make_screen(mat, coat_rough=0.03):
    """Screens: a glass layer (coat) over the glowing picture, so windows and lamps reflect in it; the picture itself has no
    diffuse highlight."""
    for b in principled(mat):
        b.inputs["Coat Weight"].default_value = 1.0
        b.inputs["Coat Roughness"].default_value = coat_rough
        b.inputs["Coat IOR"].default_value = 1.5
        if not b.inputs["Roughness"].is_linked:
            b.inputs["Roughness"].default_value = 0.6
        b.inputs["Specular IOR Level"].default_value = 0.0
        # a switched-off screen is neither pure black nor whitish: the base colour is darkened
        if b.inputs["Base Color"].is_linked and not mat.get("screen_dimmed"):
            nt = mat.node_tree
            src = b.inputs["Base Color"].links[0].from_socket
            mix = nt.nodes.new("ShaderNodeMix")
            mix.data_type, mix.blend_type = "RGBA", "MULTIPLY"
            mix.inputs["Factor"].default_value = 1.0
            mix.inputs["B"].default_value = (0.06, 0.06, 0.065, 1)
            nt.links.new(src, mix.inputs["A"])
            nt.links.new(mix.outputs["Result"], b.inputs["Base Color"])
            mat["screen_dimmed"] = True


def make_mirror(mat, rough=0.0):
    for b in principled(mat):
        b.inputs["Metallic"].default_value = 1.0
        if not b.inputs["Roughness"].is_linked:
            b.inputs["Roughness"].default_value = rough
        if not b.inputs["Base Color"].is_linked:
            b.inputs["Base Color"].default_value = (0.93, 0.95, 0.94, 1)      # silvered mirrors are slightly green


def _match(name, pat):
    import fnmatch
    return fnmatch.fnmatchcase(strip_suffix(name), pat) or fnmatch.fnmatchcase(name, pat)


def scoped_objects(body=None):
    """body is a MuJoCo body name, * wildcards allowed. Without it, all objects."""
    if not body:
        return [o for o in bpy.data.objects if o.type == "MESH"]
    out = []
    for a, objs in zip(look.get("assets", []), h_objs):
        if _match(a["body"], body):
            out.extend(o for o in objs if o.type == "MESH")
    return out


def scoped_materials(body=None, material="*", obj="*", own=False):
    """Find materials. With own=True the materials found become exclusive to these objects (copies sharing a mesh do not affect
    each other)."""
    found, copies = [], {}
    for o in scoped_objects(body):
        if not _match(o.name, obj):
            continue
        for slot in o.material_slots:
            m = slot.material
            if m is None or not _match(m.name, material):
                continue
            # when the material is shared with other objects (directly, or through a shared mesh when an asset is placed several
            # times), a copy is attached to this object itself
            if own and (m.users > 1 or o.data.users > 1) and not m.get("own_copy"):
                key = m.name
                if key not in copies:
                    copies[key] = m.copy()
                    copies[key]["own_copy"] = True
                if slot.link != "OBJECT":
                    slot.link = "OBJECT"
                slot.material = copies[key]
                m = copies[key]
            if m not in found:
                found.append(m)
    return found


def apply_material_fx():
    """Apply fixes from custom properties on materials and from look["material_fx"].
    Asset authors write custom properties on materials in the .blend: smudge=0.3 (fingerprints and dust), screen=1 (screen
    glass layer), mirror=1 (mirror). Scenes can add more with look["material_fx"] = [dict(body=..., material=...,
    smudge=0.3 | screen=True | mirror=True | set={input name: value})]."""
    n = dict(glass=0, smudge=0, screen=0, mirror=0)
    if look.get("glass_shadows", True):
        for m in bpy.data.materials:
            if m.use_nodes and m.node_tree and fix_glass_shadow(m):
                n["glass"] += 1
    for m in bpy.data.materials:
        if not (m.use_nodes and m.node_tree):
            continue
        if m.get("mirror"):
            make_mirror(m); n["mirror"] += 1
        if m.get("screen"):
            make_screen(m); n["screen"] += 1
        if m.get("smudge"):
            n["smudge"] += bool(add_smudge(m, float(m["smudge"])))
    for fx in look.get("material_fx", []):
        for m in scoped_materials(fx.get("body"), fx.get("material", "*"), fx.get("object", "*"), own=fx.get("own", False)):
            if fx.get("mirror"):
                make_mirror(m, fx.get("rough", 0.0)); n["mirror"] += 1
            if fx.get("screen"):
                make_screen(m); n["screen"] += 1
            if fx.get("smudge"):
                n["smudge"] += bool(add_smudge(m, float(fx["smudge"]), fx.get("scale", 18.0), fx.get("smudge_map"), fx.get("smudge_size", 0.3)))
            for k, v in (fx.get("set") or {}).items():
                for b in principled(m):
                    if k in b.inputs and not b.inputs[k].is_linked:
                        b.inputs[k].default_value = v
    return n


# ====================================================================== lights, sky, the view outside the window (can be rebuilt at any time)
LOOK_OBJS = []          # objects built in this section, deleted before a rebuild
LOOK_COLLS = []
light_objs = {}         # light name -> (object, base power)


def _hdri_nodes(nt, image_path, vec_socket, rot_deg, hsv):
    env = nt.nodes.new("ShaderNodeTexEnvironment")
    env.image = bpy.data.images.load(image_path, check_existing=True)
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Rotation"].default_value = (0, 0, math.radians(rot_deg))
    nt.links.new(vec_socket, mp.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], env.inputs["Vector"])
    col = env.outputs["Color"]
    if hsv:                  # overall grading of the exterior (hue, saturation, value), e.g. turning summer green into autumn brown
        hv = nt.nodes.new("ShaderNodeHueSaturation")
        hv.inputs["Hue"].default_value, hv.inputs["Saturation"].default_value, hv.inputs["Value"].default_value = hsv
        nt.links.new(col, hv.inputs["Color"])
        col = hv.outputs["Color"]
    return col


def build_backdrop(bd):
    """The view outside the window: the panorama projected onto a real-size "ground + dome" mesh (the shooting point is outside
    the window), so the ground and nearby things outside show parallax as the camera moves around the room.
    Seen only by camera, glossy and transmission rays; it takes no part in diffuse lighting and does not block the sun: lighting
    still comes from the sky (world) and the sun, which may each use their own image and strength."""
    import bmesh
    P0 = Vector(bd["center"])
    R = float(bd.get("radius", 40.0))
    h = P0.z - float(bd.get("ground_z", 0.0))            # height of the shooting point above the ground outside
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=96, v_segments=64, radius=R)
    for v in bm.verts:
        if v.co.z < -h:                                    # the part below ground is pulled back along the line of sight onto the ground
            v.co *= h / -v.co.z
    me = bpy.data.meshes.new("backdrop")
    bm.to_mesh(me)
    bm.free()
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    ob = bpy.data.objects.new("backdrop", me)
    ob.location = P0
    coll.objects.link(ob)
    mat = bpy.data.materials.new("backdrop")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    sub = nt.nodes.new("ShaderNodeVectorMath")
    sub.operation = "SUBTRACT"
    nt.links.new(geo.outputs["Position"], sub.inputs[0])
    sub.inputs[1].default_value = P0
    col = _hdri_nodes(nt, bd["hdri"], sub.outputs[0], bd.get("rot", 0.0), bd.get("hsv"))
    if bd.get("haze", 0.0) > 0:                            # a light haze in the distance (aerial perspective), which also hides the texture resolution
        ln = nt.nodes.new("ShaderNodeVectorMath")
        ln.operation = "LENGTH"
        nt.links.new(sub.outputs[0], ln.inputs[0])
        mr = nt.nodes.new("ShaderNodeMapRange")
        mr.inputs["From Min"].default_value, mr.inputs["From Max"].default_value = bd.get("haze_near", 6.0), R
        mr.inputs["To Max"].default_value = bd["haze"]
        nt.links.new(ln.outputs["Value"], mr.inputs["Value"])
        mix = nt.nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.inputs["B"].default_value = tuple(bd.get("haze_color", (0.75, 0.80, 0.86))) + (1,)
        nt.links.new(mr.outputs[0], mix.inputs["Factor"])
        nt.links.new(col, mix.inputs["A"])
        col = mix.outputs["Result"]
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Strength"].default_value = bd.get("strength", 1.0)
    nt.links.new(col, em.inputs["Color"])
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(em.outputs[0], out.inputs["Surface"])
    try:
        mat.cycles.emission_sampling = "NONE"              # not sampled as a light source
    except Exception:
        pass
    me.materials.append(mat)
    ob.visible_diffuse = False
    ob.visible_shadow = False
    ob.visible_volume_scatter = False
    ob.visible_glossy = bool(bd.get("glossy", True))
    LOOK_OBJS.append(ob)
    return ob


def build_look(L):
    """Lights, sun, sky, the view outside the window. L is the look dict; a repeated call first deletes what the last one built."""
    for ob in LOOK_OBJS:
        d = ob.data
        bpy.data.objects.remove(ob, do_unlink=True)
        if d is not None and d.users == 0:
            (bpy.data.lights if isinstance(d, bpy.types.Light) else bpy.data.meshes).remove(d)
    LOOK_OBJS.clear()
    for bc in LOOK_COLLS:
        bpy.data.collections.remove(bc)
    LOOK_COLLS.clear()
    light_objs.clear()
    for i, Ld in enumerate(L.get("lights", [])):
        name = Ld.get("name", f"light{i}")
        ld = bpy.data.lights.new(name, Ld.get("type", "AREA"))
        ld.energy = Ld.get("power", 150)
        ld.color = Ld.get("color", (1, 0.95, 0.88))
        if ld.type == "AREA":
            sz = Ld.get("size", (0.6, 0.6))
            if Ld.get("shape") == "DISK":
                ld.shape = "DISK"
                ld.size = sz[0] if isinstance(sz, (list, tuple)) else sz
            else:
                ld.shape = "RECTANGLE"
                ld.size, ld.size_y = sz
            if "spread" in Ld:
                ld.spread = math.radians(Ld["spread"])
            if Ld.get("portal"):                       # sky portal: tells Cycles the sky light enters only through this opening, much less noise indoors
                ld.cycles.is_portal = True
        elif ld.type in ("POINT", "SPOT"):
            ld.shadow_soft_size = Ld.get("radius", 0.03)
            if ld.type == "SPOT":
                ld.spot_size = math.radians(Ld.get("spot", 90))
                ld.spot_blend = Ld.get("blend", 0.4)
        lo = bpy.data.objects.new(name, ld)
        lo.location = Ld["pos"]
        lo.rotation_euler = Vector(Ld.get("dir", (0, 0, -1))).to_track_quat("-Z", "Y").to_euler()
        coll.objects.link(lo)
        if Ld.get("parent") in body_holder:                # follows a body (a picked-up table lamp takes its light along)
            lo.parent = holders[body_holder[Ld["parent"]]]
        elif Ld.get("parent"):
            print(f"light {name}: parent {Ld['parent']} is not in the scene, placed in world coordinates")
        lo.visible_camera = bool(Ld.get("visible", False))
        if not Ld.get("glossy", True):
            lo.visible_glossy = False
        if Ld.get("unblock"):                           # bulb inside a shade: the shade (objects of these bodies) does not block this light, and keeps only a little glow for the eye
            try:
                bc = bpy.data.collections.new(f"unblock_{name}")
                for o in scoped_objects(Ld["unblock"]):
                    if _match(o.name, Ld.get("unblock_object", "*")):
                        bc.objects.link(o)
                for co in bc.collection_objects:
                    co.light_linking.link_state = "EXCLUDE"
                lo.light_linking.blocker_collection = bc
                LOOK_COLLS.append(bc)
            except Exception as e:
                print(f"light {name}: unblock did not take effect: {e}")
        LOOK_OBJS.append(lo)
        light_objs[name] = (lo, ld.energy)
        if "on" in Ld:
            ld.energy *= float(Ld["on"])
    if L.get("sun"):
        sd = L["sun"]
        sl = bpy.data.lights.new("sun", "SUN")
        sl.energy, sl.color, sl.angle = sd.get("strength", 4.0), sd.get("color", (1, 0.95, 0.85)), math.radians(sd.get("angle", 1.0))
        so = bpy.data.objects.new("sun", sl)
        so.rotation_euler = Vector(sd["dir"]).to_track_quat("-Z", "Y").to_euler()
        coll.objects.link(so)
        LOOK_OBJS.append(so)
        light_objs["sun"] = (so, sl.energy)
    world = bpy.data.worlds.new("world")
    world.use_nodes = True
    wn = world.node_tree
    bg = wn.nodes["Background"]
    bg.inputs[0].default_value = tuple(L.get("ambient_color", (0.8, 0.85, 1.0))) + (1,)
    bg.inputs[1].default_value = L.get("ambient", 0.15)
    if L.get("hdri"):  # sky: does the diffuse lighting; without a separate backdrop it is also the view through the window
        tcw = wn.nodes.new("ShaderNodeTexCoord")
        col = _hdri_nodes(wn, L["hdri"], tcw.outputs["Generated"], L.get("hdri_rot", 0), L.get("hdri_hsv"))
        if L.get("hdri_tint"):                                # colour of the skylight (cool early-morning skylight with a warm sun)
            mx = wn.nodes.new("ShaderNodeMix")
            mx.data_type, mx.blend_type = "RGBA", "MULTIPLY"
            mx.inputs["Factor"].default_value = 1.0
            mx.inputs["B"].default_value = tuple(L["hdri_tint"]) + (1,)
            wn.links.new(col, mx.inputs["A"])
            col = mx.outputs["Result"]
        wn.links.new(col, bg.inputs[0])
        s = L.get("hdri_strength", 1.0)
        bg.inputs[1].default_value = s
        # the directly seen exterior (through glass, in reflections) is hdri_view times brighter than the diffuse light it provides:
        # by day the outside should be far brighter than the room, or reflections of the room in the glass are as strong as the view
        kv = float(L.get("hdri_view", 1.0))
        if kv != 1.0:
            lp = wn.nodes.new("ShaderNodeLightPath")
            mm = wn.nodes.new("ShaderNodeMath")
            mm.operation = "MULTIPLY_ADD"          # strength = s * (kv + IsDiffuse * (1 - kv))
            mm.inputs[1].default_value = s * (1.0 - kv)
            mm.inputs[2].default_value = s * kv
            wn.links.new(lp.outputs["Is Diffuse Ray"], mm.inputs[0])
            wn.links.new(mm.outputs[0], bg.inputs[1])
    old = sc.world
    sc.world = world
    if old is not None and old.users == 0:
        bpy.data.worlds.remove(old)
    if L.get("backdrop"):
        build_backdrop(L["backdrop"])
    try:
        sc.cycles.light_sampling_threshold = L.get("light_threshold", 0.01) * 2.0 ** -float(L.get("exposure", 0.0))     # like the clamp: in terms of displayed brightness
    except Exception:
        pass


FX_COUNT = apply_material_fx()
stage("material_fx")
build_look(look)
stage("look")

cam_data = bpy.data.cameras.new("cam")
cam_data.sensor_fit = "VERTICAL"
cam_data.sensor_height = 24.0
cam_data.clip_start, cam_data.clip_end = 0.02, 300
cam = bpy.data.objects.new("cam", cam_data)
coll.objects.link(cam)
sc.camera = cam


# ====================================================================== render settings
DEFAULTS = dict(
    engine="CYCLES",                 # "CYCLES" or "EEVEE"
    samples=None,                    # None: the samples of the request
    adaptive=0.02,                   # noise threshold of adaptive sampling; 0 turns it off
    min_samples=32,
    denoise=True, denoiser="OPENIMAGEDENOISE", denoise_passes="RGB_ALBEDO_NORMAL", prefilter="ACCURATE",
    denoise_quality="HIGH", denoise_gpu=True,
    denoise_mix=1.0,                 # 1 = denoised result only; below 1 part of the undenoised image is mixed back (keeps grain and fine texture)
    max_bounces=8, diffuse_bounces=4, glossy_bounces=4, transmission_bounces=8, volume_bounces=0, transparent_bounces=24,
    clamp_direct=0.0, clamp_indirect=10.0, caustics=False, blur_glossy=1.0, light_tree=True, guiding=False,
    texture_limit="OFF",             # "OFF" / "4096" / "2048" / "1024"...: largest texture edge
    filter_width=1.5,
    view="AgX", look="AgX - Medium High Contrast", exposure=None, gamma=1.0,
    white_balance=None,              # (colour temperature K, tint); None: no white balance
    dof=None,                        # dict(fstop=2.8, focus="auto" | distance (m) | [x, y, z])
    motion_blur=0.0,                 # shutter (fraction of a frame); rigid bodies and camera only, the request must carry the previous frame (see prev in render)
    bloom=0.0,                       # strength of the glow around bright areas (0–1)
    distortion=0.0,                  # lens barrel distortion
    vignette=0.0,                    # vignetting (fraction darkened at the corners)
    grain=0.0,                       # film grain (standard deviation in display space, 0.01–0.03)
    seed=0,
    persistent=True,
    simplify_subdiv=None,            # cap on subdivision levels (None: no cap)
    color_depth="8", file_format="PNG",   # "JPEG" writes JPEG directly (observations for the model: no PNG compression and re-encoding)
    jpeg_quality=90, png_compression=15,
    eevee_samples=32, eevee_raytracing=True, eevee_gi=True,
    auto_exposure=None,              # auto exposure is done in the client (agent_view.AgentView); the render process ignores this key.
    #                                  Reason: reading an image back or changing samples / resolution for a pre-render in the render
    #                                  process makes Cycles resync the scene (3–5 s more per frame); changing only the exposure does not
)
cur = {}                           # settings currently in effect
DEVICE = "?"


def setup_devices():
    sc.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    # OptiX by default (when available): acceleration structures are built on the GPU and only updated when objects move, so a
    # frame with scene changes does not rebuild the BVH on the CPU (saves over 3 s per frame on S01); the image is the same as
    # with CUDA (on average 1 grey level apart, the same as the random difference between two renders). The first use compiles
    # kernels for about 3.5 minutes, cached afterwards. Known weakness: slower than CUDA when rays pass many layers of
    # semi-transparent surfaces (a view right behind a sheer curtain). The scene option render_device (machine.render_device in a
    # batch file) names one of the two to try first.
    global DEVICE
    for kind in ([str(MACHINE["device"]).upper()] if str(MACHINE.get("device", "auto")).lower() in ("optix", "cuda") else []) + ["OPTIX", "CUDA"]:
        try:
            prefs.compute_device_type = kind
            prefs.get_devices()
            if any(d.type == kind for d in prefs.devices):
                break
        except Exception:
            continue
    for d in prefs.devices:
        d.use = d.type == prefs.compute_device_type
    DEVICE = prefs.compute_device_type
    sc.cycles.device = "GPU"


def _try(obj, attr, value):
    """Set an attribute, skipping unchanged values: writing any attribute on the scene makes Cycles resync its resident scene
    data (about ten seconds on S01)."""
    try:
        old = getattr(obj, attr)
        if old == value or (isinstance(value, float) and isinstance(old, float) and abs(old - value) < 1e-9):
            return True
        setattr(obj, attr, value)
        return True
    except Exception as e:
        print(f"setting {attr}={value!r} failed: {e}")
        return False


def _setin(node, name, value):
    """Compositor node parameters are input sockets in some versions and properties in others; try both."""
    if name in node.inputs:
        try:
            node.inputs[name].default_value = value
            return True
        except Exception:
            pass
    attr = name.lower().replace(" ", "_")
    for a in (attr, "glare_" + attr):
        if hasattr(node, a):
            try:
                setattr(node, a, value)
                return True
            except Exception:
                pass
    return False


def build_compositor(s):
    """Compositing: mixing back part of the undenoised image, glow around bright areas, lens distortion. Not built when none is
    needed (one processing step less)."""
    need = s["denoise_mix"] < 1.0 or s["bloom"] > 0 or s["distortion"] != 0
    vl = bpy.context.view_layer
    try:
        vl.cycles.denoising_store_passes = bool(s["denoise_mix"] < 1.0 and s["denoise"])
    except Exception:
        pass
    old = getattr(sc, "compositing_node_group", None)
    if not need:
        if old is not None:
            sc.compositing_node_group = None
            bpy.data.node_groups.remove(old)
        return
    tree = bpy.data.node_groups.new("compositor", "CompositorNodeTree")
    tree.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    rl = tree.nodes.new("CompositorNodeRLayers")
    out = tree.nodes.new("NodeGroupOutput")
    img = rl.outputs["Image"]
    if s["denoise_mix"] < 1.0 and s["denoise"] and "Noisy Image" in rl.outputs:
        mix = tree.nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.inputs["Factor"].default_value = s["denoise_mix"]
        tree.links.new(rl.outputs["Noisy Image"], mix.inputs["A"])
        tree.links.new(img, mix.inputs["B"])
        img = mix.outputs["Result"]
    if s["bloom"] > 0:
        gl = tree.nodes.new("CompositorNodeGlare")
        if not _setin(gl, "Type", "Bloom"):
            _try(gl, "glare_type", "BLOOM")
        _setin(gl, "Quality", "High")
        _setin(gl, "Threshold", 2.5)                 # only truly overexposed areas glow (lamps, highlights outside, metal reflections)
        _setin(gl, "Smoothness", 0.3)
        _setin(gl, "Strength", float(s["bloom"]))
        _setin(gl, "Saturation", 0.8)
        _setin(gl, "Size", 0.45)
        tree.links.new(img, gl.inputs["Image"])
        img = gl.outputs["Image"]
    if s["distortion"] != 0:
        ld = tree.nodes.new("CompositorNodeLensdist")
        _setin(ld, "Distortion", float(s["distortion"]))
        if "Distort" in ld.inputs:
            ld.inputs["Distort"].default_value = float(s["distortion"])
        _setin(ld, "Fit", True)
        tree.links.new(img, ld.inputs["Image"])
        img = ld.outputs["Image"]
    tree.links.new(img, out.inputs[0])
    sc.compositing_node_group = tree
    if old is not None:
        bpy.data.node_groups.remove(old)
    sc.render.use_compositing = True


def apply_settings(req_settings, samples):
    s = dict(DEFAULTS)
    s.update(look.get("render", {}))                 # a scene may bring its own defaults
    s.update(req_settings or {})
    if s["samples"] is None:
        s["samples"] = samples
    if s["exposure"] is None:
        s["exposure"] = look.get("exposure", 0.0)
    if s == cur:
        return s
    c = sc.cycles
    eng = "BLENDER_EEVEE" if s["engine"].upper().startswith("EEVEE") else "CYCLES"
    _try(sc.render, "engine", eng)
    if eng == "CYCLES":
        _try(c, "samples", int(s["samples"]))
        _try(c, "use_adaptive_sampling", s["adaptive"] > 0)
        if s["adaptive"] > 0:
            _try(c, "adaptive_threshold", s["adaptive"])
            _try(c, "adaptive_min_samples", int(min(s["min_samples"], s["samples"])))
        _try(c, "use_denoising", bool(s["denoise"]))
        if s["denoise"]:
            _try(c, "denoiser", s["denoiser"])
            _try(c, "denoising_input_passes", s["denoise_passes"])
            _try(c, "denoising_prefilter", s["prefilter"])
            _try(c, "denoising_quality", s["denoise_quality"])
            _try(c, "denoising_use_gpu", bool(s["denoise_gpu"]))
        for attr, key in (("max_bounces", "max_bounces"), ("diffuse_bounces", "diffuse_bounces"), ("glossy_bounces", "glossy_bounces"),
                          ("transmission_bounces", "transmission_bounces"), ("volume_bounces", "volume_bounces"), ("transparent_max_bounces", "transparent_bounces"),
                          ("blur_glossy", "blur_glossy"), ("filter_width", "filter_width")):
            _try(c, attr, s[key])
        # clamp values are in terms of the linear value before display: with lamps calibrated to real lumens, the night scene is
        # several stops darker in absolute terms than the day and the exposure is raised accordingly; a clamp not tied to the
        # exposure would hardly clamp at all at night. Converted with the scene's base exposure, not the per-image auto exposure
        # (which would trigger a resync)
        ksc = 2.0 ** -float(look.get("exposure", 0.0))
        _try(c, "sample_clamp_direct", float(s["clamp_direct"]) * ksc)
        _try(c, "sample_clamp_indirect", float(s["clamp_indirect"]) * ksc)
        _try(c, "caustics_reflective", bool(s["caustics"]))
        _try(c, "caustics_refractive", bool(s["caustics"]))
        _try(c, "use_light_tree", bool(s["light_tree"]))
        _try(c, "use_guiding", bool(s["guiding"]))
        _try(c, "texture_limit_render", str(s["texture_limit"]))
        _try(c, "seed", int(s["seed"]))
        _try(c, "use_animated_seed", False)
    else:
        ee = sc.eevee
        _try(ee, "taa_render_samples", int(s["eevee_samples"]))
        _try(ee, "use_raytracing", bool(s["eevee_raytracing"]))
        _try(ee, "use_shadows", True)
        _try(ee, "use_fast_gi", bool(s["eevee_gi"]))
        _try(ee, "shadow_ray_count", 2)
        _try(ee, "shadow_step_count", 6)
        try:
            ee.ray_tracing_options.resolution_scale = "1"
            ee.ray_tracing_options.use_denoise = True
        except Exception:
            pass
    _try(sc.render, "use_persistent_data", bool(s["persistent"]))
    _try(sc.render, "use_simplify", s["simplify_subdiv"] is not None)
    if s["simplify_subdiv"] is not None:
        _try(sc.render, "simplify_subdivision_render", int(s["simplify_subdiv"]))
    vs = sc.view_settings
    _try(vs, "view_transform", s["view"])
    if not _try(vs, "look", s["look"] or "None"):
        _try(vs, "look", "None")
    _try(vs, "exposure", s["exposure"])
    _try(vs, "gamma", s["gamma"])
    wb = s["white_balance"]
    if hasattr(vs, "use_white_balance"):
        _try(vs, "use_white_balance", wb is not None)
        if wb is not None:
            _try(vs, "white_balance_temperature", float(wb[0]))
            _try(vs, "white_balance_tint", float(wb[1]))
    _try(sc.render.image_settings, "file_format", s["file_format"])
    if s["file_format"] == "JPEG":
        _try(sc.render.image_settings, "quality", int(s["jpeg_quality"]))
        _try(sc.render.image_settings, "color_mode", "RGB")
    else:
        _try(sc.render.image_settings, "color_mode", "RGBA" if s["file_format"] == "PNG" and sc.render.film_transparent else "RGB")
        _try(sc.render.image_settings, "color_depth", str(s["color_depth"]))
        _try(sc.render.image_settings, "compression", int(s["png_compression"]))
    _try(sc.render, "use_motion_blur", s["motion_blur"] > 0)
    if s["motion_blur"] > 0:
        _try(sc.render, "motion_blur_shutter", s["motion_blur"])
        _try(c, "motion_blur_position", "END")
    if not cur or any(cur.get(k) != s[k] for k in ("denoise_mix", "bloom", "distortion", "denoise")):
        build_compositor(s)
    cur.clear()
    cur.update(s)
    return s


def post_image(path, vignette, grain, seed):
    """Optional last step: vignetting and film grain, in display space. For paper figures; not for observations given to the
    model."""
    img = bpy.data.images.load(path)
    w, h = img.size
    px = np.empty(w * h * 4, np.float32)
    img.pixels.foreach_get(px)
    px = px.reshape(h, w, 4)
    if vignette > 0:
        y, x = np.mgrid[0:h, 0:w].astype(np.float32)
        r2 = ((x - w / 2) ** 2 + (y - h / 2) ** 2) / ((w / 2) ** 2 + (h / 2) ** 2)
        px[..., :3] *= (1.0 - vignette * r2 ** 1.5)[..., None]
    if grain > 0:
        rng = np.random.default_rng(seed)
        g = rng.normal(0.0, 1.0, (h, w)).astype(np.float32)
        g = (g + np.roll(g, 1, 0) * 0.35 + np.roll(g, 1, 1) * 0.35) / 1.2      # grain slightly larger than one pixel
        lum = px[..., :3].mean(-1)
        px[..., :3] += (g * grain * (0.4 + 1.2 * lum * (1.0 - lum) * 2.0))[..., None]   # strongest in the midtones, weak in deep black and blown-out areas
    np.clip(px, 0, 1, out=px)
    img.pixels.foreach_set(px.ravel())
    img.filepath_raw = path
    img.file_format = "PNG"
    img.save()
    bpy.data.images.remove(img)


# ====================================================================== visual state: names -> Blender data blocks
# Target names come from three sources:
#   1. objects or materials in an asset whose names start with vt_: target name = the asset's name prefix in MuJoCo + the name
#      without vt_
#   2. lights in look["lights"] with a name: target name = the light's target (its name when not given)
#   3. the explicit table in look["targets"] (for converted assets whose names cannot be changed)
targets = {}            # target name -> [dict(kind=..., ref=..., **options)]
unresolved = set()
obj_hide = set()        # objects hidden by the visual state
h_hide = np.zeros(len(holders), bool)      # whole assets hidden by the visual state
h_dirty = set()
_images = {}


def _add_target(name, **entry):
    lst = targets.setdefault(name, [])
    if not any(e["kind"] == entry["kind"] and e["ref"] == entry["ref"] for e in lst):       # each data block is registered once
        lst.append(entry)


def build_registry():
    targets.clear()
    for i, objs in enumerate(h_objs):
        pre = h_prefix[i]
        for o in objs:
            if strip_suffix(o.name).startswith("vt_"):
                _add_target(pre + strip_suffix(o.name)[3:], kind="object", ref=o, h=i)
            for slot in o.material_slots:
                m = slot.material
                if m is not None and strip_suffix(m.name).startswith("vt_"):
                    if (m.users > 1 or o.data.users > 1) and not m.get("own_copy"):          # an asset placed several times: each copy gets its own material
                        m = m.copy()
                        m["own_copy"] = True
                        if slot.link != "OBJECT":
                            slot.link = "OBJECT"
                        slot.material = m
                    _add_target(pre + strip_suffix(m.name)[3:], kind="material", ref=m, h=i)
    for i, Ld in enumerate(look.get("lights", [])):
        name = Ld.get("name")
        if name and name in light_objs:
            _add_target(Ld.get("target", name), kind="light", ref=name)
    for name, specs in (look.get("targets") or {}).items():
        for sp in (specs if isinstance(specs, list) else [specs]):
            sp = dict(sp)
            sp.pop("kind_hint", None)
            if "light" in sp:
                _add_target(name, kind="light", ref=sp.pop("light"), **sp)
            elif "alias" in sp:
                _add_target(name, kind="alias", ref=sp["alias"])
            elif "material" in sp:
                ms = scoped_materials(sp.get("body"), sp.pop("material"), sp.get("object", "*"), own=True)
                if not ms:
                    unresolved.add(f"{name} (the material named in the table was not found)")
                for m in ms:
                    _add_target(name, kind="material", ref=m, **sp)
            elif "object" in sp:
                pat = sp.pop("object")
                obs = [(o, i) for i, (a, objs) in enumerate(zip(look.get("assets", []), h_objs)) if not sp.get("body") or _match(a["body"], sp["body"])
                       for o in objs if o.type == "MESH" and _match(o.name, pat)]
                if not obs:
                    unresolved.add(f"{name} (the object named in the table was not found)")
                for o, i in obs:
                    _add_target(name, kind="object", ref=o, h=i, **sp)
            elif "body" in sp and sp.get("whole_body"):       # visibility of a whole body: whole_body=True must be written explicitly
                for bname, i in body_holder.items():
                    if _match(bname, sp["body"]):
                        _add_target(name, kind="holder", ref=i)
            elif "body" in sp:
                # only body, no object/material: most likely the object name is missing. It must not silently mean "the whole
                # body", or a false target would hide the whole thing
                unresolved.add(f"{name} (the target table gives only body={sp['body']} and no object; add whole_body=True to control the whole body)")
    apply_emit_levels()
    for bname, i in body_holder.items():        # visible:<body name> needs no registration
        targets.setdefault(bname, []).append(dict(kind="holder", ref=i))


def apply_emit_levels():
    """look["emit_levels"] = {wildcard of target names: emission strength when lit}: screens and indicator lights calibrated
    together to the luminance of the real things. Overrides the emit written in the target table and in the assets; assets that
    are already lit (emission strength > 0) and not yet touched by the behaviour layer get this value now. Later wildcards win."""
    for pat, v in (look.get("emit_levels") or {}).items():
        for name, ents in targets.items():
            if not _match(name, pat):
                continue
            for e in ents:
                if e["kind"] not in ("material", "object") or e.get("value") in ("color", "input", "rot_x", "rot_y", "rot_z") or e.get("look_only"):
                    continue
                if e["kind"] == "object" and getattr(e["ref"], "type", "") != "MESH":
                    continue
                e["emit"] = float(v)
                mats = [e["ref"]] if e["kind"] == "material" else [s.material for s in e["ref"].material_slots if s.material]
                for m in mats:
                    for n, st, cs in _emit_nodes(m):
                        if not st.is_linked and float(st.default_value) > 0 and "emit_rest" not in m:
                            st.default_value = float(v)


def _emit_nodes(mat):
    out = []
    for n in mat.node_tree.nodes:
        if n.type == "BSDF_PRINCIPLED":
            out.append((n, n.inputs["Emission Strength"], n.inputs["Emission Color"]))
        elif n.type == "EMISSION":
            out.append((n, n.inputs["Strength"], n.inputs["Color"]))
    return out


def _emit_value(mat, st, mask=None, look_only=False):
    """Return a value node whose value is the emission strength (the nodes are wired on the first call).
    mask: only the part between [min, max] along one axis of object coordinates glows.
    look_only: this glow is for the eye only (camera, reflections, through glass) and takes no part in lighting; with "camera"
    not even in reflections (for when the light object itself is visible to glossy rays). A lamp's lighting comes from a light
    object of the same size and shape on the same emitting surface (efficient sampling, little noise); if the shade's glow also
    lit the scene, the lumens would count twice. How: strength x (1 − is diffuse ray), and Cycles does not sample it as a light."""
    nt = mat.node_tree
    val = nt.nodes.get("emit_value")
    if val is not None:
        return val
    if mask:
        val = _emit_mask(mat, st, mask)
    else:
        val = nt.nodes.new("ShaderNodeValue")
        val.name = "emit_value"
        val.outputs[0].default_value = float(st.default_value)
        nt.links.new(val.outputs[0], st)
    if look_only:
        src = st.links[0].from_socket
        lp = nt.nodes.new("ShaderNodeLightPath")
        inv = nt.nodes.new("ShaderNodeMath")
        inv.operation = "SUBTRACT"
        inv.inputs[0].default_value = 1.0
        nt.links.new(lp.outputs["Is Diffuse Ray"], inv.inputs[1])
        # the light object itself is visible to glossy rays (it gives the highlights in mirrors and on the floor): the shade gives
        # none to glossy rays either
        if look_only == "camera":
            inv2 = nt.nodes.new("ShaderNodeMath")
            inv2.operation = "SUBTRACT"
            inv2.use_clamp = True
            nt.links.new(inv.outputs[0], inv2.inputs[0])
            nt.links.new(lp.outputs["Is Glossy Ray"], inv2.inputs[1])
            inv = inv2
        mul = nt.nodes.new("ShaderNodeMath")
        mul.operation = "MULTIPLY"
        nt.links.new(src, mul.inputs[0])
        nt.links.new(inv.outputs[0], mul.inputs[1])
        nt.links.new(mul.outputs[0], st)
        try:
            mat.cycles.emission_sampling = "NONE"
        except Exception:
            pass
    return val


def _emit_mask(mat, strength_socket, mask):
    """Return a value node whose value sets the emission strength; actual strength = this value x the mask."""
    nt = mat.node_tree
    val = nt.nodes.get("emit_value")
    if val is None:
        val = nt.nodes.new("ShaderNodeValue")
        val.name = "emit_value"
        tc = nt.nodes.new("ShaderNodeTexCoord")
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        nt.links.new(tc.outputs["Object"], sep.inputs[0])
        mr = nt.nodes.new("ShaderNodeMapRange")
        lo, hi = float(mask.get("min", -1e9)), float(mask.get("max", 1e9))
        soft = float(mask.get("soft", 0.01))
        mr.inputs["From Min"].default_value, mr.inputs["From Max"].default_value = lo - soft, lo + soft
        nt.links.new(sep.outputs["XYZ".index(mask.get("axis", "z").upper())], mr.inputs["Value"])
        mr2 = nt.nodes.new("ShaderNodeMapRange")
        mr2.inputs["From Min"].default_value, mr2.inputs["From Max"].default_value = hi - soft, hi + soft
        mr2.inputs["To Min"].default_value, mr2.inputs["To Max"].default_value = 1.0, 0.0
        nt.links.new(sep.outputs["XYZ".index(mask.get("axis", "z").upper())], mr2.inputs["Value"])
        mul = nt.nodes.new("ShaderNodeMath")
        mul.operation = "MULTIPLY"
        nt.links.new(mr.outputs[0], mul.inputs[0])
        nt.links.new(mr2.outputs[0], mul.inputs[1])
        mul2 = nt.nodes.new("ShaderNodeMath")
        mul2.operation = "MULTIPLY"
        nt.links.new(mul.outputs[0], mul2.inputs[0])
        nt.links.new(val.outputs[0], mul2.inputs[1])
        nt.links.new(mul2.outputs[0], strength_socket)
    return val


def _new_image_node(mat, obj, e):
    """The material has no image node (a plain-coloured display window): lay an image along the two largest directions of the
    object's bounding box and connect it to the emission. When the orientation is wrong, write flip_u / flip_v / swap_uv in the
    target table."""
    nt = mat.node_tree
    em = _emit_nodes(mat)
    if not em or obj is None:
        return None
    n, st, colsock = em[0]
    dims = list(obj.dimensions)
    order = sorted(range(3), key=lambda i: -dims[i])[:2]
    u, v = sorted(order)
    if e.get("swap_uv"):
        u, v = v, u
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Generated"], sep.inputs[0])
    comb = nt.nodes.new("ShaderNodeCombineXYZ")
    for k, (ax, flip) in enumerate(((u, e.get("flip_u")), (v, e.get("flip_v")))):
        src = sep.outputs[ax]
        if flip:
            inv = nt.nodes.new("ShaderNodeMath")
            inv.operation = "SUBTRACT"
            inv.inputs[0].default_value = 1.0
            nt.links.new(src, inv.inputs[1])
            src = inv.outputs[0]
        nt.links.new(src, comb.inputs[k])
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.name = "vt_image"
    tex.extension = "EXTEND"
    tex.image = _black()
    nt.links.new(comb.outputs[0], tex.inputs["Vector"])
    nt.links.new(tex.outputs["Color"], colsock)
    if n.type == "BSDF_PRINCIPLED" and not n.inputs["Base Color"].is_linked:
        n.inputs["Base Color"].default_value = (0.02, 0.02, 0.02, 1)
    if not e.get("emit"):
        e["emit"] = 1.0
    return tex


def _image_node(mat, e):
    nt = mat.node_tree
    for n in nt.nodes:
        if n.type == "TEX_IMAGE" and (n.name.startswith("vt_image") or n.label.startswith("vt_image")):
            return n
    for n, st, colsock in _emit_nodes(mat):
        for sock in (colsock, n.inputs.get("Base Color")):
            node = sock.links[0].from_node if sock is not None and sock.is_linked else None
            hops = 0
            while node is not None and node.type != "TEX_IMAGE" and hops < 4:      # walk back past colour adjustment nodes in between
                nxt = next((i.links[0].from_node for i in node.inputs if i.is_linked), None)
                node, hops = nxt, hops + 1
            if node is not None and node.type == "TEX_IMAGE":
                return node
    return None


def _black():
    if "black_screen" not in bpy.data.images:
        im = bpy.data.images.new("black_screen", 4, 4)
        im.pixels.foreach_set([0.0, 0.0, 0.0, 1.0] * 16)
    return bpy.data.images["black_screen"]


def text_image(text, size=(256, 96), fg=(0.05, 0.07, 0.05, 1), bg=(0.62, 0.68, 0.60, 1), font=None, px=None, align="center", ghost=None, ghost_fg=None):
    """Draw text as a small image (a reading on a screen), into an in-memory image with Blender's own blf, without PIL.
    Seven-segment screens: font is DSEG7/DSEG14, ghost_fg the colour of the "unlit segments" ghost, ghost the ghost string (for
    screens with a fixed number of digits write it in full, e.g. "88:88"); with ghost_fg but no ghost it is generated from the
    text (letters and digits become 8, punctuation stays). px is either pixels or a number between 0 and 1 (fraction of the
    screen height)."""
    import blf
    import imbuf
    if ghost_fg is not None and ghost in (None, True):
        ghost = "\n".join(re.sub(r"[0-9A-Za-z]", "8", l) for l in str(text).split("\n"))
    if ghost_fg is None and ghost:
        ghost_fg = tuple(0.93 * c for c in bg[:3]) + (1,)           # no colour given: the background 7% darker (reflective LCD)
    if px is not None and 0 < px <= 1:
        px = int(size[1] * px)
    key = hashlib.sha1(json.dumps([text, size, fg, bg, font, px, align, ghost, ghost_fg], default=str).encode()).hexdigest()[:16]
    path = os.path.join(scene_dir, f"text_{key}.png")
    if not os.path.exists(path):
        w, h = int(size[0]), int(size[1])
        ib = imbuf.new((w, h))
        fid = 0
        if font and os.path.exists(font):
            fid = blf.load(font)
        lines = str(text).split("\n")
        auto = px is None
        px = px or int(h * 0.62 / len(lines))
        with blf.bind_imbuf(fid, ib, display_name="sRGB"):
            blf.size(fid, px)
            glines = str(ghost).split("\n") if ghost else []
            if auto:                                       # automatic size: set by height first, shrunk to within 90% of the width when too wide
                widest = max(blf.dimensions(fid, l)[0] for l in lines + glines)
                if widest > 0.9 * w:
                    px = max(6, int(px * 0.9 * w / widest))
                    blf.size(fid, px)
            for col, ls in ((ghost_fg, glines), (fg, lines)):     # the ghost first, then the reading at the same place
                if not ls:
                    continue
                blf.color(fid, *(tuple(col[:3]) + (1.0,)))
                for k, l in enumerate(ls):
                    tw, th = blf.dimensions(fid, l)
                    x = (w - tw) / 2 if align == "center" else (w - tw - px * 0.3 if align == "right" else px * 0.3)
                    y = h / 2 + (len(ls) / 2 - k - 1) * px * 1.15 + px * 0.2
                    blf.position(fid, x, y, 0)
                    blf.draw_buffer(fid, l)
        tmp = path + ".raw.png"
        imbuf.write(ib, filepath=tmp)
        im = bpy.data.images.load(tmp)                     # the text image has a transparent background: composite onto the background colour before saving
        a = np.empty(w * h * 4, np.float32)
        im.pixels.foreach_get(a)
        a = a.reshape(h, w, 4)
        al = a[..., 3:4]
        outp = np.concatenate([a[..., :3] * al + np.asarray(bg[:3], np.float32) * (1 - al), np.ones((h, w, 1), np.float32)], -1)
        im.pixels.foreach_set(outp.ravel())
        im.filepath_raw = path
        im.file_format = "PNG"
        im.save()
        bpy.data.images.remove(im)
        os.remove(tmp)
    return path


def _load_image(path):
    if path not in _images:
        _images[path] = bpy.data.images.load(path, check_existing=True)
    return _images[path]


def _resolve_image(key, e, node, mat=None):
    tabs = [e.get("images") or {}, look.get("images") or {}]
    for t in tabs:
        if key in t:
            return t[key]
    if os.path.isabs(key) and os.path.exists(key):
        return key
    if "/" in key and os.path.exists(os.path.join(REPOSITORY, key)):          # a picture drawn at run time (a device's live screen)
        return os.path.join(REPOSITORY, key)
    dirs = []
    if mat is not None and mat.get("image_folder"):              # directory of the asset's original image (after switching to a black screen the node holds black_screen and cannot be used)
        dirs.append(mat["image_folder"])
    if node is not None and node.image is not None and node.image.filepath:      # a file of that name next to the current image
        dirs.append(os.path.dirname(bpy.path.abspath(node.image.filepath)))
    for d in dirs:
        for ext_ in (".png", ".jpg"):
            p = os.path.join(d, key + ext_)
            if os.path.exists(p):
                return p
    for d in look.get("image_dirs", []):
        for ext_ in (".png", ".jpg"):
            p = os.path.join(d, key + ext_)
            if os.path.exists(p):
                return p
    return None


def _set_emission(e, value):
    if isinstance(value, (list, tuple)):
        k, color = float(value[0]), tuple(float(x) for x in value[1:4])
    else:
        k, color = float(value), None
    if e["kind"] == "light":
        if e["ref"] in light_objs:
            lo, base = light_objs[e["ref"]]
            lo.data.energy = base * k * float(e.get("gain", 1.0))
            if color and e.get("tint", False):
                lo.data.color = color
        return
    mats = [e["ref"]] if e["kind"] == "material" else [s.material for s in e["ref"].material_slots if s.material]
    if e["kind"] == "object" and e["ref"].type == "LIGHT":
        if "energy_rest" not in e["ref"]:
            e["ref"]["energy_rest"] = e["ref"].data.energy
        e["ref"].data.energy = e["ref"]["energy_rest"] * k
        return
    for m in mats:
        for n, st, colsock in _emit_nodes(m):
            if "emit_rest" not in m:
                m["emit_rest"] = float(st.default_value)
            emax = e.get("emit") or m.get("emit_max") or (m["emit_rest"] if m["emit_rest"] > 0 else 5.0)
            # mask: the whole floor lamp is one material and only the globe glows; look_only: the shade is for the eye, lighting is
            # the light object's
            if e.get("mask") or e.get("look_only"):
                val = _emit_value(m, st, e.get("mask"), e.get("look_only"))
                val.outputs[0].default_value = k * float(emax)
            else:
                st.default_value = k * float(emax)
            c = e.get("color") or color
            if c and not colsock.is_linked:
                colsock.default_value = tuple(c[:3]) + (1,)
            elif not colsock.is_linked and e.get("color") is None and m["emit_rest"] == 0 and n.type == "BSDF_PRINCIPLED" and not m.get("emit_colour_set"):
                # a material that did not glow before (a shade): the emission colour follows the base colour
                if n.inputs["Base Color"].is_linked:
                    m.node_tree.links.new(n.inputs["Base Color"].links[0].from_socket, colsock)
                else:
                    colsock.default_value = n.inputs["Base Color"].default_value
                m["emit_colour_set"] = True


def _set_image(e, key, is_text=False):
    mats = [e["ref"]] if e["kind"] == "material" else ([s.material for s in e["ref"].material_slots if s.material] if e["kind"] == "object" else [])
    for m in mats:
        node = _image_node(m, e)
        if node is None:
            owner = e["ref"] if e["kind"] == "object" else next((o for o in bpy.data.objects if o.type == "MESH" and any(s.material == m for s in o.material_slots)), None)
            node = _new_image_node(m, owner, e)
        if node is None:
            unresolved.add(f"{m.name} (no image node to replace)")
            continue
        if "image_rest" not in m:
            m["image_rest"] = node.image.name if node.image else ""
            if node.image is not None and node.image.filepath:
                m["image_folder"] = os.path.dirname(bpy.path.abspath(node.image.filepath))
            for n, st, _ in _emit_nodes(m):
                m["emit_rest"] = float(st.default_value)
        off = (not is_text) and key in ("off", "", None)
        if off:
            node.image = _black()
        else:
            path = text_image(key, **(e.get("text") or {})) if is_text else _resolve_image(key, e, node, m)
            if path is None:
                unresolved.add(f"screen key {key} (image not found)")
                continue
            node.image = _load_image(path)
        for n, st, _ in _emit_nodes(m):
            if m["emit_rest"] > 0 or e.get("emit"):
                st.default_value = 0.0 if off else float(e.get("emit") or m["emit_rest"])


def _set_visible(e, value):
    if e["kind"] == "holder":
        if h_hide[e["ref"]] != (not value):
            h_hide[e["ref"]] = not value
            h_dirty.add(e["ref"])
    elif e["kind"] == "object":
        (obj_hide.discard if value else obj_hide.add)(e["ref"])
        if "h" in e:
            h_dirty.add(e["h"])
        else:
            e["ref"].hide_render = not value
    elif e["kind"] == "light" and e["ref"] in light_objs:
        light_objs[e["ref"]][0].hide_render = not value


def _ramp(points, v):
    """Piecewise linear interpolation. points = [[value, components...], ...], in increasing value."""
    pts = sorted(points, key=lambda p: p[0])
    if v <= pts[0][0]:
        return list(pts[0][1:])
    for a, b in zip(pts, pts[1:]):
        if v <= b[0]:
            t = (v - a[0]) / max(b[0] - a[0], 1e-9)
            return [x + (y - x) * t for x, y in zip(a[1:], b[1:])]
    return list(pts[-1][1:])


def _set_material_value(e, value):
    """A number drives a material input (the colour of tea changing with its strength, the transparency of a liquid, ...). The
    target table entry has value="color", colors=[[number, r, g, b], ...] (piecewise linear), input="Base Color" (the default;
    any colour input of Principled works); or value="input", a scalar input such as input="Transmission Weight", range=[input
    value at number 0, input value at number 1]. For glass-like materials (high transmission weight) Base Color is the colour seen
    through it, i.e. the absorption."""
    mats = [e["ref"]] if e["kind"] == "material" else [s.material for s in e["ref"].material_slots if s.material]
    mode = e.get("value")
    for m in mats:
        for b in principled(m):
            name = e.get("input", "Base Color")
            if name not in b.inputs:
                unresolved.add(f"{m.name} (no input {name})")
                continue
            sock = b.inputs[name]
            if sock.is_linked:                            # previously linked to a texture: unlink and use a plain colour / constant (the number drives the overall colour)
                m.node_tree.links.remove(sock.links[0])
            if mode == "color":
                c = _ramp(e.get("colors") or [[0, 1, 1, 1], [1, 0.3, 0.15, 0.05]], float(value))
                sock.default_value = tuple(c[:3]) + (1.0,)
            else:
                lo, hi = e.get("range", (0.0, 1.0))
                sock.default_value = lo + (hi - lo) * float(value)


def _set_value(e, value):
    if e.get("value") in ("color", "input") and e["kind"] in ("object", "material"):
        return _set_material_value(e, value)
    if e["kind"] != "object":
        return _set_emission(e, max(0.0, min(1.0, float(value))))
    o = e["ref"]
    mode = e.get("value") or o.get("value_mode") or "rot_y"
    if "rest_pose" not in o:
        o["rest_pose"] = list(o.rotation_euler) + list(o.scale)
    rest = list(o["rest_pose"])
    if mode.startswith("rot_"):
        ax = "xyz".index(mode[-1])
        ang = -math.radians(float(value) - float(e.get("rest", o.get("rest_deg", 0.0)))) * float(e.get("sign", o.get("sign", 1.0)))    # angles positive clockwise (clock face)
        if "rest_basis" not in o:
            o["rest_basis"] = [list(r) for r in o.matrix_basis]
        B0 = Matrix([list(r) for r in o["rest_basis"]])
        piv = e.get("pivot", o.get("pivot"))            # pivot (in the object's own coordinates); the object origin when not given
        if isinstance(piv, str):                             # the name of another object in the same asset (the hub cap at the dial centre)
            po = next((x for x in h_objs[e["h"]] if _match(x.name, piv)), None) if "h" in e else None
            piv = (sum((Vector(c) for c in po.bound_box), Vector()) / 8.0) if po is not None else None
            if piv is not None:
                piv = o.matrix_world.inverted() @ (po.matrix_world @ piv) if e.get("pivot_world") else piv
        piv = Vector(piv) if piv is not None else Vector((0, 0, 0))
        Rm = Matrix.Translation(piv) @ Matrix.Rotation(ang, 4, "XYZ"[ax]) @ Matrix.Translation(-piv)
        o.matrix_basis = B0 @ Rm
    elif mode.startswith("scale_"):
        ax = "xyz".index(mode[-1])
        s_ = rest[3:]
        s_[ax] = rest[3 + ax] * max(float(value), 1e-4)
        o.scale = s_
    elif mode == "emission":
        _set_emission(e, max(0.0, min(1.0, float(value))))


# ---- liquid: what stands in containers, wet patches, a stream being poured (LiquidField.shapes in roboaide/behaviors/fields.py)
LIQUID_LOOK = {            # kind -> (colour, how much of what is behind it shows through); kinds not listed look like water
    "water": ((0.80, 0.80, 0.80), 0.92), "wash_water": ((0.62, 0.66, 0.62), 0.55), "tea": ((0.42, 0.20, 0.05), 0.55), "coffee": ((0.10, 0.05, 0.02), 0.10),
    "milk": ((0.93, 0.92, 0.88), 0.0), "soy_milk": ((0.90, 0.86, 0.74), 0.0), "juice": ((0.90, 0.50, 0.08), 0.15), "soup": ((0.60, 0.42, 0.20), 0.25),
    "congee": ((0.90, 0.88, 0.80), 0.0), "urine": ((0.85, 0.72, 0.20), 0.70), "oil": ((0.85, 0.65, 0.12), 0.75), "soy_sauce": ((0.06, 0.03, 0.02), 0.05),
    "vinegar": ((0.20, 0.08, 0.03), 0.30),
}
_liquid_objs, _liquid_mats, _liquid_mesh = [], {}, []


def _liquid_material(kind, patch):
    """A liquid's look. Light passes through it straight (a colour filter: none for water, brown for tea, nothing passes milk) and its
    surface mirrors the room, more at a flat angle, as water does. No refraction: that needs many light bounces, and with the few of
    a camera image water comes out black. On a surface it is a film: what is under it turns darker and wet, with an uneven outline
    that thins out (the disc of the liquid field is its extent)."""
    key = (kind if kind in LIQUID_LOOK else "water", patch)
    if key in _liquid_mats:
        return _liquid_mats[key]
    col, clear = LIQUID_LOOK[key[0]]
    rgb = lin(col + (1,))[:3]
    mat = bpy.data.materials.new(f"liquid_{key[0]}{'_film' if patch else ''}")
    mat.use_nodes = True
    nt = mat.node_tree
    for n in list(nt.nodes):
        if n.type != "OUTPUT_MATERIAL":
            nt.nodes.remove(n)
    out = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
    new = lambda t: nt.nodes.new(t)

    def mix(fac, a, b):
        m = new("ShaderNodeMixShader")
        if isinstance(fac, (int, float)):
            m.inputs[0].default_value = float(fac)
        else:
            nt.links.new(fac, m.inputs[0])
        nt.links.new(a, m.inputs[1])
        nt.links.new(b, m.inputs[2])
        return m.outputs[0]

    through = new("ShaderNodeBsdfTransparent")          # what passes: water takes a little light away, a film on the floor more (wet is darker)
    f = (0.55 if patch else 0.80) if clear > 0.8 else None
    through.inputs["Color"].default_value = (f, f, f, 1) if f else (*[min(1.0, c * 1.8 + 0.05) for c in rgb], 1)
    body = through.outputs[0]
    if clear < 0.8:                                     # the liquid's own colour, as much as it is not clear
        own = new("ShaderNodeBsdfDiffuse")
        own.inputs["Color"].default_value = (*rgb, 1)
        body = mix((1.0 - clear) * (0.75 if patch else 1.0), body, own.outputs[0])
    shine, fres = new("ShaderNodeBsdfGlossy"), new("ShaderNodeFresnel")
    shine.inputs["Roughness"].default_value = 0.03
    fres.inputs["IOR"].default_value = 1.33
    surf = mix(resident_detail._math(nt, "MAXIMUM", fres.outputs[0], 0.10), body, shine.outputs[0])
    if patch:
        tc, flat, dist = new("ShaderNodeTexCoord"), new("ShaderNodeVectorMath"), new("ShaderNodeVectorMath")
        flat.operation, dist.operation = "MULTIPLY", "LENGTH"
        flat.inputs[1].default_value = (1.0, 1.0, 0.0)
        nt.links.new(tc.outputs["Object"], flat.inputs[0])
        nt.links.new(flat.outputs["Vector"], dist.inputs[0])
        info, noise = new("ShaderNodeObjectInfo"), new("ShaderNodeTexNoise")
        noise.noise_dimensions = "4D"
        noise.inputs["Scale"].default_value, noise.inputs["Detail"].default_value = 2.2, 3.0
        nt.links.new(flat.outputs["Vector"], noise.inputs["Vector"])
        nt.links.new(info.outputs["Random"], noise.inputs["W"])
        wob = resident_detail._math(nt, "ADD", dist.outputs["Value"], resident_detail._math(nt, "MULTIPLY", resident_detail._math(nt, "SUBTRACT", noise.outputs["Fac"], 0.5), 0.5))
        edge = new("ShaderNodeMapRange")
        edge.interpolation_type = "SMOOTHSTEP"
        edge.inputs["From Min"].default_value, edge.inputs["From Max"].default_value = 0.80, 0.97
        edge.inputs["To Min"].default_value, edge.inputs["To Max"].default_value = 1.0, 0.0
        nt.links.new(wob, edge.inputs["Value"])
        clear_ = new("ShaderNodeBsdfTransparent")
        surf = mix(edge.outputs["Result"], clear_.outputs[0], surf)
    nt.links.new(surf, out.inputs["Surface"])
    _try(mat, "blend_method", "BLEND")
    _liquid_mats[key] = mat
    return mat


def _liquid_cylinder():
    """A unit cylinder (radius 1, from z = -0.5 to z = 0.5), shared by every liquid object."""
    if not _liquid_mesh:
        n = 40
        ang = np.arange(n) * 2 * math.pi / n
        ring = np.stack([np.cos(ang), np.sin(ang)], 1)
        v = np.concatenate([np.c_[ring, np.full(n, -0.5)], np.c_[ring, np.full(n, 0.5)]])
        f = [[i, (i + 1) % n, n + (i + 1) % n, n + i] for i in range(n)] + [list(range(n - 1, -1, -1)), list(range(n, 2 * n))]
        me = bpy.data.meshes.new("liquid")
        me.from_pydata(v.tolist(), [], f)
        me.update()
        for p in me.polygons[:n]:
            p.use_smooth = True
        me.materials.append(None)
        _liquid_mesh.append(me)
    return _liquid_mesh[0]


def _set_liquids(shapes):
    """Show the liquid shapes of this moment; objects are kept and reused, those not needed are hidden. A container whose asset has
    a water surface of its own (its level target is in the target table) is left to that."""
    shapes = [s for s in (shapes or ()) if not (s["shape"] == "body" and s.get("target") and targets.get(s["target"]))]
    for i, s in enumerate(shapes):
        if i == len(_liquid_objs):
            ob = bpy.data.objects.new(f"liquid_{i}", _liquid_cylinder())
            coll.objects.link(ob)
            ob.material_slots[0].link = "OBJECT"           # one mesh for all, the material on the object
            _liquid_objs.append(ob)
        ob = _liquid_objs[i]
        if s["shape"] == "body":
            c, a, r, h = np.asarray(s["center"], float), np.asarray(s["axis"], float), float(s["radius"]) * 0.97, max(float(s["height"]) - 0.0015, 0.0005)
            c = c - a * 0.0005                             # a hair inside the cavity: the liquid's faces never lie in the container's own
        elif s["shape"] == "patch":
            c, a, r, h = np.asarray(s["center"], float) + np.array([0, 0, 0.0006]), np.array([0.0, 0.0, 1.0]), float(s["radius"]), 0.0008
        else:
            top = np.asarray(s["top"], float)
            h = max(top[2] - float(s["z"]), 0.001)
            c, a, r = top - np.array([0, 0, h / 2]), np.array([0.0, 0.0, 1.0]), 0.004
        a = a / max(np.linalg.norm(a), 1e-9)
        x = np.cross([0.0, 1.0, 0.0] if abs(a[1]) < 0.9 else [1.0, 0.0, 0.0], a)
        x /= np.linalg.norm(x)
        y = np.cross(a, x)
        M = Matrix.Identity(4)
        for k in range(3):
            M[k][0], M[k][1], M[k][2], M[k][3] = x[k] * r, y[k] * r, a[k] * h, c[k]
        ob.matrix_world = M
        mat = _liquid_material(s.get("kind", "water"), s["shape"] == "patch")
        if ob.material_slots[0].material is not mat:
            ob.material_slots[0].material = mat
        ob.hide_render = False
    for ob in _liquid_objs[len(shapes or ()):]:
        ob.hide_render = True


_state = {}


def apply_visual_state(state):
    """state is {"<kind>:<target name>": value} (the return value of visual_state_at in roboaide.behaviors.core). Only keys that
    differ from last time are processed."""
    changed = 0
    for key, value in state.items():
        if _state.get(key, _state) == value:
            continue
        _state[key] = value
        kind, _, name = key.partition(":")
        if kind == "liquid":
            _set_liquids(value)
            changed += 1
            continue
        if kind == "eyes":                                # the resident's eyes (closed while asleep): 0 open, 1 closed (resident_detail.py)
            for fx in HEAD_FX.values():
                fx.set_eyes(float(value))
            refresh_skins()
            changed += 1
            continue
        ents = targets.get(name)
        seen = 0
        while ents and ents[0]["kind"] == "alias" and seen < 4:
            ents, seen = targets.get(ents[0]["ref"]), seen + 1
        if not ents:
            unresolved.add(key)
            continue
        changed += 1
        for e in ents:
            if kind == "emission":
                _set_emission(e, value)
            elif kind == "image":
                _set_image(e, value)
            elif kind == "text":
                _set_image(e, value, is_text=True)
            elif kind == "visible":
                _set_visible(e, bool(value))
            elif kind == "value":
                _set_value(e, value)
    return changed


def refresh_holder(i, base_hidden):
    hide = bool(base_hidden) or bool(h_hide[i])
    for o in h_objs[i]:
        st = o.get("state_slot")
        o.hide_render = hide or obj_hidden0[o] or o in obj_hide or (st is not None and f"{i}/{st}" not in state_show)


state_show = set()       # "entry index:state index" currently shown for multi-state assets
state_slots = []         # [(holder index, entry index k, values)], in the order of the sq array written by the exporter
for i, a in enumerate(look.get("assets", [])):
    for k, st in enumerate(a.get("states", [])):
        state_slots.append((i, k, np.asarray(st["values"], float)))
        state_show.add(f"{i}/{k}:{int(np.argmin(np.abs(np.asarray(st['values'], float) - st.get('initial', 0.0))))}")

build_registry()
stage("registry")
setup_devices()
if look.get("state0"):
    apply_visual_state(look["state0"])
stage("devices")

# ====================================================================== main loop
last = dict(pos=None, mat=None, vis=None, bpos=None, bmat=None, bhide=None, skin=None, sq=None)
prev_pose = {}


def refresh_skins():
    """Pose the body again from the previous frame's skin vertices (used when the eye state changes; the visual state is processed
    after the frame update)."""
    sk = last["skin"]
    if sk is None:
        return
    off = 0
    for si, (ob, nv) in enumerate(skins):
        seg = sk[off:off + 3 * nv]
        if si in HEAD_FX:
            seg = HEAD_FX[si].apply(seg)
        ob.data.vertices.foreach_set("co", seg)
        ob.data.update()
        off += 3 * nv


def update_frame(fr):
    """Change only what changed: objects whose pose did not move are not touched, so Cycles' resident data (BVH, textures) need
    not be rebuilt."""
    n = dict(geoms=0, holders=0, skins=0, hidden=0)
    if len(geoms):
        pos, mat = fr["pos"], fr["mat"]
        ch = np.ones(len(geoms), bool) if last["pos"] is None else (np.abs(pos - last["pos"]).max(1) > 1e-7) | (np.abs(mat - last["mat"]).max(1) > 1e-7)
        for i in np.flatnonzero(ch):
            set_matrix(geoms[i], pos[i], mat[i])
        n["geoms"] = int(ch.sum())
        last["pos"], last["mat"] = pos.copy(), mat.copy()
        if "vis" in fr and (last["vis"] is None or (fr["vis"] != last["vis"]).any()):
            for ob, v in zip(geoms, fr["vis"]):
                ob.hide_render = not bool(v)
            last["vis"] = fr["vis"].copy()
    if len(holders):
        pos, mat = fr["bpos"], fr["bmat"]
        ch = np.ones(len(holders), bool) if last["bpos"] is None else (np.abs(pos - last["bpos"]).max(1) > 1e-7) | (np.abs(mat - last["bmat"]).max(1) > 1e-7)
        for i in np.flatnonzero(ch):
            if cur.get("motion_blur", 0) > 0 and last["bpos"] is not None:
                prev_pose[i] = holders[i].matrix_world.copy()
            set_matrix(holders[i], pos[i], mat[i], h_local[i])
        n["holders"] = int(ch.sum())
        last["bpos"], last["bmat"] = pos.copy(), mat.copy()
        bh = fr["bhide"] if "bhide" in fr else np.zeros(len(holders), bool)
        if "sq" in fr and len(state_slots):                   # multi-state assets: show the collection whose value is nearest the joint position
            sq = fr["sq"]
            if last["sq"] is None or (sq != last["sq"]).any():
                for (i, k, values), q in zip(state_slots, sq):
                    j = int(np.argmin(np.abs(values - q)))
                    tag = f"{k}:{j}"
                    olds = {t for t in state_show if t.startswith(f"{i}/{k}:")}
                    if f"{i}/{tag}" not in olds:
                        state_show.difference_update(olds)
                        state_show.add(f"{i}/{tag}")
                        h_dirty.add(i)
                last["sq"] = sq.copy()
        dirty = set(h_dirty)
        if last["bhide"] is None:
            dirty.update(range(len(holders)))
        else:
            dirty.update(np.flatnonzero(bh != last["bhide"]).tolist())
        for i in dirty:
            refresh_holder(i, bh[i])
        n["hidden"] = len(dirty)
        h_dirty.clear()
        last["bhide"] = bh.copy()
    if len(skins):
        sk = fr["skin"]
        if last["skin"] is None or len(sk) != len(last["skin"]) or np.abs(sk - last["skin"]).max() > 1e-7:
            off = 0
            for si, (ob, nv) in enumerate(skins):
                seg = sk[off:off + 3 * nv]
                if si in HEAD_FX:
                    seg = HEAD_FX[si].apply(seg)
                ob.data.vertices.foreach_set("co", seg)
                ob.data.update()
                off += 3 * nv
            n["skins"] = len(skins)
            last["skin"] = sk.copy()
    return n


def set_camera(c, s):
    set_matrix(cam, c["pos"], c["mat"])
    cam_data.angle_y = math.radians(c["fovy"])
    dof = c.get("dof", s.get("dof"))
    _try(cam_data.dof, "use_dof", bool(dof))
    if dof:
        cam_data.dof.aperture_fstop = float(dof.get("fstop", 4.0))
        f = dof.get("focus", "auto")
        if isinstance(f, (int, float)):
            cam_data.dof.focus_distance = float(f)
        elif isinstance(f, (list, tuple)):
            cam_data.dof.focus_distance = max(0.05, (Vector(f) - cam.matrix_world.translation).dot(-(cam.matrix_world.to_3x3() @ Vector((0, 0, 1)))))
        else:                                              # autofocus: cast a ray at the image centre
            dg = bpy.context.evaluated_depsgraph_get()
            o = cam.matrix_world.translation
            d = -(cam.matrix_world.to_3x3() @ Vector((0, 0, 1)))
            hit, loc, *_ = sc.ray_cast(dg, o + d * 0.05, d)
            cam_data.dof.focus_distance = (loc - o).length if hit else 3.0


def key_motion(camera_prev):
    """Motion blur: keyframe the bodies and camera that moved in this frame at frames 0 and 1, and render frame 1."""
    for i, M0 in prev_pose.items():
        h = holders[i]
        M1 = h.matrix_world.copy()
        h.rotation_mode = "QUATERNION"
        for f, M in ((0, M0), (1, M1)):
            h.matrix_world = M
            h.keyframe_insert("location", frame=f)
            h.keyframe_insert("rotation_quaternion", frame=f)
    if camera_prev is not None:
        M1 = cam.matrix_world.copy()
        cam.rotation_mode = "QUATERNION"
        for f, c in ((0, camera_prev), (1, None)):
            if c is not None:
                set_matrix(cam, c["pos"], c["mat"])
            else:
                cam.matrix_world = M1
            cam.keyframe_insert("location", frame=f)
            cam.keyframe_insert("rotation_quaternion", frame=f)
    sc.frame_set(1)


def clear_motion():
    for i in prev_pose:
        M = holders[i].matrix_world.copy()
        holders[i].animation_data_clear()
        holders[i].matrix_world = M
    M = cam.matrix_world.copy()
    cam.animation_data_clear()
    cam.matrix_world = M
    prev_pose.clear()


N_FRAME = 0
PHASES = []


def _render_stats(*a):
    try:
        PHASES.append((time.time(), str(a[0]) if a else ""))
    except Exception:
        pass


def phase_summary():
    """Collapse the status lines Cycles reports into {phase: seconds} (BVH build, mesh sync, sampling, denoising, ...), keeping
    only those above 0.2 s."""
    agg, last, t_last = {}, None, None
    for t, s in PHASES:
        key = re.sub(r"\d+", "#", s.split("|")[-1].strip())[:40]
        if last is not None:
            agg[last] = agg.get(last, 0.0) + t - t_last
        last, t_last = key, t
    PHASES.clear()
    return {k: round(v, 2) for k, v in sorted(agg.items(), key=lambda x: -x[1]) if v >= 0.2}


try:
    bpy.app.handlers.render_stats.append(_render_stats)
except Exception:
    pass
print("@@STAT", json.dumps(dict(startup=round(time.time() - T_START, 2), cache_hit=CACHE_HIT, models=dict(stored=N_STORED, loaded=N_LOADED, removed=N_REMOVED), stages=STAGES, objects=len(bpy.data.objects), meshes=len(bpy.data.meshes),
                                 materials=len(bpy.data.materials), images=len(bpy.data.images), fx=FX_COUNT, targets=len(targets), twins=N_TWINS, device=DEVICE)), flush=True)
print("@@READY", flush=True)
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    if req.get("quit"):
        break
    try:
        if req.get("op") == "exec":
            env = globals()
            env["_"] = None
            exec(req["code"], env)
            print("@@RESULT", json.dumps(env.get("_"), default=str), flush=True)
            print("@@DONE exec", flush=True)
            continue
        if req.get("op") == "look":
            look.update(req["look"])
            build_look(look)
            if "material_fx" in req["look"]:
                apply_material_fx()
            build_registry()
            _state.clear()
            if look.get("state0"):
                apply_visual_state(look["state0"])
            cur.clear()
            print("@@DONE look", flush=True)
            continue
        t0 = time.time()
        s = apply_settings(req.get("settings"), req.get("samples", 96))
        stat = dict(update={})
        if resident_detail.FALLBACK:                         # the resident's head detail fell back to the plain look: reported every frame (production renders fail on it)
            stat["headfx_fallback"] = list(resident_detail.FALLBACK)
        if req.get("frame"):
            stat["update"] = update_frame(np.load(req["frame"]))
        if req.get("state") is not None:
            stat["state_changed"] = apply_visual_state(req["state"])
        if h_dirty:                                   # the visual state changed visibility but this request carries no pose file
            for i in list(h_dirty):
                refresh_holder(i, last["bhide"][i] if last["bhide"] is not None else False)
            h_dirty.clear()
        rx, ry = req.get("res", (1280, 720))
        _try(sc.render, "resolution_x", int(rx))
        _try(sc.render, "resolution_y", int(ry))
        _try(sc.render, "resolution_percentage", 100)
        views = req.get("views") or [dict(camera=req["camera"], out=req["out"])]
        stat["t_update"] = round(time.time() - t0, 3)
        stat["views"] = []
        for v in views:
            t1 = time.time()
            set_camera(v["camera"], s)
            hid = []
            for pat in v["camera"].get("hide", ()):          # bodies not shown from this view (the camera's own housing). Changing visibility triggers a top-level BVH update
                for bname, i in body_holder.items():
                    if _match(bname, pat) and not h_hide[i]:
                        h_hide[i] = True
                        refresh_holder(i, last["bhide"][i] if last["bhide"] is not None else False)
                        hid.append(i)
            if s["motion_blur"] > 0 and (prev_pose or v.get("camera_prev")):
                key_motion(v.get("camera_prev"))
            sc.render.filepath = v["out"]
            if "border" in v:                          # render only part of the image [x0, x1, y0, y1] (0–1)
                sc.render.use_border, sc.render.use_crop_to_border = True, True
                sc.render.border_min_x, sc.render.border_max_x, sc.render.border_min_y, sc.render.border_max_y = v["border"]
            else:
                _try(sc.render, "use_border", False)
            bpy.ops.render.render(write_still=True)
            t2 = time.time()
            for i in hid:
                h_hide[i] = False
                refresh_holder(i, last["bhide"][i] if last["bhide"] is not None else False)
            if s["vignette"] > 0 or s["grain"] > 0:
                post_image(v["out"], s["vignette"], s["grain"], N_FRAME + int(s["seed"]))
            stat["views"].append(dict(render=round(t2 - t1, 3), post=round(time.time() - t2, 3)))

        if s["motion_blur"] > 0:
            clear_motion()
        N_FRAME += 1
        stat["t_total"] = round(time.time() - t0, 3)
        stat["phases"] = phase_summary()
        if unresolved:
            stat["unresolved"] = sorted(unresolved)
        print("@@STAT", json.dumps(stat), flush=True)
        print("@@DONE", views[-1]["out"], flush=True)
    except Exception:
        import traceback
        print("@@ERROR", json.dumps(traceback.format_exc()), flush=True)

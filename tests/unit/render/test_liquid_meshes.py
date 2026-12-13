"""Liquid shapes in the render process (blender_worker._set_liquids): one cylinder mesh per material, the material on the mesh,
each mesh with a twin. One mesh shared by liquid objects whose materials differed (materials on the objects) made Cycles re-export
it, and recompute every mesh's attributes, on every image a liquid shape moved or grew: 0.4 s per image in the home while a wet
patch spreads (S03 tap-left-running). Runs the worker's own liquid functions in Blender (bpy), without a scene.
Run: .venv/bin/python tests/unit/render/test_liquid_meshes.py"""
import ast
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "tests"))
from tests.helpers import Check

NAMES = ("lin", "_try", "_make_twin", "set_hidden", "_liquid_material", "_liquid_cylinder", "_liquid_mesh_for", "_set_liquids")
ASSIGNED = ("LIQUID_LOOK", "_liquid_objs")


def worker_functions():
    """The worker's liquid functions and tables, executed alone (the worker module itself loads a scene on import)."""
    import bpy
    import numpy as np
    from mathutils import Matrix
    sys.path.insert(0, os.path.join(ROOT, "roboaide", "render"))
    import resident_detail
    src = open(os.path.join(ROOT, "roboaide", "render", "blender_worker.py")).read()
    tree = ast.parse(src)
    parts = [n for n in tree.body if (isinstance(n, ast.FunctionDef) and n.name in NAMES)
             or (isinstance(n, ast.Assign) and any(isinstance(t, (ast.Name, ast.Tuple)) and any(getattr(e, "id", None) in ASSIGNED
                                                   for e in ([t] if isinstance(t, ast.Name) else t.elts)) for t in n.targets))]
    twins = bpy.data.collections.new("skin_twins")
    bpy.context.scene.collection.children.link(twins)
    coll = bpy.data.collections.new("liquids")
    bpy.context.scene.collection.children.link(coll)

    class WaterFx:
        ACTIVE = False
    ns = dict(bpy=bpy, np=np, math=math, Matrix=Matrix, resident_detail=resident_detail, targets={}, water_fx=WaterFx, coll=coll,
              TWIN=dict(coll=twins))
    exec(compile(ast.Module(body=parts, type_ignores=[]), "blender_worker.py", "exec"), ns)
    return ns


def main():
    c = Check("liquid meshes: one per material, each instanced")
    ns = worker_functions()
    body = dict(shape="body", kind="water", center=[0, 0, 0.8], axis=[0, 0, 1], radius=0.04, height=0.06)
    patch = dict(shape="patch", kind="water", center=[1, 2, 0], radius=0.10)
    ns["_set_liquids"]([body, patch])
    o0, o1 = ns["_liquid_objs"]

    def mat(o):
        return o.material_slots[0].material

    c.ok("two shapes with different materials get two meshes, the material on the mesh",
         o0.data is not o1.data and o0.material_slots[0].link == o1.material_slots[0].link == "DATA"
         and mat(o0).name == "liquid_water" and mat(o1).name == "liquid_water_film",
         [(o.data.name, o.material_slots[0].link, mat(o).name) for o in (o0, o1)])
    c.ok("each liquid mesh has a second user (its twin), so Cycles keeps it an instance", o0.data.users >= 2 and o1.data.users >= 2,
         (o0.data.users, o1.data.users))
    meshes = set(bpy_meshes(ns))
    patch2 = dict(patch, radius=0.13, center=[1.01, 2, 0])
    ns["_set_liquids"]([body, patch2])
    c.ok("a shape that grows or moves keeps its mesh (only the object's transform changes)",
         ns["_liquid_objs"][1].data is o1.data and set(bpy_meshes(ns)) == meshes and abs(o1.matrix_world[0][0] - 0.13) < 1e-6,
         (o1.data.name, o1.matrix_world[0][0]))
    ns["_set_liquids"]([patch2, body])
    c.ok("shapes changing places swap meshes, each object showing its own material, no new mesh",
         mat(o0).name == "liquid_water_film" and mat(o1).name == "liquid_water" and set(bpy_meshes(ns)) == meshes,
         [mat(o).name for o in (o0, o1)])
    ns["_set_liquids"]([dict(body, kind="milk")])
    c.ok("a new kind gets a mesh of its own with its twin; shapes no longer there are hidden",
         mat(o0).name == "liquid_milk" and o0.data.users >= 2 and o1.hide_render and not o0.hide_render,
         (mat(o0).name, o0.data.users, o1.hide_render))
    c.done()


def bpy_meshes(ns):
    return [m.name for m in ns["bpy"].data.meshes if m.name.startswith("liquid")]


if __name__ == "__main__":
    main()

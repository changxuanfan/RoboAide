"""Render visibility is written only when it changes on the per-image paths of the render process. Writing an object's hide_render,
even the value it already has, makes Blender rebuild the relations of the whole render dependency graph: in the home a wet patch
re-shown every image cost 1.4 s per image (S03, tap-left-running: 2.09 -> 1.28 s per image once guarded). No Blender needed: the
functions run for every image are read as source.
Run: .venv/bin/python tests/unit/render/test_hide_writes.py"""
import ast
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "tests"))
from tests.helpers import Check

PER_IMAGE = {"blender_worker.py": ("update_frame", "refresh_holder", "refresh_skins", "_set_liquids", "_set_visible", "apply_visual_state"),
             "water_fx.py": ("set_jets",)}


def unguarded(fn):
    """hide_render assignments in fn not under an `if` whose test reads hide_render."""
    bad = []

    def walk(node, guarded):
        for ch in ast.iter_child_nodes(node):
            g = guarded
            if isinstance(ch, ast.If) and "hide_render" in ast.unparse(ch.test):
                g = True
            if isinstance(ch, (ast.Assign, ast.AugAssign)):
                targets = ch.targets if isinstance(ch, ast.Assign) else [ch.target]
                if any(isinstance(t, ast.Attribute) and t.attr == "hide_render" for t in targets) and not g:
                    bad.append(f"line {ch.lineno}: {ast.unparse(ch)}")
            walk(ch, g)
    walk(fn, False)
    return bad


def main():
    c = Check("render visibility written only when it changes")
    for fname, names in PER_IMAGE.items():
        tree = ast.parse(open(os.path.join(ROOT, "roboaide", "render", fname)).read())
        fns = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
        for name in names:
            c.ok(f"{fname} {name}: no unconditional hide_render write", name in fns and not unguarded(fns[name]),
                 unguarded(fns[name]) if name in fns else "function not found")
    tree = ast.parse(open(os.path.join(ROOT, "roboaide", "render", "blender_worker.py")).read())
    sh = next((n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "set_hidden"), None)
    c.ok("set_hidden compares before it writes", sh is not None and not unguarded(sh))
    c.done()


if __name__ == "__main__":
    main()

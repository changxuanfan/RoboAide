"""Which models the render process must build as its own objects (roboaide/render/shards.py dynamic), no Blender.

Regression (S01 night views): a light's "unblock" (a lamp's shade that must not shadow its own bulb: blender_worker build_look
puts the shade's objects into a shadow-linking blocker collection) found no objects for a model linked from a shard library (it has
none of its own), so the bed head light's body shadowed its bulb and every S01 night view came out up to 0.13 % darker than it should. Bodies named by a light's unblock are now dynamic, like those named by material_fx and the target table.
Run: PYTHONPATH=. .venv/bin/python tests/unit/render/test_shard_dynamic.py"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
from roboaide.render import shards
from tests.helpers import Check


def main():
    c = Check("shard_dynamic")
    assets = [dict(body="bed_head_light_body_01_obj_00", blend=None), dict(body="bed_head_light_led_01_obj_00", blend=None),
              dict(body="reading_lamp_shade", blend=None), dict(body="chair", blend=None), dict(body="chair_copy", blend=None)]
    rows = [dict(sig=f"s{i}", key=("f%d" % i, "c")) for i in range(len(assets))]
    rows[4]["key"] = rows[3]["key"]                          # a copy of the chair (same file and collection)
    look = dict(lights=[dict(name="bed_head_light", unblock="bed_head_light_body_*"), dict(name="lamp", unblock=["reading_lamp_*"])],
                targets=dict(bed_head_light=[dict(light="bed_head_light"),
                                             dict(body="bed_head_light_led_01_obj_00", material="*emissive*")]))
    dyn, why = shards.dynamic(assets, rows, {}, look)
    c.ok("a light's unblock body is dynamic (string pattern)", 0 in dyn, sorted(dyn))
    c.ok("a light's unblock body is dynamic (list of patterns)", 2 in dyn, sorted(dyn))
    c.ok("target-table bodies stay dynamic", 1 in dyn, sorted(dyn))
    c.ok("other models stay linked", 3 not in dyn and 4 not in dyn and why is None, sorted(dyn))
    look["targets"]["chair_tint"] = [dict(body="chair", material="*")]
    dyn, _ = shards.dynamic(assets, rows, {}, look)
    c.ok("copies sharing a dynamic model's file and collection follow it", 3 in dyn and 4 in dyn, sorted(dyn))
    c.done()


if __name__ == "__main__":
    main()

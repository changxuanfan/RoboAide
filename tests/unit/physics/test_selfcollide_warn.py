"""selfcollide.contact_xml on a void table row (no room build, no assets on disk):

1. A self_collide object whose row's signature does not match its structure warns ("differs in structure from its table row"),
   like any other object; its contact fragment is unchanged (no table rules, only the parent filter a fixed root loses).
   A silent case hides stale rows (it hid the v1 toilet's, wc_wallhung_smart).
2. A self_collide object with no row stays silent (most have none on purpose) and gets the same fragment.
3. A 3-body object without self_collide still warns and is excluded as a whole, as before.

    PYTHONPATH=. .venv/bin/python tests/unit/physics/test_selfcollide_warn.py
"""
import json
import os
import tempfile
import warnings

from roboaide.physics import selfcollide
from tests.helpers import Check

C = Check("selfcollide: warning on a void table row")


class _A:
    def __init__(self, name, meta):
        self.name, self.meta = name, meta


def _meta(self_collide):
    j = dict(type="hinge", range=[0, 105])
    m = dict(bodies=dict(pan=dict(parent=None, collision=["pan_c0"]),
                         seat=dict(parent="pan", joint=j, collision=["seat_c0"]),
                         lid=dict(parent="pan", joint=j, collision=["lid_c0"])))
    if self_collide:
        m["self_collide"] = True
    return m


tmp = tempfile.mkdtemp()
path = os.path.join(tmp, "selfcollide.json")
with open(path, "w") as f:
    json.dump({"assets": {"sc_obj": {"signature": "0000000000000000", "pairs": []},
                          "plain_obj": {"signature": "0000000000000000", "pairs": []}}}, f)


def run(name, meta, fixed=True):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        xml = selfcollide.contact_xml(_A(name, meta), "p", fixed=fixed, path=path)
    return xml, [str(x.message) for x in w if "selfcollide:" in str(x.message)]


parent_filter = "".join(f'<exclude body1="p_{a}" body2="p_{b}"/>' for a, b in selfcollide.world_filter_excludes(_meta(True), True))

xml, w = run("sc_obj", _meta(True))
C.ok("self_collide + mismatched row: warns, same message head as the other objects",
     len(w) == 1 and w[0].startswith("selfcollide: sc_obj differs in structure from its table row (the asset changed; rerun the scan and table)"),
     w)
C.ok("self_collide + mismatched row: fragment unchanged (only the parent filter of the fixed root)", xml == parent_filter, xml)

xml, w = run("sc_missing", _meta(True))
C.ok("self_collide + no row: silent, same fragment", not w and xml == parent_filter, (w, xml))

xml, w = run("plain_obj", _meta(False))
C.ok("not self_collide + mismatched row: warns and excludes the whole object (unchanged)",
     len(w) == 1 and "differs in structure" in w[0] and w[0].endswith("excluded as a whole")
     and xml.count("<exclude") == 3, (w, xml))
C.done()

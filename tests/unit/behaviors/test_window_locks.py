"""Window locks (functional plan step 2): bindings_window on every shared window asset. Each sash opens with its handle / bolt unlocked
and the restrictor folded; the restrictor engaged stops it after about 100 mm; the handle / bolt locked holds it shut by contact; the
detents keep the parts where they are put.
Run: MUJOCO_GL=egl .venv/bin/python tests/unit/behaviors/test_window_locks.py"""
import os
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
from roboaide.behaviors import World
from roboaide.behaviors.devices import bindings_window
from roboaide.physics import selfcollide
from roboaide.physics.asset import Asset
from tests.helpers import steps
from tests.unit.behaviors.rig import Check, build, push, q

C = Check("window locks")
WINDOWS = {  # sash: (lock part, restrictor part)
    "window_casement_s02w": None, "window_casement_s03f": None, "window_casement_s04w": None, "window_casement_s05s": None,
    "window_casement_s06e": None, "window_slider_s02n": None, "window_slider_s06s": None}
for name in WINDOWS:
    a = Asset(name)
    P = "win"
    frag = a.body_xml(pos=(0, 0, 1.0), prefix=P)
    table = next((t for t in selfcollide.room_tables() if a.name in selfcollide.table(t).get("assets", {})), selfcollide.TABLE)
    m, d = build(frag, angle="degree", asset=a.asset_xml, contact=a.contact_xml() + selfcollide.contact_xml(a, P, fixed=True, body_xml=frag, path=table))
    B = [b for b, _ in bindings_window(m, P)]
    names = {b["name"] for b in B}
    sashes = [b["bind"]["door"][len(P) + 1:] for b in B if b["type"] == "Latch"]
    C.ok(f"{name}: a reader per sash, a detent per handle / bolt / restrictor", sashes and all(b["type"] in ("Latch", "StopDetent") for b in B), sorted(names))
    w = World(m, d, B)
    O = w.observables
    w.advance(steps(0.5, w.dt))
    for s in sashes:
        slide = m.jnt_type[m.joint(f"{P}_{s}").id] == 2
        i = s[-1] if s[-1].isdigit() else None
        lock = f"handle{i}" if i else ("lock_in" if s == "sash_in" else "lock_out")
        rest = f"restrictor{i}" if i else "stop"
        rest = rest if f"{P}_{rest}" in names and s != "sash_out" else None     # a slider's stop catches only the inner sash
        f_open, f_lock = (60.0, 6.0) if slide else (8.0, 1.0)
        far = 0.3                                     # m or rad: well past the restrictor (about 0.1)
        tag = f"{name} {s}"
        C.ok(f"{tag}: at rest shut, {lock} unlocked{', restrictor engaged' if rest else ''}",
             not O()[f"{P}_{s}.open"] and O()[f"{P}_{lock}.label"] == "unlocked" and (rest is None or O()[f"{P}_{rest}.label"] == "engaged"))
        push(w, f"{P}_{lock}", f_lock, 0.3)
        w.advance(steps(0.6, w.dt))
        C.ok(f"{tag}: {lock} turned / pushed: stays locked by its detent", O()[f"{P}_{lock}.label"] == "locked" and O()[f"{P}_{lock}.settled"], f"{q(m, d, f'{P}_{lock}'):.4f}")
        push(w, f"{P}_{s}", f_open, 0.8)
        C.ok(f"{tag}: locked, pushed hard it stays shut", not O()[f"{P}_{s}.open"] and abs(q(m, d, f"{P}_{s}")) < 0.01, f"{q(m, d, f'{P}_{s}'):.4f}")
        push(w, f"{P}_{lock}", -f_lock, 0.3)
        w.advance(steps(0.6, w.dt))
        C.ok(f"{tag}: unlocked again", O()[f"{P}_{lock}.label"] == "unlocked", f"{q(m, d, f'{P}_{lock}'):.4f}")
        if rest:
            push(w, f"{P}_{s}", f_open, 1.2)
            C.ok(f"{tag}: restrictor engaged: opens about 100 mm and no further", O()[f"{P}_{s}.open"] and 0.03 < q(m, d, f"{P}_{s}") < 0.2, f"{q(m, d, f'{P}_{s}'):.3f}")
            push(w, f"{P}_{s}", -f_open, 1.2)
            w.advance(steps(0.4, w.dt))
            push(w, f"{P}_{rest}", 0.5 if not slide else 0.5, 0.4)
            w.advance(steps(0.6, w.dt))
            C.ok(f"{tag}: restrictor folded and stays folded", O()[f"{P}_{rest}.label"] == "folded" and O()[f"{P}_{rest}.settled"], f"{q(m, d, f'{P}_{rest}'):.3f}")
        n0 = O()[f"{P}_{s}.open_count"]
        push(w, f"{P}_{s}", f_open, 1.5)
        C.ok(f"{tag}: unlocked{' and folded' if rest else ''}: opens wide", O()[f"{P}_{s}.open"] and q(m, d, f"{P}_{s}") > far and O()[f"{P}_{s}.open_count"] == n0 + 1,
             f"{q(m, d, f'{P}_{s}'):.3f}")
        push(w, f"{P}_{s}", -f_open, 4.0)              # the big S03 foyer sash is still swinging out when the opening push ends
        w.advance(steps(0.6, w.dt))
        if rest:
            push(w, f"{P}_{rest}", -0.5, 0.4)
            w.advance(steps(0.6, w.dt))
        push(w, f"{P}_{lock}", f_lock, 0.3)
        w.advance(steps(0.6, w.dt))
        C.ok(f"{tag}: pushed shut, restrictor back, locked again", not O()[f"{P}_{s}.open"] and O()[f"{P}_{lock}.label"] == "locked"
             and (rest is None or O()[f"{P}_{rest}.label"] == "engaged"), f"{q(m, d, f'{P}_{s}'):.4f} lock {q(m, d, f'{P}_{lock}'):.4f}")
        push(w, f"{P}_{lock}", -f_lock, 0.3)
        w.advance(steps(0.6, w.dt))
a = Asset("window_sliding")
frag = a.body_xml(pos=(0, 0, 1.0), prefix="window")
m, d = build(frag, angle="degree", asset=a.asset_xml, contact=a.contact_xml())
C.ok("S01 window_sliding: nothing added (S01 reads it already)", [b["name"] for b, _ in bindings_window(m, "window")] == [])
C.done()

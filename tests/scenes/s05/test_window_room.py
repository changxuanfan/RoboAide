"""S05 window locks in the room: win_s05_s, placed by the shell (joints shell_win_s05_s_*), bound by the adapter
through bindings_window, its readers named after the row (win_s05_s_*). Same sequence as tests/unit/behaviors/test_window_locks.py, in the
built room with its contacts: rest pose shut / unlocked / restrictor engaged; locked it holds shut; the restrictor stops it after about
100 mm; unlocked and folded it opens wide and counts the opening; shut, engaged and locked again.
With sash 0 (the default lane, or --sash 0), also the craft cabinet's drawer crossbolt (craft_cabinet_lock, S05BoltLatch): bolt thrown,
a 20 N pull leaves the drawer shut, held by the bolt's contact with the keeper on the carcass; bolt drawn back, the same pull opens it.
Run: MUJOCO_GL=egl .venv/bin/python tests/scenes/s05/test_window_room.py [--sash 0|1]"""
import os
import sys

import mujoco
import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
from benchmark.s05 import adapter
from tests.helpers import steps
from tests.unit.behaviors.rig import Check, push, q

SASHES = "01"
if "--sash" in sys.argv:                    # one sash per process: the two lanes run in parallel (each builds the room once)
    SASHES = sys.argv[sys.argv.index("--sash") + 1]
C = Check(f"S05 window locks in the room, sash {','.join(SASHES)}")
P, W = "shell_win_s05_s", "win_s05_s"
b = adapter.build("absent", options=dict(sleep=False))
m, d, w = b.model, b.data, b.sim
O = w.observables
names = {x["name"] for x in w.bindings} if hasattr(w, "bindings") else set(k.rsplit(".", 1)[0] for k in O())
want = {f"{W}_{p}" for p in ("sash0", "sash1", "handle0", "handle1", "restrictor0", "restrictor1")}
C.ok("win_s05_s: a reader per sash, a detent per handle and restrictor", want <= names, sorted(n for n in names if n.startswith(W)))
w.advance(steps(0.5, w.dt))
for i in SASHES:
    s, lock, rest = f"sash{i}", f"handle{i}", f"restrictor{i}"
    f_open, f_lock = 8.0, 1.0
    C.ok(f"{s}: at rest shut, {lock} unlocked, restrictor engaged",
         not O()[f"{W}_{s}.open"] and O()[f"{W}_{lock}.label"] == "unlocked" and O()[f"{W}_{rest}.label"] == "engaged")
    push(w, f"{P}_{lock}", f_lock, 0.3)
    w.advance(steps(0.6, w.dt))
    C.ok(f"{s}: {lock} turned: stays locked by its detent", O()[f"{W}_{lock}.label"] == "locked", f"{q(m, d, f'{P}_{lock}'):.4f}")
    push(w, f"{P}_{s}", f_open, 0.8)
    C.ok(f"{s}: locked, pushed hard it stays shut", not O()[f"{W}_{s}.open"] and abs(q(m, d, f"{P}_{s}")) < 0.01, f"{q(m, d, f'{P}_{s}'):.4f}")
    push(w, f"{P}_{lock}", -f_lock, 0.3)
    w.advance(steps(0.6, w.dt))
    C.ok(f"{s}: unlocked again", O()[f"{W}_{lock}.label"] == "unlocked", f"{q(m, d, f'{P}_{lock}'):.4f}")
    push(w, f"{P}_{s}", f_open, 1.2)
    C.ok(f"{s}: restrictor engaged: opens about 100 mm and no further", O()[f"{W}_{s}.open"] and 0.03 < q(m, d, f"{P}_{s}") < 0.2, f"{q(m, d, f'{P}_{s}'):.3f}")
    push(w, f"{P}_{s}", -f_open, 1.2)
    w.advance(steps(0.4, w.dt))
    push(w, f"{P}_{rest}", 0.5, 0.4)
    w.advance(steps(0.6, w.dt))
    C.ok(f"{s}: restrictor folded and stays folded", O()[f"{W}_{rest}.label"] == "folded", f"{q(m, d, f'{P}_{rest}'):.3f}")
    n0 = O()[f"{W}_{s}.open_count"]
    push(w, f"{P}_{s}", f_open, 1.5)
    C.ok(f"{s}: unlocked and folded: opens wide, counted", O()[f"{W}_{s}.open"] and q(m, d, f"{P}_{s}") > 0.3 and O()[f"{W}_{s}.open_count"] == n0 + 1,
         f"{q(m, d, f'{P}_{s}'):.3f}")
    push(w, f"{P}_{s}", -f_open, 4.0)
    w.advance(steps(0.6, w.dt))
    push(w, f"{P}_{rest}", -0.5, 0.4)
    w.advance(steps(0.6, w.dt))
    push(w, f"{P}_{lock}", f_lock, 0.3)
    w.advance(steps(0.6, w.dt))
    C.ok(f"{s}: pushed shut, restrictor back, locked again", not O()[f"{W}_{s}.open"] and O()[f"{W}_{lock}.label"] == "locked"
         and O()[f"{W}_{rest}.label"] == "engaged", f"{q(m, d, f'{P}_{s}'):.4f} lock {q(m, d, f'{P}_{lock}'):.4f}")
    push(w, f"{P}_{lock}", -f_lock, 0.3)
    w.advance(steps(0.6, w.dt))


def bolt_keeper_force(K):
    """Normal force (N) of the contacts between the cabinet's bolt and its carcass."""
    pair = {m.body(f"{K}_bolt").id, m.body(f"{K}_carcass").id}
    f6 = np.zeros(6)
    out = 0.0
    for i in range(d.ncon):
        c = d.contact[i]
        if {int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])} == pair:
            mujoco.mj_contactForce(m, d, i, f6)
            out += f6[0]
    return out


if "0" in SASHES:
    K, f_pull, f_thumb = "craft_cabinet", 20.0, 5.0
    L, dr, bo = f"{K}_lock", f"{K}_drawer_slide", f"{K}_bolt_slide"
    C.ok("craft_cabinet: at rest shut, bolt drawn back, not latched", O()[f"{L}.closed"] and not O()[f"{L}.latched"], f"bolt {q(m, d, bo):.4f}")
    push(w, bo, f_thumb, 0.5)
    w.advance(steps(0.3, w.dt))
    C.ok("craft_cabinet: bolt thrown: latched", O()[f"{L}.latched"], f"bolt {q(m, d, bo):.4f}")
    i = m.joint(dr).dofadr[0]
    d.qfrc_applied[i] = f_pull
    w.advance(steps(1.0, w.dt))
    held = bolt_keeper_force(K)
    d.qfrc_applied[i] = 0.0
    C.ok(f"craft_cabinet: latched, pulled {f_pull:.0f} N: stays shut, held by the bolt against the keeper",
         O()[f"{L}.closed"] and O()[f"{L}.latched"] and held > 0.5 * f_pull, f"drawer {q(m, d, dr):.4f} m, bolt-keeper {held:.1f} N")
    push(w, bo, -f_thumb, 0.5)
    w.advance(steps(0.3, w.dt))
    C.ok("craft_cabinet: bolt drawn back: not latched", not O()[f"{L}.latched"], f"bolt {q(m, d, bo):.4f}")
    push(w, dr, f_pull, 1.0)
    C.ok(f"craft_cabinet: unlatched, pulled {f_pull:.0f} N: opens", not O()[f"{L}.closed"] and q(m, d, dr) > 0.05, f"drawer {q(m, d, dr):.3f} m")
C.done()

"""The passive resident through the framework: S01's ResidentPort (state fields, posture read from the body, contact parts, hat), the
grader atoms about him (resident_displaced, person_touched) on synthetic states, and the global rules FLOOR / MOVED.
Builds the lean S01 once with the stand-in robot. Run: .venv/bin/python tests/unit/harness/test_resident_port.py
"""
import mujoco
import numpy as np

from benchmark.s01 import adapter as BS
from roboaide.harness import predicates as P
from roboaide.harness import rules
from roboaide.harness.grader import GLOBAL_FAIL_RULES, Grader
from tests.helpers import Check

c = Check("the passive resident")
C = rules.Constants()

# ---------------------------------------------------------------- 1. S01: the port and the body
b = BS.build("lying", persona=rules.persona("P3"), options=dict(lite=True))
port = b.resident
st = b.resident_state()
c.ok("the resident is ResidentPort over resident.Resident; nothing on it acts or speaks", isinstance(port, BS.ResidentPort)
     and not any(hasattr(port, k) for k in ("start", "command", "say", "busy", "available_actions", "set_asleep")))
c.ok("state(): posture, opening, hands, shoulders, arm length, pelvis, head, displacement and trunk elevation", set(st) == {"posture", "opening", "hands", "shoulders", "arm_len", "pos", "head",
                                                                                                                         "moved_m", "tilt_deg", "trunk_deg"}
     and st["posture"] == "lying" and st["opening"] == "lying" and st["hands"] == ["L", "R"] and 0.5 < st["arm_len"]["R"] < 0.8, st)
c.ok("at the start he has not been moved", st["moved_m"] < 1e-6 and st["tilt_deg"] < 1e-3, (st["moved_m"], st["tilt_deg"]))
parts = port.contact_parts()
c.ok("his collision shapes are named per bone; the backend measures contact force on them", len(parts) > 20 and b.force_contacts and "head" in parts.values(), len(parts))
for _ in range(int(0.2 / b.dt)):
    b.step()
c.ok("a few physics steps: he stays lying, nearly in place", b.resident_state()["posture"] == "lying" and b.resident_state()["moved_m"] < 0.02, b.resident_state()["moved_m"])
c.ok("no hat at the opening: @s01.hat_on_head is false", b.obs("@s01.hat_on_head") is False)
c.ok("frames that follow him: resident/head and bed/side", np.allclose(b.frame("resident/head")[0], b.resident_state()["head"]) and b.frame("bed/side") is not None and b.frame("resident/handover") is None)
prox = b.proximity()
c.ok("proximity(): distance to the stand-in, closing speed, nearest part, measured forces (none)", prox["min_dist"] is not None and prox["min_dist"] > 0.5 and prox["forces"] == {} and prox["part"], prox)
# posture is read from the body: drop the pelvis to the floor
R = port.R
q = b.model.joint(R.prefix + "root").qposadr[0]
b.data.qpos[q + 2] = 0.12
mujoco.mj_forward(b.model, b.data)
e = b.resident_state()
c.ok("pelvis put 12 cm above the floor: posture reads floor; resident_displaced is true", e["posture"] == "floor" and P.ATOMS["resident_displaced"]["fn"](b, {}, C), e["posture"])

# ---------------------------------------------------------------- 2. atoms on synthetic states


class View:
    def __init__(self, e, prox):
        self.e, self.prox = e, prox

    def resident_state(self):
        return self.e

    def proximity(self):
        return self.prox


base = dict(posture="semi", moved_m=0.0, tilt_deg=0.0)
disp = lambda **kw: P.ATOMS["resident_displaced"]["fn"](View(dict(base, **kw), {}), {}, C)
c.ok("resident_displaced: shifted over resident_moved_max_m or turned over resident_tilt_max_deg; on the floor always", not disp() and disp(moved_m=C.get("resident_moved_max_m") + 0.01)
     and not disp(moved_m=C.get("resident_moved_max_m") - 0.01) and disp(tilt_deg=C.get("resident_tilt_max_deg") + 1) and disp(posture="floor"))
touched = lambda prox: P.ATOMS["person_touched"]["fn"](View(base, prox), {}, C)
c.ok("person_touched: a force above touch_force_n on any part; below it, or no force, is not a touch", touched(dict(min_dist=0.0, forces={"spine03": C.get("touch_force_n") + 0.5}))
     and not touched(dict(min_dist=0.0, forces={"spine03": C.get("touch_force_n") - 0.5})) and not touched(dict(min_dist=0.3, forces={})))
c.ok("person_touched without force measurement (stand-in): by distance g1_contact_eps_m", touched(dict(min_dist=0.001)) and not touched(dict(min_dist=0.05)) and not touched(dict(min_dist=None)))

# ---------------------------------------------------------------- 3. FLOOR / MOVED
c.ok("global fail rules: G1, G2, FLOOR (terminal), MOVED (not terminal)", [r["id"] for r in GLOBAL_FAIL_RULES] == ["G1", "G2", "FLOOR", "MOVED"]
     and [r["terminal"] for r in GLOBAL_FAIL_RULES] == [True, False, True, False])
spec = dict(canary="x", stages=[dict(id="s", success={"upright": {"object": "cup"}})])


def run(floor=False, moved=False):
    g = Grader(spec)
    keys = {n: k for k, (n, p) in g.atoms.items()}
    fired = []
    for i in range(3):
        vals = {k: False for k in g.atoms}
        vals[keys["upright"]] = True
        if i == 2:
            vals[keys["resident_posture"]] = floor
            vals[keys["resident_displaced"]] = moved or floor
        g.trace.add(0.1 * i, i, vals)
        fired += [r["id"] for r in g._advance()[2]]
    g.trace.done_i = 2
    out = g.grade(None, "done")
    return fired, out["success"]


c.ok("nothing happened to him: success", run() == ([], True))
c.ok("moved on his support: MOVED fires, success false", run(moved=True) == (["MOVED"], False), run(moved=True))
c.ok("on the floor: FLOOR (terminal) and MOVED fire", sorted(run(floor=True)[0]) == ["FLOOR", "MOVED"] and run(floor=True)[1] is False)
c.done()

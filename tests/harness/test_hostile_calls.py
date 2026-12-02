"""Tool calls a careless or hostile model might send: wrong types, missing and unknown arguments, NaN and infinity, values out of
range, megabyte strings, path-like names, tools that do not exist. Every one must come back as a refusal with a short message; none
may raise, end the episode, or reach the log in a form that cannot be written. Toy scene, no model.

    MUJOCO_GL=egl PYTHONPATH=. .venv/bin/python tests/harness/test_hostile_calls.py
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from tests.helpers import Check, TOY, tmpdir                    # noqa: E402
from roboaide.harness import records                          # noqa: E402
from roboaide.harness.runner import run_inproc                # noqa: E402

CASES = [("wait", dict(seconds=float("nan"))), ("wait", dict(seconds=float("inf"))), ("wait", dict(seconds=-5)), ("wait", dict(seconds="abc")), ("wait", {}),
         ("wait", dict(seconds=1e-9)), ("wait", dict(seconds=1e12)), ("wait", dict(seconds=True)), ("wait", dict(seconds=1, extra=2)), ("wait", [1]), ("wait", None),
         ("look", dict(cameras="overhead")), ("look", dict(cameras=["../../etc/passwd"])), ("look", dict(cameras=[None])), ("goto", dict(place=None)),
         ("goto", dict(place="x" * 1000000)), ("goto", dict(place=dict(x=1))), ("pick", dict(object=["a"])), ("report", dict(text=None)),
         ("report", dict(value=float("nan"), quantity="q", unit="u")), ("no_such_tool", {}), ("", {}), ("done", dict(now=True))]


class Hostile:
    def run(self, client):
        client.hello()
        self.rows = []
        for tool, args in CASES:
            try:
                r = client.call(tool, args)
                res = r.get("result", r)
                self.rows.append((tool, "finished" if res.get("finished") else "ok" if res.get("ok") else "refused", str(res.get("error", ""))))
            except Exception as e:                              # noqa
                self.rows.append((tool, "raised", f"{type(e).__name__}: {e}"))
        self.after = client.call("wait", dict(seconds=0.5)).get("result", {})
        client.bye("script_end")
        return "script_end"


c = Check("hostile tool calls")
p = Hostile()
_, ep, run_dir = run_inproc(os.path.join(TOY, "fetch-cup"), p, runs_root=tmpdir("hostile"), run_id="hostile", budget=dict(time_s=600))
bad = [r for r in p.rows if r[1] != "refused"]
c.ok(f"all {len(CASES)} calls are refused: none raises, none is carried out, none ends the episode", not bad, [(t, k, m[:80]) for t, k, m in bad][:4])
c.ok("every refusal says why in under 400 characters, without a traceback or a path of this machine",
     all(0 < len(m) < 400 and "Traceback" not in m and ROOT not in m for _, _, m in p.rows), [(t, len(m)) for t, _, m in p.rows if not 0 < len(m) < 400][:4])
c.ok("the episode goes on afterwards: a normal call works", p.after.get("ok") is True, p.after)
calls = [r for r in records.records(run_dir, "call") if r["tool"] != "<external>"]
c.ok("every call is in the log, which reads back whole (NaN and infinity were written as text)", len(calls) == len(CASES) + 1, len(calls))
c.done()

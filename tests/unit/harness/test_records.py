"""The episode records: log, motion, checkpoints, sealing. Each test damages a file the way a killed process or a bad disk would.

    PYTHONPATH=. .venv/bin/python tests/unit/harness/test_records.py
"""
import json
import os
import tarfile
import tempfile

import numpy as np

from roboaide.harness import records
from tests.helpers import Check

check = Check("run records")
ok = check.ok


def raises(what, exc, fn):
    try:
        fn()
    except exc:
        ok(what, True)
        return
    ok(what, False, "no error")


with tempfile.TemporaryDirectory() as tmp:
    # ------------------------------------------------------------------ log
    p = os.path.join(tmp, "log.jsonl")
    log = records.Log(p)
    recs = [dict(kind="call", n=i, text="the resident says: “water”\nsecond line" if i == 3 else "ok", t=i * 0.5) for i in range(50)]
    for r in recs:
        log.append(r)
    log.close()
    ok("log: what was written is read back, in order", list(records.read_log(tmp)) == recs)
    ok("log: every line is plain JSON with the record under `rec`", all(json.loads(l)["rec"] == r for l, r in zip(open(p, encoding="utf-8"), recs)))
    size = os.path.getsize(p)
    with open(p, "ab") as f:
        f.write(b'{"crc":"00000000","rec":{"kind":"call","n":50,"te')          # a process killed in the middle of a write
    ok("log: a reader stops before a torn last line", list(records.read_log(tmp)) == recs)
    log = records.Log(p)
    ok("log: opening for append cuts the torn tail off", log.repaired > 0 and os.path.getsize(p) == size and log.count == 50)
    log.append(dict(kind="resume", n=50))
    log.close()
    ok("log: appending continues after the repair", [r["n"] for r in records.read_log(tmp)] == list(range(51)))
    data = bytearray(open(p, "rb").read())
    lines = bytes(data).split(b"\n")
    off = sum(len(l) + 1 for l in lines[:20]) + 30
    data[off] ^= 0x01                                                           # one flipped bit in line 20
    open(p, "wb").write(bytes(data))
    ok("log: a flipped bit is caught by the checksum; reading stops there", len(list(records.read_log(tmp))) == 20)
    raises("log: NaN is refused (it is not JSON)", ValueError, lambda: records.Log(os.path.join(tmp, "x.jsonl")).append(dict(v=float("nan"))))

    # ------------------------------------------------------------------ motion
    rng = np.random.default_rng(0)
    n, steps, dt = 400, 3000, 0.002                                              # 6 simulated seconds at 500 Hz
    walk = np.cumsum(rng.normal(0, 2e-5, (steps, n)), axis=0)                    # slow drift of every entry ...
    walk[:, 300:] = 0.0                                                          # ... except 100 that never move
    walk[:, :5] += np.linspace(0, 1.5, steps)[:, None]                           # and 5 that travel 1.5 m
    truth = {}
    for tier in ("compact", "fine"):
        d = os.path.join(tmp, tier)
        os.makedirs(d)
        w = records.MotionWriter(os.path.join(d, "motion.bin"), n, tier, layout="test")
        for i in range(steps):
            if w.add(i * dt, walk[i]):
                truth[(tier, round(i * dt, 6))] = walk[i].copy()
        w.close()
        head, frames = records.read_motion(d)
        frames = list(frames)
        eps = records.TIERS[tier]["eps"]
        err = max(float(np.abs(v - truth[(tier, round(t, 6))]).max()) for t, v in frames)
        fps = len(frames) / (steps * dt)
        ok(f"motion {tier}: about {records.TIERS[tier]['fps']:.0f} frames per simulated second", abs(fps - records.TIERS[tier]["fps"]) < 1.0, f"{fps:.2f}")
        if tier == "compact":
            ok("motion compact: every reconstructed value is within the 0.1 mm threshold of the truth (errors do not accumulate)", err <= eps + 1e-6, f"{err:.2e}")
        else:
            ok("motion fine: lossless", err == 0.0, f"{err:.2e}")
    a, b = (os.path.getsize(os.path.join(tmp, t, "motion.bin")) for t in ("compact", "fine"))
    ok("motion: the compact tier is much smaller than the fine one on the same motion", a * 5 < b, f"{a} vs {b}")

    d = os.path.join(tmp, "compact")
    p = os.path.join(d, "motion.bin")
    whole = len(list(records.read_motion(d)[1]))
    size = os.path.getsize(p)
    with open(p, "ab") as f:
        f.write(b"GRMF\x02\x40\x00\x00\x00half a frame")
    ok("motion: a reader stops before a torn frame", len(list(records.read_motion(d)[1])) == whole)
    w = records.MotionWriter(p, n, "compact", layout="test")
    ok("motion: opening for append cuts the torn frame off", w.repaired > 0 and os.path.getsize(p) == size)
    t0 = steps * dt
    last = walk[-1].copy()
    last[7] += 0.01
    w.add(t0, last)
    w.close()
    t, v = list(records.read_motion(d)[1])[-1]
    ok("motion: a continued file carries on from the last written values", abs(t - t0) < 1e-9 and abs(v[7] - last[7]) < 2e-4 and abs(v[350]) == 0.0)
    raises("motion: continuing with another vector length is refused", ValueError, lambda: records.MotionWriter(p, n + 1, "compact", layout="test"))
    raises("motion: continuing with another tier is refused", ValueError, lambda: records.MotionWriter(p, n, "fine", layout="test"))

    d = os.path.join(tmp, "keys")
    os.makedirs(d)
    w = records.MotionWriter(os.path.join(d, "motion.bin"), 3, "compact")
    for i in range(0, 1300, 50):                                                  # 21.7 simulated minutes, one offer every 50 s
        w.add(float(i), [i * 1e-3, 0.0, 1.0])
    w.close()
    kinds = [k for k, _, _ in records._frames(open(os.path.join(d, "motion.bin"), "rb"))]
    ok("motion: a full frame at the start and every 10 simulated minutes", kinds.count(1) == 3 and kinds[1] == 1, str(kinds))

    # ------------------------------------------------------------------ checkpoints
    d = os.path.join(tmp, "cp")
    os.makedirs(d)
    ok("checkpoint: none yet", records.read_checkpoint(d) == (None, None))
    records.write_checkpoint(d, b"state-1" * 1000)
    records.write_checkpoint(d, b"state-2" * 1000)
    records.write_checkpoint(d, b"state-3" * 1000)
    ok("checkpoint: the newest is read; exactly two files are kept", records.read_checkpoint(d) == (b"state-3" * 1000, "newest") and sorted(os.listdir(d)) == ["checkpoint.bin", "checkpoint.prev.bin"])
    with open(os.path.join(d, "checkpoint.bin"), "r+b") as f:
        f.seek(100)
        f.write(b"\x00\x00\x00")
    ok("checkpoint: when the newest is damaged the previous one is used, and the caller is told", records.read_checkpoint(d) == (b"state-2" * 1000, "previous"))
    open(os.path.join(d, "checkpoint.bin.tmp"), "wb").write(b"GRCP half written")                 # killed while writing a new one
    ok("checkpoint: a half-written new checkpoint does not hide the whole ones", records.read_checkpoint(d)[1] == "previous")
    with open(os.path.join(d, "checkpoint.prev.bin"), "r+b") as f:
        f.truncate(50)
    ok("checkpoint: both damaged -> none (the caller must not guess)", records.read_checkpoint(d) == (None, None))

    # ------------------------------------------------------------------ sealing
    ep = os.path.join(tmp, "runs", "fetch-cup__g1__opus__00")
    os.makedirs(os.path.join(ep, "model_session"))
    os.makedirs(os.path.join(ep, "workspace", "notes"))
    log = records.Log(os.path.join(ep, "log.jsonl"))
    for r in recs:
        log.append(r)
    log.close()
    w = records.MotionWriter(os.path.join(ep, "motion.bin"), n, "compact")
    for i in range(0, steps, 10):
        w.add(i * dt, walk[i])
    w.close()
    motion_before = [(t, v.tobytes()) for t, v in records.read_motion(ep)[1]]
    records.write_checkpoint(ep, b"x" * 5000)
    records.write_checkpoint(ep, b"y" * 5000)
    json.dump(dict(task="fetch-cup"), open(os.path.join(ep, "manifest.json"), "w"))
    open(os.path.join(ep, "model_session", "session.jsonl"), "w").write('{"type":"user","text":"hello"}\n')
    open(os.path.join(ep, "workspace", "notes", "plan.txt"), "w").write("step 1\n")
    raises("seal: an unfinished episode (no result.json) is refused", records.SealError, lambda: records.seal(ep))
    json.dump(dict(success=True), open(os.path.join(ep, "result.json"), "w"))
    tar = records.seal(ep)
    names = sorted(tarfile.open(tar).getnames())
    ok("seal: one file; log and motion are compressed inside; checkpoints are left out",
       names == ["log.jsonl.gz", "manifest.json", "model_session/session.jsonl", "motion.bin.gz", "result.json", "workspace/notes/plan.txt"], str(names))
    ok("seal: the sealed file holds the same content as the folder", records.check_sealed(ep, tar))
    ok("seal: the log is read straight from the sealed file", list(records.read_log(tar)) == recs)
    ok("seal: the motion is read straight from the sealed file", [(t, v.tobytes()) for t, v in records.read_motion(tar)[1]] == motion_before)
    open(os.path.join(ep, "workspace", "notes", "plan.txt"), "w").write("step 2\n")
    ok("seal: a later change of the folder is noticed by the check", not records.check_sealed(ep, tar))
    for what, rel, content in (("a credential file by name", "model_session/.credentials.json", "{}"),
                               ("a key-like string inside any file", "workspace/notes/env.txt", "ANTHROPIC_API_KEY=sk-ant-" + "a1B2" * 12 + "\n"),
                               ("a private key", "workspace/id_ed25519", "x"),
                               ("an access token in a session file", "model_session/state.json", '{"accessToken": "' + "Zx9" * 12 + '"}')):
        path = os.path.join(ep, rel)
        open(path, "w").write(content)
        raises(f"seal: refused when the folder holds {what}", records.SealError, lambda: records.seal(ep, out=os.path.join(tmp, "x.tar")))
        os.unlink(path)
    os.symlink("/etc/hostname", os.path.join(ep, "workspace", "out"))
    raises("seal: refused when a link points outside the episode folder", records.SealError, lambda: records.seal(ep, out=os.path.join(tmp, "x.tar")))
    os.unlink(os.path.join(ep, "workspace", "out"))
    ok("seal: a refused seal leaves no file behind", not os.path.exists(os.path.join(tmp, "x.tar")) and not [f for f in os.listdir(tmp) if f.endswith(".tmp")])

check.done()

"""Pre-warming the render process (roboaide/render/blender.py wait=False, render(wait=False); agent_view.AgentView.prewarm,
BlenderImages.prewarm): the client returns at once while the scene loads, the process never stalls on its own output, queued
requests are waited for in order before the next one, ready / idle never block, close does not hang on a queued frame, a
warm-up waits for the scene to load and still goes first if an image is asked for before that, and prewarm reads the simulation's
data without changing it. A stand-in render process (no Blender needed) plays the protocol.
Run: .venv/bin/python tests/unit/render/test_prewarm.py"""
import json
import os
import sys
import tempfile
import textwrap
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "tests"))
from tests.helpers import Check

# the stand-in: prints 300 kB before it is ready (a pipe holds 64 kB: unread, the old client would have stalled it), then answers
# every frame request after RENDER_S, writing each view's file, and logs the requests it got
FAKE = textwrap.dedent('''
    import json, os, sys, time
    from PIL import Image
    d = sys.argv[1]
    log = open(os.path.join(d, "requests.jsonl"), "a")
    time.sleep(float(os.environ.get("FAKE_LOAD_S", "1.0")))
    for i in range(3000):
        print("loading model %05d " % i + "x" * 90)
    print("@@STAT", json.dumps(dict(startup=1.0)), flush=True)
    print("@@READY", flush=True)
    for line in sys.stdin:
        req = json.loads(line)
        if req.get("quit"):
            break
        req["frame_exists"] = bool(req.get("frame")) and os.path.exists(req["frame"])
        req["t"] = time.time()
        log.write(json.dumps(req) + "\\n"); log.flush()
        time.sleep(float(os.environ.get("FAKE_RENDER_S", "0.5")))
        for v in req.get("views") or [dict(out=req.get("out"))]:
            g = 120 if float((req.get("settings") or {}).get("exposure") or 0.0) > 0.5 else 60    # dark until exposed up
            Image.new("RGB", tuple(req.get("res") or (64, 48)), (g, g, g)).save(v["out"], "JPEG")
        print("@@STAT", json.dumps(dict(t_total=0.5)), flush=True)
        print("@@DONE", (req.get("views") or [req])[-1]["out"], flush=True)
''')

XML = """<mujoco><worldbody><light pos="0 0 3"/><camera name="c" pos="0 -2 1" xyaxes="1 0 0 0 0.5 1"/>
<body name="b" pos="0 0 0.5"><freejoint/><geom type="box" size="0.1 0.1 0.1" rgba="0.8 0.2 0.2 1"/></body>
<geom type="plane" size="2 2 0.1"/></worldbody></mujoco>"""


def noexp(settings):
    """The settings without the exposure (auto exposure changes it per image; an exposure change alone does not resync the scene)."""
    return {k: v for k, v in settings.items() if k != "exposure"}


def requests(d):
    p = os.path.join(d, "requests.jsonl")
    return [json.loads(x) for x in open(p)] if os.path.exists(p) else []


def main():
    c = Check("render process pre-warming")
    import mujoco
    import numpy as np

    from roboaide.render import agent_view, blender
    tmp = tempfile.mkdtemp(prefix="prewarm_")
    fake = os.path.join(tmp, "fake_worker.py")
    open(fake, "w").write(FAKE)
    blender.WORKER = fake
    m = mujoco.MjModel.from_xml_string(XML)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)

    # --- BlenderRenderer: wait=False, ready, queued frame, order, close
    t = time.time()
    br = blender.BlenderRenderer(m, {}, workdir=os.path.join(tmp, "br"), wait=False)
    c.ok("wait=False returns before the scene has loaded", time.time() - t < 0.8 and not br.ready, round(time.time() - t, 2))
    t_end = time.time() + 15
    while not br.ready and time.time() < t_end:
        time.sleep(0.05)
    c.ok("the scene loads with nobody reading (300 kB of output before @@READY do not stall it)", br.ready, round(time.time() - t, 2))
    cam = dict(pos=[0, -2, 1], mat=np.eye(3).ravel().tolist(), fovy=60.0)
    out0 = os.path.join(tmp, "warm.jpg")
    t = time.time()
    r = br.render(d, cam, out0, res=(64, 48), samples=1, wait=False)
    c.ok("render(wait=False) returns None at once", r is None and time.time() - t < 0.3, round(time.time() - t, 2))
    c.ok("a queued frame leaves the process busy (idle is False, never blocks)", not br.idle)
    frames = [x for x in os.listdir(br.dir) if x.startswith("frame")]
    c.ok("the queued frame's pose file stays until the process has read it", len(frames) == 1, frames)
    out1 = os.path.join(tmp, "one.jpg")
    w = br.render(d, cam, out1, res=(64, 48), samples=1)
    reqs = requests(br.dir)
    c.ok("the next render waits for the queued one first, in order, and each saw its pose file",
         [q.get("out") for q in reqs] == [out0, out1] and all(q["frame_exists"] for q in reqs) and os.path.exists(out0) and os.path.exists(out1),
         [(q.get("out"), q["frame_exists"]) for q in reqs])
    c.ok("after it nothing is queued: idle, pose files removed, timings of the start kept",
         br.idle and not [x for x in os.listdir(br.dir) if x.startswith("frame")] and br.startup_stat.get("startup") == 1.0 and w > 0,
         (br.idle, os.listdir(br.dir), br.startup_stat))
    br.render(d, cam, out0, res=(64, 48), samples=1, wait=False)
    t = time.time()
    br.close()
    c.ok("close with a queued frame does not wait for it", time.time() - t < 3 and br.proc.poll() is not None, round(time.time() - t, 2))

    # --- AgentView.prewarm / BlenderImages.prewarm: the preset's size and settings, data untouched
    class B:
        pass
    b = B()
    b.model, b.data = m, d
    d.qvel[:] = 0.3
    mujoco.mj_forward(m, d)
    before = {k: np.copy(getattr(d, k)) for k in ("qpos", "qvel", "qacc", "act", "ctrl", "xpos", "xmat", "geom_xpos", "cam_xpos", "sensordata")}
    t_before = d.time
    im = agent_view.BlenderImages(look={})
    t = time.time()
    im.prewarm(b)
    c.ok("BlenderImages.prewarm returns at once and is not ready yet", time.time() - t < 1.0 and not im.ready, round(time.time() - t, 2))
    av = im.av
    c.ok("prewarm leaves the simulation's data as it was", d.time == t_before and all(np.array_equal(before[k], getattr(d, k)) for k in before),
         [k for k in before if not np.array_equal(before[k], getattr(d, k))])
    im.prewarm(b)
    c.ok("a second prewarm for the same model starts nothing new", im.av is av)
    t_end = time.time() + 15
    while not im.ready and time.time() < t_end:
        time.sleep(0.05)
    c.ok("ready once the scene is loaded and the warm-up frame finished", im.ready)
    jpg = im.render(b, dict(mj_camera="c"), None)
    reqs = requests(av.br.dir)
    size = list(agent_view.presets.AGENT["res"])
    c.ok("the warm-up frame used the size and the settings of the first image (no scene resync between them)",
         len(reqs) >= 2 and reqs[0]["res"] == reqs[1]["res"] == size and noexp(reqs[0]["settings"]) == noexp(reqs[1]["settings"]),
         [(q["res"], q["settings"]) for q in reqs])
    c.ok("the first image comes back as usual", jpg.startswith(b"\xff\xd8"), jpg[:8])
    c.ok("without the camera named at prewarm, a dark first image is rendered twice (auto exposure)", [x[2] for x in av.last_ae] == [2], av.last_ae)
    im.close()

    # --- prewarm with the cameras: their exposure is measured on the warm-up, the first image is rendered once
    im = agent_view.BlenderImages(look={})
    im.prewarm(b, cams=[dict(mj_camera="c")])
    c.ok("the warm-up is held back while the scene loads (nothing sent yet)", im.av.br._held is not None and im.av.br._n_sent == 0)
    t_end = time.time() + 15
    while not im.ready and time.time() < t_end:
        time.sleep(0.05)
    jpg = im.render(b, dict(mj_camera="c"), None)
    reqs = requests(im.av.br.dir)
    c.ok("with the camera named, the warm-up rendered it and the first image is rendered once, already exposed",
         len(reqs) == 2 and [x[2] for x in im.av.last_ae] == [1] and im.av.last_ae[0][0] > 0.5, (len(reqs), im.av.last_ae))
    im.close()

    # --- an image asked for before the scene has loaded: the warm-up still goes first, so the image is exposed exactly as when the
    # scene had loaded in time (the images must not depend on how fast the scene loads)
    im = agent_view.BlenderImages(look={})
    im.prewarm(b, cams=[dict(mj_camera="c")])
    br = im.av.br
    c.ok("the warm-up is held back while the scene loads", br._held is not None and br._n_sent == 0)
    jpg = im.render(b, dict(mj_camera="c"), None)
    reqs = requests(br.dir)
    outs = [v["out"] for q in reqs for v in q.get("views") or []]
    c.ok("an image asked for while the scene loads: the warm-up is rendered first, the image once, already exposed (as when loaded in time)",
         jpg.startswith(b"\xff\xd8") and len(reqs) == 2 and "prewarm" in outs[0] and br._held is None
         and [x[2] for x in im.av.last_ae] == [1] and im.av.last_ae[0][0] > 0.5, (len(reqs), im.av.last_ae, outs))
    c.ok("the warm-up's pose file is removed and nothing is left queued", br.idle and not [x for x in os.listdir(br.dir) if x.startswith("frame")],
         os.listdir(br.dir))
    im.close()
    c.done()


if __name__ == "__main__":
    main()

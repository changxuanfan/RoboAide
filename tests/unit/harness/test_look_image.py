"""The pictures `look` gives follow the robot's view preset (presets.AGENT: 854 x 480 for a 16:9 camera, JPEG quality
85): the observation sizes, the camera table's long side and every robot camera's picture are taken from it, and a picture really
saved by the harness (observe.Cameras.shoot, MuJoCo image back end, Stretch 3 in an empty room) has that size and that quality.
The Stretch 3's head camera is mounted on its side: its picture is given upright, 480 x 854.
Run: PYTHONPATH=. .venv/bin/python tests/unit/harness/test_look_image.py"""
import io
import os
import tempfile
import types

from PIL import Image

from roboaide.harness import observe
from roboaide.render import presets
from roboaide.robots import cameras, interface, tool_layer
from tests.helpers import Check

c = Check("look_image")
W, H = presets.AGENT["res"]
Q = presets.AGENT["jpeg_quality"]
c.ok("the robot's view preset is 854 x 480, JPEG quality 85", (W, H, Q) == (854, 480, 85), (W, H, Q))
c.ok("the harness takes its sizes and JPEG quality from the preset: camera and ground truth 854 x 480, quality 85; the camera table's long side 854",
     observe.SIZES["camera"] == observe.SIZES["ground_truth"] == (W, H) == cameras.DEFAULT_COLOUR_SIZE and observe.JPEG_QUALITY == Q and cameras.COLOUR_LONG_SIDE == W,
     (observe.SIZES, observe.JPEG_QUALITY, cameras.COLOUR_LONG_SIDE))


def quality(data):
    """The JPEG quality a picture was saved with: the one whose quantisation tables PIL writes for it (None when no quality matches)."""
    q0 = Image.open(io.BytesIO(data)).quantization
    probe = Image.new("RGB", (16, 16))
    for q in range(1, 101):
        b = io.BytesIO()
        probe.save(b, "JPEG", quality=q)
        if Image.open(b).quantization == q0:
            return q
    return None


m, d, rob = interface.build_lineup_empty("stretch3")
L = tool_layer.LineupLayer(rob)
b = types.SimpleNamespace(robot=L, reg=types.SimpleNamespace(cameras={}), model=m, data=d)
with tempfile.TemporaryDirectory() as tmp:
    ep = types.SimpleNamespace(b=b, log=types.SimpleNamespace(dir=tmp, mute=False, image=lambda rec: None), sim_time=lambda: 0.0,
                               event=lambda *a, **k: None, cur_call=1)
    cams = observe.Cameras(ep, "camera", observe.MujocoImages())
    head = next(x["colour"] for x in cameras.ROBOTS["stretch3"] if "head" in x["where"] and x.get("turns", 0) % 2)
    names = sorted(L.cameras())
    recs, err = cams.shoot(names[:observe.MAX_IMAGES_PER_CALL])
    rows = {}
    for r in recs:
        data = open(os.path.join(tmp, "workspace", r["path"]), "rb").read()
        im = Image.open(io.BytesIO(data))
        rows[r["camera"]] = dict(size=im.size, rec=(r["width"], r["height"]), given=tuple(cams._given(r["camera"])), q=quality(data), kb=round(len(data) / 1024, 1))
    cams.close()
c.ok("Stretch 3: every picture `look` saves has the size the record and camera_info state, the long side 854, and JPEG quality 85",
     not err and rows and all(v["size"] == v["rec"] == v["given"] and max(v["size"]) == W and v["q"] == Q for v in rows.values()), (err, rows))
c.ok("Stretch 3: the head camera (mounted on its side) gives an upright picture 480 x 854",
     head in rows and rows[head]["size"] == (H, W) and rows[head]["q"] == Q, (head, rows.get(head)))
c.done()

"""One body-camera image of a real robot in S01 comes from Blender and shows the room (not the black MuJoCo picture).
Needs Blender's module (in this environment, or in .venv-bpy) and a GPU; without them the test is skipped (exit 0, one SKIP line).
Run: MUJOCO_GL=egl .venv/bin/python tests/render/test_agent_image.py [robot]"""
import io, os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "tests"))
from tests.helpers import Check                                            # noqa: E402

TASK = os.path.join(ROOT, "benchmark/s01/tasks/fetch-cup-right-hand")


class OneLook:
    def __init__(self):
        self.images, self.ep = [], None

    def run(self, client):
        hello = client.hello()
        self.ep = client.ep
        cams = [x["name"] for x in ((hello.get("task") or {}).get("cameras") or {}).get("robot", [])]
        try:
            self.cams = cams
            self.result = client.call("look", dict(cameras=cams[:1])).get("result", {})
        finally:
            client.bye("script_end")
        return "script_end"


def main():
    argv = sys.argv[1:]
    cache = os.path.abspath(argv.pop(argv.index("--render-cache") + 1)) if "--render-cache" in argv else None      # a folder of its own: the scene is prepared from nothing
    name = ([a for a in argv if not a.startswith("-")] or ["g1"])[0]
    c = Check("body-camera image through Blender")
    from roboaide.render.blender import BPY_PYTHON
    if not os.path.exists(BPY_PYTHON):
        print("SKIP  no interpreter with Blender's module (bpy)"); return c.done()
    import numpy as np
    from PIL import Image
    from roboaide.harness.runner import run_inproc
    p, t0 = OneLook(), time.time()
    _, ep, run_dir = run_inproc(TASK, p, runs_root=os.path.join(ROOT, "out/tests/render/runs"), run_id=f"{name}_{int(t0)}_{os.getpid()}",
                                scene_options=dict(robot=name, **({"render_cache": cache} if cache else {})), budget=dict(time_s=60))
    imgs = p.result.get("images", [])
    c.ok("the scene option default with a real robot is the Blender back end", ep.b.info.get("images") == "blender", ep.b.info.get("images"))
    c.ok("look returns one image of a body camera", len(imgs) == 1 and imgs[0].get("camera") in p.cams, p.result if not imgs else imgs[0])
    if imgs:
        a = np.asarray(Image.open(os.path.join(run_dir, "workspace", imgs[0]["path"])).convert("L"), float)
        c.ok("the file has the size the result reports (each robot's own camera resolution)", a.shape == (imgs[0]["height"], imgs[0]["width"]), a.shape)
        c.ok("the picture shows the room: not black, with detail", a.mean() > 25 and a.std() > 12, dict(mean=round(a.mean(), 1), std=round(a.std(), 1)))
        from roboaide.harness import records
        rows = list(records.records(run_dir, "image"))
        c.ok("the log names BlenderImages as the back end", bool(rows) and all(r.get("backend") == "BlenderImages" for r in rows), rows[:1])
        c.ok("the render process found every picture a device's screen shows (the keys are paths relative to the repository)",
             not any("image not found" in u for r in rows for u in r.get("unresolved", [])), [r.get("unresolved") for r in rows])
        print("INFO  not shown by the render process:", sorted({u for r in rows for u in r.get("unresolved", [])}))
        print("INFO  image", os.path.join(run_dir, "workspace", imgs[0]["path"]), "wall", round(time.time() - t0, 1), "s")
    c.done()


if __name__ == "__main__":
    main()

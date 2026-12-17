"""Render a single CPU Cycles image from the simulated TIAGo Dual head camera."""
import io
import json
import sys
import time
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from smoke_tiago import ROBOT, check_inputs, require


def write_frame(path, jpeg, size):
    with Image.open(io.BytesIO(jpeg)) as im:
        im.load()
        require(im.format == 'JPEG' and im.size == size, 'Wrong image format or size')
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open('xb') as stream:
        stream.write(jpeg)


def main():
    path = ROOT / 'out' / 'tiago-head.jpg'
    require(not path.exists(), f'Move the previous image aside first: {path}')
    start = time.monotonic()
    check_inputs()
    from benchmark.s02 import adapter

    backend = adapter.build(scene_state='empty', options={'robot': ROBOT, 'images': 'blender', 'render_device': 'cpu'})
    try:
        require(not backend.info['standin_robot'] and not backend.info['massing'], 'Expected a furnished native scene')
        require(backend.scene_look['machine']['device'] == 'cpu', 'Expected the CPU renderer')
        name = 'head_front_camera'
        cam = backend.robot.cameras()[name]
        size = backend.robot.colour_size(name)
        before = time.monotonic()
        image = backend.images.render(backend, {'mj_camera': cam}, size)
        elapsed = time.monotonic() - before
        startup = backend.images.impl.av.br.startup_stat
        require(startup['device'] == 'CPU', 'Unexpected Cycles device')
        unresolved = backend.images.unresolved()
        write_frame(path, image, size)
        print(json.dumps(dict(path=path.relative_to(ROOT).as_posix(), camera=cam, size=size, device=startup['device'],
                              unresolved=unresolved, render_s=round(elapsed, 3), total_s=round(time.monotonic() - start, 3))))
    finally:
        backend.images.close()


if __name__ == '__main__':
    main()

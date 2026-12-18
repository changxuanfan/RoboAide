"""Two on-board diagnostic views from a scripted, unfinished D02-06 episode. No model or GPU."""

import argparse
import ctypes as ct
import json
import os
import sys
import tempfile
from pathlib import Path


def mesa_cpu():
    # Choose the software EGL device before importing MuJoCo, even on a multi-GPU workstation.
    vendor = Path('/usr/share/glvnd/egl_vendor.d/50_mesa.json')
    if not vendor.is_file():
        raise SystemExit('This example requires Linux Mesa EGL and llvmpipe (see docs/tiago-task.md).')
    os.environ.update(MUJOCO_GL='egl', PYOPENGL_PLATFORM='egl', EGL_PLATFORM='surfaceless',
                      __EGL_VENDOR_LIBRARY_FILENAMES=str(vendor), LIBGL_ALWAYS_SOFTWARE='1',
                      GALLIUM_DRIVER='llvmpipe', CUDA_VISIBLE_DEVICES='')
    lib = ct.CDLL('libEGL.so.1')
    lib.eglGetProcAddress.argtypes = [ct.c_char_p]
    lib.eglGetProcAddress.restype = ct.c_void_p
    query = lib.eglGetProcAddress(b'eglQueryDevicesEXT')
    info = lib.eglGetProcAddress(b'eglQueryDeviceStringEXT')
    if not query or not info:
        raise SystemExit('Mesa EGL device discovery is unavailable.')
    devices = (ct.c_void_p * 10)()  # same enumeration limit as MuJoCo 4.1.0
    count = ct.c_int()
    enum = ct.CFUNCTYPE(ct.c_uint, ct.c_int, ct.POINTER(ct.c_void_p), ct.POINTER(ct.c_int))(query)
    extensions = ct.CFUNCTYPE(ct.c_char_p, ct.c_void_p, ct.c_int)(info)
    if enum(len(devices), devices, ct.byref(count)):
        for i in range(count.value):
            if b'EGL_MESA_device_software' in (extensions(devices[i], 0x3055) or b'').split():
                os.environ['MUJOCO_EGL_DEVICE_ID'] = str(i)
                return
    raise SystemExit('No software EGL device. Check Mesa llvmpipe; not falling back to hardware.')


def run(output):
    if output.exists():
        raise SystemExit(f'Choose a new output directory: {output} already exists')
    mesa_cpu()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from smoke_tiago import MANIFEST, ROBOT, ROOT, check_inputs, require

    from roboaide.harness import observe, records, runner
    from roboaide.harness.agent.main import ScriptedAgent
    from roboaide.harness.task import Task

    check_inputs()
    folder = ROOT / 'benchmark/s02/tasks/d02-06'
    task = Task(str(folder))
    require(task.meta['split'] == 'dev' and runner.scene_options(task)['robot'] == ROBOT, 'Wrong development task')
    camera = 'head_front_camera'
    look = dict(tool='look', args=dict(cameras=[camera]))
    state = dict(tool='robot', args=dict(op='state', data={}))
    motion = dict(tool='robot', args=dict(op='joints', data=dict(group='head', positions=[0.05, -0.3], duration=0.20)))
    agent = ScriptedAgent([state, look, motion, state, look, dict(tool='done')])
    with tempfile.TemporaryDirectory(prefix='roboaide-look-') as root:
        grade, ep, log = runner.run_inproc(str(folder), agent, runs_root=root, debug=True, engine='official', scene_options={'images': 'mujoco_proxy'})
        manifest = records.read_json_member(log, records.MANIFEST)
        mode = manifest['scene']['options']['images']
        require(not manifest['formal'] and mode == ep.b.info['images'] == 'mujoco_proxy', 'Not a diagnostic run')
        require(not ep.b.info['standin_robot'] and ep.b.info['person'] == 'old_person', 'Wrong opening')
        require(not ep.cameras.fixed and not grade['boundary_robot']['robot_truth_leaks'], 'Unexpected observation')
        require(grade['valid'] and not grade['success'] and grade['milestone_score'] == 0, 'Unexpected task grade')
        require(not ep.b.unstable and not any(w.number for w in ep.b.data.warning), 'Solver warning')
        start, first, action, end, second, done = [r['response']['result'] for r in records.records(log, 'call')]
        require(all(r['ok'] for r in (start, first, action, end, second)) and done['finished'], 'Tool call failed')
        require(action['execution_status'] == 'completed' and not action.get('note'), 'Head motion failed')
        pan = [r['state']['joints']['head_1_joint']['q'] for r in (start, end)]
        require(abs(pan[1] - 0.05) < 0.01 and pan[1] - pan[0] > 0.04, 'Head did not turn')
        photos = list(records.records(log, 'image'))
        require(len(photos) == 2 and observe.JPEG_QUALITY == 85, 'Expected two Q85 images')
        frames = {}
        for label, reply, image in zip(('before', 'after'), (first, second), photos, strict=True):
            require(image['backend'] == 'MujocoProxyImages' and image['camera'] == camera, 'Wrong renderer or camera')
            require(reply['images'][0]['path'] == image['path'], 'Image record does not match look')
            frames[label] = (Path(log) / 'workspace' / image['path']).read_bytes()
        require(frames['before'] != frames['after'], 'Camera image did not change')
        report = dict(task='D02-06', formal=False, images=mode, backend=photos[0]['backend'], camera=camera,
                      robot=ROBOT, manifest_sha256=MANIFEST, jpeg_quality=observe.JPEG_QUALITY,
                      size=[photos[0]['width'], photos[0]['height']], head_pan_rad=pan, steps=grade['perf']['steps'],
                      render_s=[p['render_wall_s'] for p in photos], task_success=False, output=str(output))
        output.mkdir(mode=0o700)
        for name, data in frames.items():
            (output / f'{name}.jpg').write_bytes(data)
        (output / 'diagnostic.json').write_text(json.dumps(report, indent=2) + '\n')
        return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='new folder for the collision proxy images and diagnostic.json')
    print(json.dumps(run(parser.parse_args().output), indent=2, allow_nan=False))

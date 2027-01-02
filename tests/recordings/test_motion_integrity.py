"""Complete and resumable media receipts, including failed and changed exports."""

import json

import pytest

from tools import motion_preview as preview
from tools.video_segments import Segments, digest, fingerprint


def test_verify_only_decoded_matching_exports(tmp_path):
    dest = tmp_path / "review"
    recording = "a" * 64
    assert not preview.verify_existing(dest, recording_sha256=recording)
    dest.mkdir()
    with pytest.raises(ValueError, match="missing"):
        preview.verify_existing(dest, recording_sha256=recording)

    movie = Segments(preview._encoder(), tmp_path, (32, 24), 20, 240)
    for i in range(5):
        movie.write(bytes([20 * i]) * 32 * 24 * 3)
    video = dest / "review.mp4"
    movie.finish(video, 5)
    config = dict(
        recording_sha256=recording,
        renderer="lumen",
        samples=None,
        camera="follow",
        view=None,
        start=0.15,
        limit=5,
        temperature=None,
    )
    report = dict(preview._request(**config), format="mp4", frames=5, video=video.name, video_sha256=digest(video))
    report["export_sha256"] = fingerprint(report)
    path = dest / "preview.json"
    path.write_text(json.dumps(report))
    assert preview.verify_existing(dest, **config)
    for changed in (
        dict(recording_sha256="b" * 64),
        dict(camera=None),
        dict(view=[1, 2, 3, 4, 5, 6]),
        dict(renderer="path-tracing"),
        dict(start=0.2),
        dict(limit=6),
        dict(temperature="kettle"),
    ):
        with pytest.raises(ValueError, match="changed"):
            preview.verify_existing(dest, **(config | changed))
    for bad in ("[]", "{", json.dumps(dict(report, frames=6))):
        path.write_text(bad)
        with pytest.raises(ValueError, match="Cannot reuse"):
            preview.verify_existing(dest, **config)
    path.write_text(json.dumps(report))
    original = video.read_bytes()
    for broken in (b"", original[:-1], bytes([original[0] ^ 1]) + original[1:]):
        video.write_bytes(broken)
        with pytest.raises(ValueError, match="corrupt video"):
            preview.verify_existing(dest, **config)
    video.unlink()
    video.symlink_to(movie.path(0))
    with pytest.raises(ValueError, match="linked"):
        preview.verify_existing(dest, **config)


def test_reject_changed_committed_frame_count_before_resume(tmp_path):
    config = (preview._encoder(), tmp_path, (32, 24), 20, 240)
    movie = Segments(*config)
    movie.write(bytes(32 * 24 * 3))
    movie.commit()
    receipt = json.loads(movie.progress.read_bytes())
    receipt["parts"][0]["frames"] = 2
    movie.progress.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="Corrupt video progress"):
        Segments(*config)


def test_partial_encoder_leaves_no_prefix_and_foreign_size_fails(tmp_path):
    from tools.video_segments import journal

    encoder = preview._encoder()
    dest = tmp_path / "output"
    identity = {"camera": "head"}
    with journal(dest, identity) as root:
        movie = Segments(encoder, root, (32, 24), 20, 240)
        movie.write(bytes(32 * 24 * 3))
        movie.close()
    assert not root.exists()
    with journal(dest, identity) as root:
        movie = Segments(encoder, root, (32, 24), 20, 240)
        movie.write(bytes(32 * 24 * 3))
        movie.commit()
        with pytest.raises(ValueError, match="Corrupt video progress"):
            Segments(encoder, root, (24, 32), 20, 240)
        movie.cleanup()


@pytest.mark.parametrize("wrist", [False, True])
@pytest.mark.parametrize("offset", [0, 4])
def test_tail_resume_warms_renderer_without_repeating_encoded_frames(tmp_path, monkeypatch, wrist, offset):
    import subprocess
    from types import SimpleNamespace as NS
    from unittest.mock import Mock

    from PIL import Image

    from robocare.physics import speed
    from robocare.render.lumen import LumenImages

    height = 32 if wrist else 24
    config = (preview._encoder(), tmp_path, (32, height + preview.STRIP_HEIGHT), 20, 240)
    committed, total = 13, 18
    size = config[2]
    prefix = Segments(*config)
    for i in range(offset, offset + committed):
        prefix.write(Image.new("RGB", size, (10 * i,) * 3).tobytes())
    prefix.commit()
    prefix.write(bytes(size[0] * size[1] * 3))
    prefix.close()

    video = Segments(*config)
    video.offset = offset
    assert video.resume == committed
    camera = "wrist" if wrist else "head"
    robot = NS(
        cameras=lambda: {camera: "robot/" + camera},
        colour_size=lambda camera: (32, 24),
        moves_with_hand=lambda _: wrist,
        upright_turns=lambda _: 0,
        picture_orientation=lambda _: (stamps[-1] % 4 if wrist else 0, 0.0),
    )
    backend = NS(images=Mock(spec=LumenImages), model=None, data=None, robot=robot, t=0.7)
    stamps = []

    def draw(impl, b, current, size, name, stamp):
        i = round((stamp - b.t) * 20)
        stamps.append(i)
        return Image.new("RGB", size, (10 * i,) * 3)

    monkeypatch.setattr(preview, "_lumen_frame", draw)
    monkeypatch.setattr(preview, "_apply_pose", lambda *args: None)
    monkeypatch.setattr(speed, "disable_sleep", lambda *args: None)
    poses = ((i, None) for i in range(offset, offset + total))
    result = preview._render(backend, poses, tmp_path, None, None, iter(()), 10.0, "auto", None, video)
    assert result["frames"] == total
    assert result["extra_opening_reads"] == 2
    warm = offset + committed - 8
    assert stamps == [warm, warm, *range(warm, offset + total)]
    output = tmp_path / "review.mp4"
    video.finish(output, total)
    decoded = subprocess.check_output(
        [
            config[0],
            "-nostdin",
            "-v",
            "error",
            "-threads",
            "2",
            "-i",
            str(output),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ]
    )
    assert result["size"] == list(size)
    assert result["sensor_size"] == [32, 24]
    center = 3 * (height // 2 * size[0] + size[0] // 2)
    pixels = decoded[center :: size[0] * size[1] * 3]
    assert list(pixels) == pytest.approx([10 * i for i in range(offset, offset + total)], abs=3)


def test_opening_meter_has_a_fixed_budget_and_waits_for_stable_light():
    from PIL import Image

    levels = iter([85, 92, 100, 112, 113, 114, 114, 114])
    frame, extra = preview._meter_opening(lambda: Image.new("L", (6, 8), next(levels)))
    assert frame.getpixel((0, 0)) == 114 and extra == 7
    levels = iter([10, 80] * 25)
    _, extra = preview._meter_opening(lambda: Image.new("L", (6, 8), next(levels)))
    assert extra == 48


def test_compatible_mode_only_relaxes_binary_identity():
    recorded = dict(engine="rm", core="4.1.0+robocare.rm", dispatch="native", native_sha256="a")
    preview._compatible_runtime({"runtime": recorded}, dict(recorded, native_sha256="b"))
    for field in ("engine", "core", "dispatch"):
        with pytest.raises(ValueError, match=field):
            preview._compatible_runtime({"runtime": recorded}, recorded | {field: "changed"})
    request = ["a", "lumen", None, None, None, 0.0, None, None]
    assert preview._request(*request) != preview._request(*request, compatible=True)


def test_motion_rejects_same_size_reordered_joints_and_changed_channel(monkeypatch):
    from types import SimpleNamespace

    from robocare.harness import records, runner
    from robocare.render import visual_channels

    mujoco = pytest.importorskip("mujoco")

    def make(names):
        bodies = "".join(f'<body><joint name="{name}"/><geom size=".02"/></body>' for name in names)
        return mujoco.MjModel.from_xml_string(f"<mujoco><worldbody>{bodies}</worldbody></mujoco>")

    model = make("ab")
    other = make("ba")
    assert model.nq == other.nq
    note = {"motion_binding": runner.motion_binding(model)}
    monkeypatch.setattr(records, "records", lambda *_: (dict(state={"light": 1}) for _ in range(1)))
    monkeypatch.setattr(visual_channels, "frame_reader", lambda _: lambda: {"light": 1})
    preview._check_binding(None, note, SimpleNamespace(model=model))
    with pytest.raises(ValueError, match="joint order"):
        preview._check_binding(None, note, SimpleNamespace(model=other))
    monkeypatch.setattr(visual_channels, "frame_reader", lambda _: lambda: {"oven": 1})
    with pytest.raises(ValueError, match="display channels"):
        preview._check_binding(None, note, SimpleNamespace(model=model))


def test_prepare_recording_checks_initial_pose_before_priming(tmp_path, monkeypatch):
    from types import SimpleNamespace as NS
    from unittest.mock import Mock

    import numpy as np

    from robocare.harness import records

    backend = NS(images=Mock(), sim=Mock(), model=NS(nq=1, nmocap=0), t=0.0, motion_vector=lambda: np.array([1.0]))
    source = tmp_path / "clip.tar"
    source.touch()
    inspect = Mock(return_value=(None, None, dict(motion=dict(first_s=0.0, last_s=0.0)), None))
    monkeypatch.setattr(preview, "_inspect", inspect)
    monkeypatch.setattr(preview, "_build", lambda *a, **kw: backend)
    header = dict(layout="qpos:1,mocap_pos:0,mocap_quat:0", fps=20)
    samples = ((0.0, np.array([value])) for value in [2.0])
    monkeypatch.setattr(records, "read_motion", lambda _: (header, samples))
    with pytest.raises(ValueError, match="opening pose"):
        preview.prepare_lumen(source, compatible=True)
    inspect.assert_called_once_with(source.resolve(), compatible=True)
    backend.images.prime.assert_not_called()
    backend.images.close.assert_called_once()
    backend.sim.close.assert_called_once()


def test_preparation_needs_complete_saved_meshes(tmp_path):
    from types import SimpleNamespace as NS

    renderer = NS(editor=NS(assets=tmp_path))
    with pytest.raises(RuntimeError, match="did not save"):
        preview.check_prepared_cache(renderer)
    (tmp_path / "meshes.json").write_text('{"one":"/Game/Online/lumen000/StaticMeshes/A.A"}')
    package = tmp_path / "Online/lumen000/StaticMeshes/A.uasset"
    package.parent.mkdir(parents=True)
    for missing in (True, False):
        if not missing:
            package.touch()
        with pytest.raises(RuntimeError, match="missing mesh packages"):
            preview.check_prepared_cache(renderer)
    package.write_bytes(b"saved")
    preview.check_prepared_cache(renderer)


def test_meter_catches_shadow_crossing_at_constant_mean_brightness():
    from PIL import Image

    left = Image.new("L", (80, 60), 45)
    left.paste(185, (0, 0, 40, 60))
    right = left.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    images = iter((left, right, left, right, right, right))
    frame, extra = preview._meter_opening(lambda: next(images))
    assert frame is right and extra == 5

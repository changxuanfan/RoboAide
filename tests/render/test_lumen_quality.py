"""Camera and lighting regression checks without an editor or physical GPU."""

import subprocess
from pathlib import Path

import pytest

from robocare.render import lumen, lumen_scene


@pytest.mark.parametrize(
    "gpu,expected",
    [
        ("NVIDIA GeForce RTX 5080", True),
        ("NVIDIA RTX A6000", True),
        ("NVIDIA GeForce GTX 1080", False),
        ("NVIDIA A100", False),
    ],
)
def test_lumen_rt_selected_physical_gpu(monkeypatch, gpu, expected):

    def probe(cmd, **kwargs):
        assert cmd[2] == "1"
        return gpu

    monkeypatch.setattr(lumen.subprocess, "check_output", probe)
    assert lumen._request_lumen_rt("1") is expected


def test_probe_failure_uses_software(monkeypatch):
    def unavailable(*args, **kwargs):
        raise subprocess.TimeoutExpired("probe", 10)

    monkeypatch.setattr(lumen.subprocess, "check_output", unavailable)
    assert not lumen._request_lumen_rt("0")


def test_rt_settings_private(tmp_path):
    original = Path(lumen.ROOT) / "accelerators/lumen/RoboCareRenderer/Config/DefaultEngine.ini"
    config = tmp_path / original.name
    config.write_bytes(original.read_bytes())
    lumen._enable_lumen_rt(config)
    for entry in (
        "r.Lumen.HardwareRayTracing=True",
        "r.RayTracing=True",
        "r.SkinCache.CompileShaders=True",
        "r.PathTracing=False",
    ):
        assert entry in config.read_text().splitlines()
    assert "r.RayTracing=False" in original.read_text().splitlines()


@pytest.mark.parametrize("hardware", [False, True])
def test_lumen_memory_settings_preserve_detail(tmp_path, hardware):
    original = Path(lumen.ROOT) / "accelerators/lumen/RoboCareRenderer/Config/DefaultEngine.ini"
    config = tmp_path / original.name
    config.write_bytes(original.read_bytes())
    lumen.configure_shaders(config, hardware=hardware)
    settings = config.read_text().splitlines()
    assert "r.Streaming.FullyLoadUsedTextures=1" in settings
    assert "r.Shadow.Virtual.MaxPhysicalPages=6144" in settings
    assert "r.Nanite.Streaming.StreamingPoolSize=192" in settings
    assert "r.LumenScene.SurfaceCache.AtlasSize=3072" in settings
    assert ("r.DistanceFields.SupportEvenIfHardwareRayTracingSupported=0" in settings) == hardware
    assert "r.Lumen.TranslucencyVolume.ShareRadianceCacheWithOpaque=1" in settings
    assert "RHI.TransientAllocator.MinimumHeapSize=32" in settings
    assert "RHI.TransientAllocator.GarbageCollectLatency=4" in settings


def test_lens_moves_once_without_changing_room_power():
    assets = [dict(object="downlight"), dict(object="ceiling_lamp_flush")]
    graph = dict(lens=["body", 0], other=["body", 1])
    bulb = dict(kind="light", ref="lighting", watts=1.4)
    panel = dict(kind="object", ref="other", look_only=True, surfaces=[["shade"]])
    lens = dict(kind="object", ref="lens", look_only=True, surfaces=[["face"]])
    channels = dict(switch=[lens, bulb, panel], lamp=[lens.copy()])
    assert lumen_scene._expose_downlights(assets, graph, channels) == {"lens"}
    assert bulb == dict(kind="light", ref="lighting", watts=1.4)
    assert "diffuser" not in panel
    assert lens["diffuser"] == channels["lamp"][0]["diffuser"] == 48.0


@pytest.mark.parametrize("name", ["robot/head_front_camera", "robot/wrist_left_rgb", "robot/wrist_right_rgb"])
def test_lumen_sampling_is_independent_of_transport(name):
    from unittest.mock import Mock

    packets = []
    for streaming, raw in ((False, False), (True, False), (False, True)):
        images = lumen.LumenImages(None, realtime=streaming)
        images.editor = Mock()
        optics = dict(pos=[0, 0, 0], mat=[1, 0, 0, 0, 1, 0, 0, 0, 1], fovy=60)
        images._view({}, name, (854, 480), optics, mounted=True, raw=raw, pipeline=False)
        packets.append(images.editor.capture.call_args.args[0])
    assert packets[0] == packets[1] == packets[2]
    assert packets[0].get("supersample", False) == ("head" in name)
    assert lumen._render_size((1280, 720)) == (1920, 1080)


def test_software_vulkan_index_without_nvidia_driver(monkeypatch):
    from types import SimpleNamespace

    def missing(*args, **kwargs):
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(Path, "exists", lambda self: False)
    monkeypatch.setattr(lumen.subprocess, "check_output", missing)
    monkeypatch.setattr(lumen.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0, stdout='["aaa","bbb"]'))
    assert not lumen._request_lumen_rt("1")
    assert lumen._vulkan_adapter("1", {}) == 1
    assert lumen._vulkan_adapter("0", {"VK_ICD_FILENAMES": "radeon_icd.json"}) == 0
    with pytest.raises(RuntimeError, match="unavailable"):
        lumen._vulkan_adapter("2", {})
    with pytest.raises(RuntimeError, match="identify"):
        lumen._vulkan_adapter("1", {"VK_ICD_FILENAMES": "nvidia_icd.json"})


def test_parallel_720p_downsampling_preserves_lanczos_pixels():
    from concurrent.futures import ThreadPoolExecutor

    from PIL import Image

    size = (1280, 720)
    original = Image.effect_noise(lumen._render_size(size), 95).convert("RGB")
    with ThreadPoolExecutor(3) as workers:
        result = lumen._downsample(original, size, workers)
    assert result.tobytes() == original.resize(size, Image.Resampling.LANCZOS).tobytes()


@pytest.mark.parametrize("name", ["ceiling_main", "s02/downlight_4", "s04/bath_main", "s03/pendant_main"])
def test_lamp_and_lens_share_white_point_and_follow_dimmer(name):
    import numpy as np

    scene = lumen_scene.Scene.__new__(lumen_scene.Scene)
    scene.ids = {}
    scene.opening = {"emission:lamp": 1.0}
    lens = dict(kind="object", ref="lens", surfaces=[("opal", [1.0] * 3, 1.0, False, None)])
    scene.targets = {"lamp": [dict(kind="light", ref=name, watts=10.0), lens]}
    light = [name, "AREA", [0.0] * 6, [1.0, 0.72, 0.4], 10.0, 0.3]
    assert lumen_scene._balance_fixtures([light], scene.targets) == {("lens", "opal")}
    assert light[4] == 10.0
    for level in (1.0, 0.0, 0.1, 1.0):
        materials = {"opal": [[1.0] * 3, [0.0] * 3, None]}
        row = light.copy()
        scene.channels({"emission:lamp": level}, {name: row}, materials, None, None, None)
        assert row[4] == pytest.approx(10.0 * level)
        expected = np.array(row[3]) * lens["diffuser"] * level
        assert materials["opal"][1] == pytest.approx(expected)


def test_fixture_balance_preserves_rgb_controls_art_and_sun():
    import copy

    for name, rgb, kind, tint in [
        ("s06/ceiling_main", [1.0, 0.72, 0.4], "AREA", True),
        ("s02/ceiling_main", [0.3, 0.5, 0.7], "AREA", False),
        ("s05/aquarium_light", [0.42, 0.58, 1.0], "POINT", False),
        ("indicator", [1.0] * 3, "POINT", False),
        ("sun", [1.0] * 3, "SUN", False),
    ]:
        light = [name, kind, [0.0] * 6, rgb, 1.0, 0.12]
        entries = [
            dict(kind="light", ref=name, tint=tint),
            dict(kind="object", ref="shade", surfaces=[("shade", rgb, 1.0, False, None)]),
        ]
        original = copy.deepcopy((light, entries))
        assert not lumen_scene._balance_fixtures([light], {"lamp": entries})
        assert (light, entries) == original
    label = dict(kind="object", ref="label", surfaces=[("printed", [1.0] * 3, 1.0, True, None)])
    lumen_scene._balance_fixtures(
        [["ceiling_main", "AREA", [], [1.0] * 3]], {"lamp": [dict(kind="light", ref="ceiling_main"), label]}
    )
    assert "diffuser" not in label


def test_bedside_light_uses_the_same_white_for_a_material_only_bulb():
    bulb = dict(kind="material", surfaces=[("bulb", [1.0, 0.9, 0.75], 0.4, False, None)])
    light = ["s05/lamp_bedside_bulb", "POINT", [], [1.0, 0.72, 0.4], 1.0, 0.12]
    entries = [dict(kind="light", ref=light[0]), bulb]
    assert not lumen_scene._balance_fixtures([light], {"lamp": entries})
    assert list(bulb["color"]) == light[3]
    assert bulb["diffuser"] == 5.0


def test_soft_white_main_lights_are_warmer_than_spots_and_cooler_than_accents():
    for name in ("ceiling_main", "s04/bath_main", "s03/pendant_main", "s02/dining_pendant"):
        assert lumen_scene._fixture_profile(name)[0] == (1.0, 0.90, 0.78)
    for name in ("ceiling_entry", "s06/downlight_0", "s03/downlights_living_w_2", "s04/bath_dl_wc"):
        assert lumen_scene._fixture_profile(name)[0] == (1.0, 0.935, 0.87)
    for name in ("lamp_bedside", "floor_lamp", "s05/bed_wall_light"):
        assert lumen_scene._fixture_profile(name)[0] == (1.0, 0.72, 0.43)


def test_idle_loader_detection_is_limited_to_module_load_before_connect(tmp_path):
    editor = lumen.Editor.__new__(lumen.Editor)
    editor.folder = tmp_path
    log = tmp_path / "engine.log"
    assert not editor._loader_idle()
    log.write_text("LogModuleManager: InternalLoadLibrary: 'GeometryScriptingCore'\n")
    assert editor._loader_idle()
    editor.channel = object()
    assert not editor._loader_idle()
    editor.channel = None
    log.write_text(log.read_text() + "LogShaderCompilers: Compiling global shaders\n")
    assert not editor._loader_idle()


def test_daytime_lamps_preserve_device_buttons(monkeypatch):
    from types import SimpleNamespace

    from robocare.behaviors import switches
    from robocare.behaviors.devices.controls import Lamp
    from robocare.harness.backend import MujocoBackend

    lamps = {}
    for name in ("aquarium_light", "star_projector_led", "s06/star_projector_led", "desk_lamp_bulb"):
        lamp = Lamp.__new__(Lamp)
        lamp._bind = dict(light=name, button="key.press_count")
        lamp.s = {"_lvl": 0}
        lamps[name] = lamp
    monkeypatch.setattr(switches, "lamps_follow", lambda *args, **kwargs: None)
    backend = SimpleNamespace(sim=SimpleNamespace(behaviors=lamps), model=None, data=None)
    MujocoBackend.lamps_on_by_day(backend)
    assert [lamp.s["_lvl"] for lamp in lamps.values()] == [0, 0, 0, 1]
    lamps["aquarium_light"].s["_lvl"] = 2
    MujocoBackend.lamps_on_by_day(backend)
    assert lamps["aquarium_light"].s["_lvl"] == 2


def test_daylight_devices_keep_their_actual_state(tmp_path, monkeypatch):
    from robocare.render import lumen_assets, standard

    (tmp_path / "visual").mkdir()
    (tmp_path / "visual/index.json").write_text("{}")
    monkeypatch.setattr(lumen_assets.paths, "ASSETS", tmp_path)
    port = "emission:star_projector_led"
    actual = {port: [0.0, 1.0, 0.9, 0.75], "emission:desk_lamp": [0.0, 1.0, 0.9, 0.75]}
    monkeypatch.setattr(standard, "layout_key", lambda spec, s: "old" if s[port][0] == 1.0 else None)
    prior = lumen_assets._assembly_state({}, actual)
    assert prior is actual and actual[port][0] == 0.0
    assert prior["emission:desk_lamp"] == actual["emission:desk_lamp"]
    monkeypatch.setattr(standard, "layout_key", lambda spec, s: "exact")
    assert lumen_assets._assembly_state({}, actual) is actual


def test_vsm_stage_keeps_original_shader_and_saves_private(tmp_path):
    from tools.stage_lumen_shadows import stage

    engine = tmp_path / "original/Engine"
    shader = Path("Shaders/Private/VirtualShadowMaps/VirtualShadowMapBuildPerPageDrawCommands.usf")
    binary = Path("Binaries/Linux/UnrealEditor")
    version = engine / "Build/Build.version"
    for path in (engine / shader, engine / binary, version):
        path.parent.mkdir(parents=True)
    version.write_text('{"MajorVersion":5,"MinorVersion":9}')
    (engine / binary).write_bytes(b"editor")
    (engine / "Saved").mkdir()
    source = b"#define MARKING_JOB_QUEUE_SIZE (NUM_THREADS_PER_GROUP * 2U)"
    (engine / shader).write_bytes(source)
    private = stage(engine / binary, tmp_path / "private")
    assert not private.is_symlink()
    assert (engine / shader).read_bytes() == source
    assert b"16U" in (private.parents[2] / shader).read_bytes()
    assert not (private.parents[2] / "Saved").is_symlink()


def test_compact_bedroom_lights_only_in_daytime_and_only_for_its_embedded_corridor():
    import mujoco

    model = mujoco.MjModel.from_xml_string('<mujoco><worldbody><body name="corridor_corridor"/></worldbody></mujoco>')
    base = {"lights": [["sun", "SUN", [], [], 0.0]]}
    lumen_scene._context_lights(base, model)
    assert len(base["lights"]) == 1
    base["lights"][0][4] = 1.0
    lumen_scene._context_lights(base, mujoco.MjModel.from_xml_string("<mujoco/>"))
    assert len(base["lights"]) == 1
    lumen_scene._context_lights(base, model)
    fixtures = base["lights"][1:]
    assert {row[0].split("/")[1] for row in fixtures} == {"bathroom", "corridor"}
    assert all(row[1] == "AREA" and row[4] > 0 for row in fixtures)


@pytest.mark.parametrize("hardware,shared", [(True, False), (True, True), (False, False), (False, True)])
def test_probe_budget_is_local_to_shared_software_jobs(tmp_path, monkeypatch, hardware, shared):
    if shared:
        monkeypatch.setenv(lumen.GPU_GATE, str(tmp_path / "gpu"))
    else:
        monkeypatch.delenv(lumen.GPU_GATE, raising=False)
    config = tmp_path / "DefaultEngine.ini"
    config.write_text("r.RayTracing=False\nr.Lumen.HardwareRayTracing=False\n")
    lumen.configure_shaders(config, hardware=hardware)
    settings = config.read_text().splitlines()
    key = "r.Lumen.ScreenProbeGather.RadianceCache.ProbeResolution="
    assert [s for s in settings if s.startswith(key)] == ([key + "20"] if shared and not hardware else [])
    assert not any("DownsampleFactor" in s for s in settings)

"""Installation and reuse of local resident arrays, with no Anny or torch imports."""

from concurrent.futures import ThreadPoolExecutor
from importlib import metadata
from types import SimpleNamespace

import numpy as np
import pytest

from robocare.resident import body_model as bm
from robocare.resident import household


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    calls = []
    monkeypatch.delenv("ANNY_ROOT_DIR", raising=False)
    monkeypatch.setattr(bm, "_REST_FILE", tmp_path / "checkout/.cache/resident-rest.npz")
    source = tmp_path / "model.py"
    source.write_text("fixture")
    version = SimpleNamespace(version="1", locate_file=lambda _: source)
    original = metadata.distribution
    monkeypatch.setattr(metadata, "distribution", lambda k: version if k in ("anny", "torch", "roma") else original(k))

    class Child:
        def __init__(self, *, prewarm=False, cache_dir=None):
            self._prewarming = prewarm
            self.queries = []
            self.closed = False
            calls.append(self)

        def ask(self, kw):
            self._prewarming = False
            self.queries.append(kw)
            static = dict.fromkeys(bm._STATIC, np.arange(2))
            static.update(bone_labels=["a", "b"], bone_parents=[-1, 0])
            values = {k: np.array([kw["age"]], dtype=np.float64) for k in bm._REST} if kw else {}
            return static, values

        def close(self):
            self.closed = True

    monkeypatch.setattr(bm, "_AnnyChild", Child)
    bm.prepare_anny()
    assert len(calls) == 1 and calls[0].closed
    assert len(calls[0].queries) == 1 + len(household.ROLES)
    return calls, version, source


def test_installed_profiles_are_portable_and_do_not_start_children(prepared, tmp_path, monkeypatch):
    calls, _, _ = prepared
    moved = tmp_path / "another.npz"
    moved.write_bytes(bm._REST_FILE.read_bytes())
    monkeypatch.setattr(bm, "_REST_FILE", moved)
    bm.prepare_anny(check_only=True)
    bm.prepare_anny()
    arrays = bm._AnnyArrays()
    with bm.anny_session():
        assert bm.prewarm_anny()
        assert arrays.bone_labels == ["a", "b"] and arrays.bone_parents == [-1, 0]
        for kw in calls[0].queries:
            out = arrays(dict(reversed(kw.items())))
            assert out["rest_vertices"].numpy()[0] == kw["age"]
            out["rest_vertices"][0] = 999
            arrays.faces[0] = 999
            assert arrays(kw)["rest_vertices"][0] == kw["age"]
            assert arrays.faces.numpy()[0] == 0
        assert bm._child is None
    assert len(calls) == 1


def test_custom_profiles_missing_files_and_external_data_use_the_child(prepared, monkeypatch):
    calls, _, _ = prepared
    kw = calls[0].queries[0]
    original = bm._REST_FILE.read_bytes()
    arrays = bm._AnnyArrays()
    custom = dict(kw, age=0.123)
    with bm.anny_session():
        arrays(custom)
        arrays(kw)
        arrays(custom)
    assert calls[1].queries == [custom, custom] and calls[1].closed
    monkeypatch.setenv("ANNY_ROOT_DIR", "/custom")
    arrays(kw)
    assert calls[2].closed and bm._REST_FILE.read_bytes() == original
    monkeypatch.delenv("ANNY_ROOT_DIR")
    bm._REST_FILE.unlink()
    bm.prepare_anny(check_only=True)
    arrays(kw)
    assert calls[3].closed and not bm._REST_FILE.exists()


def test_corruption_and_input_changes_invalidate_preparation(prepared, monkeypatch):
    calls, version, source = prepared
    original = bm._REST_FILE.read_bytes()
    kw = calls[0].queries[0]
    with np.load(bm._REST_FILE, allow_pickle=False) as archive:
        data = dict(archive)
    data["faces"][0] += 1
    np.savez(bm._REST_FILE, allow_pickle=False, **data)
    assert bm._prepared(kw) is None
    bm._REST_FILE.write_bytes(original[:100])
    with pytest.raises(RuntimeError, match="setup"):
        bm.prepare_anny(check_only=True)
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(lambda _: bm.prepare_anny(), range(3)))
    assert len(calls) == 2
    assert bm._prepared(kw) is not None
    with monkeypatch.context() as patch:
        patch.setattr(bm, "_ANNY_CHILD", "changed")
        assert bm._prepared(kw) is None
    with monkeypatch.context() as patch:
        patch.setattr(version, "version", "2")
        assert bm._prepared(kw) is None
    source.write_text("different implementation")
    assert bm._prepared(kw) is None


def test_interrupted_rebuild_keeps_previous_file(prepared, monkeypatch):
    calls, version, _ = prepared
    version.version = "2"
    before = bm._REST_FILE.read_bytes()

    def fail(self, kw):
        raise RuntimeError("interrupted")

    monkeypatch.setattr(bm._AnnyChild, "ask", fail)
    with pytest.raises(RuntimeError, match="interrupted"):
        bm.prepare_anny()
    assert calls[-1].closed
    assert bm._REST_FILE.read_bytes() == before
    assert list(bm._REST_FILE.parent.iterdir()) == [bm._REST_FILE]


def test_blend_keeps_individual_checkpoint_thresholds():
    from scipy.spatial.transform import Rotation

    from robocare.resident.body import Body

    body = Body.__new__(Body)
    body.m = SimpleNamespace(
        geom_quat=np.zeros((3, 4)),
        geom_pos=np.zeros((3, 3)),
        geom_size=np.zeros((3, 3)),
        geom_rbound=np.zeros(3),
        geom_aabb=np.zeros((3, 6)),
    )
    body._blend = [(i, bone, None, None) for i, bone in enumerate(("root", "root", "spine05"))]
    body._blend_ids = np.arange(3)
    body._blend_runs = [(0, "root"), (2, "spine05")]
    body._blend_start = Rotation.identity(3)
    body._blend_rotation = np.zeros((3, 3))
    body._blend_linear = [(np.zeros(shape), np.ones(shape)) for shape in ((3, 3), (3, 3), 3, (3, 6))]
    body._w, body._uniform_blend = {}, False
    body.sit_weights = lambda: {"root": 0.5, "spine05": 0.3}
    body.update_shape(force=True, saved={0: 0.50001, 1: 0.4, 2: 0.3})
    body.update_shape()
    np.testing.assert_array_equal(body.m.geom_rbound, [0.50001, 0.5, 0.3])
    body.update_shape(force=True)
    assert body._uniform_blend
    body.sit_weights = lambda: {"root": 0.6, "spine05": 0.30001}
    body.update_shape()
    np.testing.assert_array_equal(body.m.geom_rbound, [0.6, 0.6, 0.3])


def test_resident_body_and_proxy_registration_release_their_scene():
    import gc
    import weakref

    from robocare.physics import model
    from robocare.resident import body, contact_body, resident_in_home

    if not bm._read_rest(bm._REST_FILE):
        pytest.skip("resident profiles are not installed")

    def build():
        human = resident_in_home.make_old_person()
        m, d = model.build(dict(assets="", world=""), [human])
        resident = body.Body(m, d, human, posture="edge")
        assert body.body_of(m) is resident
        assert m in contact_body._CONTACT
        contact_body.resident_geom_mask(m)
        return weakref.ref(m), weakref.ref(d), weakref.ref(resident)

    for _ in range(2):
        refs = build()
        gc.collect()
        assert all(ref() is None for ref in refs)


def test_resident_contact_age_resets_across_separation_and_rule_changes():
    import mujoco

    from robocare.resident import contact_body, opening

    m = mujoco.MjModel.from_xml_string("""<mujoco>
        <option timestep=".001" integrator="discrete" cone="elliptic"/>
        <worldbody><body name="chair"><geom type="plane" size="1 1 .1"/></body>
        <body pos="0 0 .0999"><freejoint/><geom name="part" size=".1" mass="1"/></body></worldbody>
    </mujoco>""")
    d = mujoco.MjData(m)
    part = m.geom("part").id
    person = SimpleNamespace(geoms=[part])
    mask = np.arange(m.ngeom) == part
    for step in range(251):
        d.time = step * 0.001
        d.qpos[2] = 0.3 if 0 < step < 150 else 0.0999
        mujoco.mj_forward(m, d)
        count = contact_body.friction_reference(m, d, ref=(0.003, 1.0), mask=mask)
        assert count == (1 if step == 250 else 0)
    assert opening.resident_contacts(m, d, person)[0][3] == "support"
    assert opening.resident_contacts(m, d, person, cover="chair")[0][3] == "cover"
    assert opening.resident_contacts(m, d, person, support="bed")[0][3] == "other"

"""roboaide.names.resolve: ids of named model objects, prefixes, and an UnknownName (a KeyError) with similar names for a typo."""
import mujoco
import pytest

from roboaide.names import KINDS, UnknownName, resolve

XML = """<mujoco><worldbody><body name="kettle_lid"><joint name="kettle_hinge"/><geom name="kettle_cap" size=".01"/>
<site name="kettle_spout"/></body></worldbody></mujoco>"""


@pytest.fixture(scope="module")
def model():
    return mujoco.MjModel.from_xml_string(XML)


def test_resolves_each_kind(model):
    assert resolve(model, "body", "kettle_lid") == model.body("kettle_lid").id
    assert resolve(model, "joint", "kettle_hinge") == model.joint("kettle_hinge").id
    assert resolve(model, "geom", "kettle_cap") == model.geom("kettle_cap").id
    assert resolve(model, "site", "kettle_spout") == model.site("kettle_spout").id


def test_prefix(model):
    assert resolve(model, "body", "lid", prefix="kettle_") == model.body("kettle_lid").id


def test_unknown_name_lists_similar_names(model):
    with pytest.raises(UnknownName) as e:
        resolve(model, "joint", "kettle_hinje")
    assert isinstance(e.value, KeyError)
    assert "kettle_hinje" in str(e.value) and "'kettle_hinge'" in str(e.value)


def test_unknown_name_without_similar_names_counts_them(model):
    with pytest.raises(UnknownName, match=r"the model has 1 joints"):
        resolve(model, "joint", "zzz")


def test_not_a_string_is_unknown(model):
    with pytest.raises(UnknownName):
        resolve(model, "body", None)


def test_unknown_kind(model):
    with pytest.raises(ValueError, match="no name kind"):
        resolve(model, "bone", "kettle_lid")
    assert [k for k, _, _ in KINDS][:2] == ["body", "joint"]

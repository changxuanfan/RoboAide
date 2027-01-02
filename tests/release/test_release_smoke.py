"""Release checks that also run in a source checkout without the scene pack."""

import tomllib
from email.parser import BytesParser
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import mujoco
import pytest

from robocare import catalog
from tools import build_catalog, check_catalog, smoke_catalog
from tools.smoke_tiago import check_dynamics

ROOT = Path(__file__).resolve().parents[2]


def test_request_index_matches_source_and_fixed_assignments():
    check_catalog.check()


def test_standalone_wheel_has_matching_version_and_only_public_tasks(tmp_path):
    version = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    name = f"robocare_catalog-{version}-py3-none-any.whl"
    for directory in ("one", "two"):
        build_catalog.build(tmp_path / directory)
    first = tmp_path / "one" / name
    assert first.read_bytes() == (tmp_path / "two" / name).read_bytes()
    with ZipFile(first) as wheel:
        metadata = BytesParser().parsebytes(wheel.read(f"robocare_catalog-{version}.dist-info/METADATA"))
        assert metadata["Version"] == version
        credits = {"LICENSE", "NOTICE"} | {str(p.relative_to(ROOT)) for p in (ROOT / "docs/licenses").glob("*.txt")}
        assert set(metadata.get_all("License-File")) == credits
        for name in credits:
            assert wheel.read(f"robocare_catalog-{version}.dist-info/licenses/{name}") == (ROOT / name).read_bytes()
        prefix = "robocare_catalog/benchmark/"
        public = {
            p.relative_to(ROOT / "benchmark").as_posix() for p in (ROOT / "benchmark").glob("*/tasks/*/public.yaml")
        }
        assert len(public) == 120
        assert {p.removeprefix(prefix) for p in wheel.namelist() if p.startswith(prefix)} == public | {"requests.json"}


def test_installed_catalog_rejects_old_wheel_even_if_requests_unchanged(monkeypatch):
    monkeypatch.setattr(smoke_catalog, "metadata", SimpleNamespace(version=lambda name: "0.0.0"))
    with pytest.raises(ValueError, match="Installed robocare-catalog 0.0.0"):
        smoke_catalog.smoke(installed=True)


def test_robot_smoke_rejects_warnings_instability_and_nonfinite_state():
    model = mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><body><joint/><geom size=".01"/></body></worldbody></mujoco>'
    )
    b = SimpleNamespace(data=mujoco.MjData(model), unstable=False)
    assert check_dynamics(b) == 0
    b.data.warning.number[0] = 2
    with pytest.raises(RuntimeError, match="2 warnings"):
        check_dynamics(b)
    b.data.warning.number[0] = 0
    b.unstable = True
    with pytest.raises(RuntimeError, match="Unstable"):
        check_dynamics(b)
    b.unstable = False
    b.data.qacc[0] = float("nan")
    with pytest.raises(RuntimeError, match="Non-finite"):
        check_dynamics(b)


def test_design_labels_cover_every_request_once():
    import csv

    with (ROOT / "benchmark/design.csv").open(encoding="utf-8", newline="") as stream:
        labels = list(csv.DictReader(stream))
    assert all(all(row.values()) for row in labels)
    assert sorted(row["id"] for row in labels) == sorted(key for key, _ in catalog.services())

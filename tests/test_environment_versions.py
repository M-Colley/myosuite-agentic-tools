"""Verify that MuJoCo providers agree before advertising simulator skills."""

import importlib.metadata
from unittest.mock import Mock

import pytest

from myosuite_agentic_tools import probes


@pytest.mark.parametrize(
    ("mujoco", "core", "usable"),
    [("3.11.0", None, True), ("4.2.0", "4.2.0", True), ("3.11.0", "4.2.0", False)],
)
def test_mujoco_providers(
    monkeypatch: pytest.MonkeyPatch, mujoco: str, core: str | None, usable: bool
) -> None:
    versions = {
        "MyoSuite": "3.2.0",
        "mujoco": mujoco,
        "mujoco-core": core,
        "myo-sim": "0.3.0",
        "gymnasium": "1.4.0",
        "piqp": "0.6.0",
        "mink": "1.5.0",
        "mjlab": "1.6.2",
        "mujoco-warp": mujoco,
        "torch": "2.12.0",
    }
    monkeypatch.setattr(probes, "_package_version", versions.get)
    result = probes.probe_environment({})
    for key in ("cpu", "biomechanics", "mjlab"):
        assert result["capabilities"][key] is usable
    assert result["versions"].get("mujoco_core") == core


def test_mixed_providers_do_not_import_checkout(monkeypatch: pytest.MonkeyPatch) -> None:
    def version(dist_name: str) -> str:
        versions = {"mujoco": "3.11.0", "mujoco-core": "4.2.0"}
        if dist_name not in versions:
            raise importlib.metadata.PackageNotFoundError(dist_name)
        return versions[dist_name]

    monkeypatch.setattr(importlib.metadata, "version", version)
    monkeypatch.setattr(probes, "_module_available", lambda name: name == "myosuite")
    import_module = Mock(side_effect=ImportError("broken MuJoCo installation"))
    monkeypatch.setattr(importlib, "import_module", import_module)
    result = probes.probe_environment({})
    import_module.assert_not_called()
    assert result["versions"]["mujoco"] == "3.11.0"
    assert result["versions"]["mujoco_core"] == "4.2.0"
    assert result["capabilities"]["cpu"] is False

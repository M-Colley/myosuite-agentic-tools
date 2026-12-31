"""Verify that MuJoCo providers agree before advertising simulator skills."""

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

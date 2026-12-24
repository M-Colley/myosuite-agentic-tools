"""Live integration and mutation tests against MyoSuite and MuJoCo."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import pytest

from myosuite_agentic_tools.config import AgenticConfig
from myosuite_agentic_tools.probes import (
    inspect_anatomy,
    probe_environment,
    search_envs_and_terms,
    summarize_rollout_biomechanics,
    validate_env_contract,
)
from myosuite_agentic_tools.runner import ProbeRunner

pytest.importorskip("myosuite")
pytest.importorskip("mujoco")


def test_probe_environment_detects_cpu_and_biomechanics() -> None:
    info = probe_environment({})
    caps = info["capabilities"]
    assert caps["cpu"] is True
    assert caps["biomechanics"] is True
    assert info["versions"]["mujoco"] is not None


def test_inspect_anatomy_recipe_and_coupled_joints() -> None:
    recipes_out = inspect_anatomy({"list_recipes": True})
    assert "elbow_standard" in recipes_out["recipes"]

    elbow = inspect_anatomy({"recipe": "elbow_standard"})
    assert elbow["counts"]["n_muscles"] == 6
    assert elbow["physics"]["integrator"] == "Euler"
    assert all(act["peak_force"] > 0 for act in elbow["actuators"] if act["is_muscle"])
    assert any(
        j["exact_regex"].startswith("^") and j["exact_regex"].endswith("$")
        for j in elbow["joints"]
    )

    leg = inspect_anatomy({"env_id": "myoLegWalk-v0", "query": "knee", "limit": 20})
    assert len(leg["joints"]) > 0
    assert any(j["in_equality_constraint"] for j in leg["joints"])


def test_search_envs_and_terms_catalog() -> None:
    res = search_envs_and_terms({"query": "ElbowPose", "kind": "env"})
    ids = {e["env_id"] for e in res["envs"]}
    assert "myoElbowPose1D6MRandom-v0" in ids

    feat = search_envs_and_terms({"query": "sarcopenia", "kind": "feature"})
    rwd = search_envs_and_terms({"query": "pose", "kind": "reward"})
    if feat["terms_available"]:
        assert any(t["name"] == "sarcopenia" for t in feat["terms"])
        assert len(rwd["terms"]) > 0
    else:
        assert feat["terms"] == rwd["terms"] == []


def test_validate_env_contract_passes_valid_env_and_catches_mutations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    valid = validate_env_contract({"env_id": "myoElbowPose1D6MRandom-v0", "steps": 5})
    assert valid["passed"] is True
    assert valid["checks"]["obs_space_float32"] is True
    assert valid["checks"]["obs_space_unbounded"] is True
    assert valid["checks"]["seeded_reset_deterministic"] is True

    import myosuite

    real_make_env = myosuite.make_env

    class _BadEnvWrapper(gym.Wrapper):
        def __init__(self, env: gym.Env, mode: str) -> None:
            super().__init__(env)
            self._mode = mode
            if mode == "clipped_f64":
                shape = env.observation_space.shape
                assert shape is not None
                self.observation_space = gym.spaces.Box(
                    low=-1.0, high=1.0, shape=shape, dtype=np.float64
                )
            self._counter = 0

        def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> Any:
            obs, info = self.env.reset(seed=seed, options=options)
            if self._mode == "nondet":
                self._counter += 1
                obs = np.asarray(obs, dtype=np.float32) + float(self._counter)
            return obs, info

    for bad_mode, expected_failure in (
        ("clipped_f64", "float32"),
        ("nondet", "not deterministic"),
    ):
        monkeypatch.setattr(
            myosuite,
            "make_env",
            lambda env_id, *a, _m=bad_mode, **kw: _BadEnvWrapper(
                real_make_env(env_id, *a, **kw), _m
            ),
        )
        mutated = validate_env_contract(
            {"env_id": "myoElbowPose1D6MRandom-v0", "steps": 3, "check_parity_baseline": False}
        )
        assert mutated["passed"] is False
        assert any(expected_failure in msg for msg in mutated["failures"])


def test_summarize_rollout_biomechanics_and_subprocess_bridge() -> None:
    summary = summarize_rollout_biomechanics(
        {
            "env_id": "myoElbowPose1D6MRandom-v0",
            "steps": 15,
            "episodes": 1,
            "seed": 7,
            "policy": "random",
            "features": ["sarcopenia"],
        }
    )
    bio = summary["biomechanics"]
    assert bio["n_muscles"] == 6
    assert bio["squared_activation"] >= 0.0
    assert 0.0 <= bio["muscle_saturation_fraction"] <= 1.0
    assert bio["mean_wasted_torque_nm"] >= 0.0
    for item in bio["top_cocontracting_dofs"]:
        assert 0.0 <= item["cocontraction_index"] <= 1.0

    proc = subprocess.run(
        [sys.executable, "-m", "myosuite_agentic_tools.probes", "probe_environment"],
        input="{}",
        text=True,
        capture_output=True,
        timeout=60,
        check=True,
    )
    assert "__MYOSUITE_AGENTIC_JSON__" in proc.stdout

    runner = ProbeRunner(AgenticConfig(myosuite_python=sys.executable))
    assert runner.run("probe_environment")["capabilities"]["cpu"] is True


def test_mcp_stdio_isolates_native_mujoco_warnings() -> None:
    import json

    req = (
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 99,
                "method": "tools/call",
                "params": {
                    "name": "inspect_model_anatomy",
                    "arguments": {"recipe": "elbow_standard"},
                },
            }
        ).encode("utf-8")
        + b"\n"
    )
    proc = subprocess.run(
        [sys.executable, "-m", "myosuite_agentic_tools.mcp_server"],
        input=req,
        capture_output=True,
        timeout=60,
        check=True,
    )
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    assert len(lines) == 1
    resp = json.loads(lines[0].decode("utf-8"))
    assert resp["id"] == 99
    assert resp["result"]["isError"] is False
    anatomy = json.loads(resp["result"]["content"][0]["text"])
    assert anatomy["counts"]["n_muscles"] == 6


def test_rollout_missing_checkpoint_raises_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Checkpoint not found"):
        summarize_rollout_biomechanics(
            {"env_id": "myoElbowPose1D6MRandom-v0", "policy": str(tmp_path / "policy.zip")}
        )


def test_rollout_uses_the_checkpoint_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from myosuite import make_env
    from myosuite.utils import checkpoint_utils

    env = make_env("myoElbowPose1D6MRandom-v0")
    action = np.full(env.action_space.shape, 0.7, dtype=np.float32)

    class Model:  # the parts of a Stable-Baselines3 model that load_policy uses
        observation_space, action_space = env.observation_space, env.action_space

        def predict(self, obs: Any, deterministic: bool) -> tuple[Any, None]:
            return action, None

    monkeypatch.setattr(checkpoint_utils, "load_sb3_model", lambda path: Model())
    checkpoint = tmp_path / "policy.zip"
    checkpoint.touch()
    summary = summarize_rollout_biomechanics(
        {"env_id": "myoElbowPose1D6MRandom-v0", "policy": str(checkpoint), "steps": 5, "seed": 3}
    )

    env.reset(seed=3)
    expected = sum(float(env.step(action)[1]) for _ in range(5))
    env.close()
    assert summary["mean_return"] == pytest.approx(expected, abs=1e-5)

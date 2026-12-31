"""Runtime MyoSuite introspection, contract verification, and biomechanics probes."""

from __future__ import annotations

import contextlib
import importlib
import importlib.metadata
import importlib.util
import io
import json
import pickle
import re
import shutil
import sys
from pathlib import Path
from typing import Any

_STDOUT_SENTINEL = "__MYOSUITE_AGENTIC_JSON__"


def _module_available(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _package_version(dist_name: str, module_name: str | None = None) -> str | None:
    try:
        return importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        if module_name and _module_available(module_name):
            mod = importlib.import_module(module_name)
            ver = getattr(mod, "__version__", None)
            return str(ver) if ver is not None else "installed"
        return None


def probe_environment(payload: dict[str, Any]) -> dict[str, Any]:
    """Inspect Python packages, GPU backends, and external tools."""
    myosuite_root = payload.get("myosuite_root")
    instanthmr_python = payload.get("instanthmr_python")
    blender_bin = payload.get("blender_bin")

    if myosuite_root:
        root_str = str(Path(myosuite_root).resolve())
        if root_str not in sys.path:
            sys.path.insert(0, root_str)

    mujoco = _package_version("mujoco", "mujoco")
    core = _package_version("mujoco-core")
    mixed_mujoco = (mujoco or "").startswith("3.") and (core or "").startswith("4.")

    def version(dist: str, module: str) -> str | None:
        # Importing a checkout can load the conflicting native libraries.
        return _package_version(dist, None if mixed_mujoco else module)

    versions = {
        "python": sys.version.split()[0],
        "myosuite": version("MyoSuite", "myosuite"),
        "mujoco": mujoco,
        "mujoco_core": core,
        "myo_sim": version("myo-sim", "myo_sim"),
        "gymnasium": version("gymnasium", "gymnasium"),
        "piqp": version("piqp", "piqp"),
        "mink": version("mink", "mink"),
        "torch": version("torch", "torch"),
        "mjlab": version("mjlab", "mjlab"),
        "mujoco_warp": version("mujoco-warp", "mujoco_warp"),
    }

    cuda_available = False
    if versions["torch"] is not None:
        try:
            import torch

            cuda_available = bool(torch.cuda.is_available())
        except Exception:
            cuda_available = False

    checkout_ok = bool(
        myosuite_root
        and (Path(myosuite_root) / "myosuite" / "__init__.py").is_file()
        and (Path(myosuite_root) / "scripts").is_dir()
    )
    cpu_ok = not mixed_mujoco and all(
        versions[k] is not None for k in ("myosuite", "mujoco", "myo_sim", "gymnasium")
    )
    biomechanics_ok = cpu_ok and versions["piqp"] is not None and versions["mink"] is not None
    mjlab_ok = (
        cpu_ok
        and versions["mjlab"] is not None
        and versions["mujoco_warp"] is not None
        and versions["torch"] is not None
    )
    instanthmr_ok = shutil.which("myosuite-instanthmr-extract") is not None or bool(
        instanthmr_python and Path(instanthmr_python).is_file()
    )
    resolved_blender = (
        (shutil.which(blender_bin) or (blender_bin if Path(blender_bin).is_file() else None))
        if blender_bin
        else shutil.which("blender")
    )

    capabilities = {
        "checkout": checkout_ok,
        "cpu": cpu_ok,
        "biomechanics": biomechanics_ok,
        "mjlab": mjlab_ok,
        "cuda": cuda_available,
        "instanthmr": instanthmr_ok,
        "blender": resolved_blender is not None,
    }
    return {
        "python_executable": sys.executable,
        "myosuite_root": myosuite_root,
        "versions": versions,
        "capabilities": capabilities,
        "resolved_blender": resolved_blender,
    }


def _compile_target_model(
    *, env_id: str | None = None, recipe: str | None = None
) -> tuple[Any, str]:
    import myosuite  # noqa: F401
    from myosuite import make_env
    from myosuite.core import model_recipes  # noqa: F401
    from myosuite.core.model_builder import build_from_recipe

    if bool(env_id) == bool(recipe):
        raise ValueError("Provide exactly one of 'env_id' or 'recipe'.")

    if recipe:
        model, _ = build_from_recipe(recipe)
        return model, f"recipe:{recipe}"

    assert env_id is not None
    env = make_env(env_id)
    try:
        model = env.unwrapped.model.__copy__()
    finally:
        env.close()
    return model, f"env:{env_id}"


def inspect_anatomy(payload: dict[str, Any]) -> dict[str, Any]:
    """Inspect bodies, joints, couplings, sites, muscles, and muscle groups of a model."""
    import mujoco
    import numpy as np

    if payload.get("list_recipes"):
        from myosuite.core import model_recipes  # noqa: F401
        from myosuite.core.model_builder import _RECIPES, _SPEC_RECIPES

        names = sorted(set(_RECIPES) | set(_SPEC_RECIPES))
        return {"recipes": names, "count": len(names)}

    env_id = payload.get("env_id")
    recipe = payload.get("recipe")
    query_str = str(payload.get("query") or "").strip()
    limit = int(payload.get("limit", 100))
    pattern = re.compile(query_str, re.IGNORECASE) if query_str else None

    def _matches(text: str) -> bool:
        return True if pattern is None else bool(pattern.search(text))

    model, source = _compile_target_model(env_id=env_id, recipe=recipe)
    from myo_sim.physics.muscle_strength import peak_force

    fmg_map: dict[str, Any] = {}
    group_defs: dict[str, Any] = {}
    try:
        from myosuite.core.muscle_groups import FUNCTIONAL_MUSCLE_GROUPS, MUSCLE_FMG

        fmg_map = dict(MUSCLE_FMG)
        group_defs = dict(FUNCTIONAL_MUSCLE_GROUPS)
    except Exception:
        fmg_map = {}
        group_defs = {}

    coupled_joint_ids: set[int] = set()
    for eq_idx in range(model.neq):
        if int(model.eq_type[eq_idx]) == int(mujoco.mjtEq.mjEQ_JOINT):
            coupled_joint_ids.add(int(model.eq_obj1id[eq_idx]))
            if int(model.eq_obj2id[eq_idx]) >= 0:
                coupled_joint_ids.add(int(model.eq_obj2id[eq_idx]))

    jnt_type_names = {
        int(mujoco.mjtJoint.mjJNT_FREE): "free",
        int(mujoco.mjtJoint.mjJNT_BALL): "ball",
        int(mujoco.mjtJoint.mjJNT_SLIDE): "slide",
        int(mujoco.mjtJoint.mjJNT_HINGE): "hinge",
    }
    integrator_names = {
        int(mujoco.mjtIntegrator.mjINT_EULER): "Euler",
        int(mujoco.mjtIntegrator.mjINT_RK4): "RK4",
        int(mujoco.mjtIntegrator.mjINT_IMPLICIT): "implicit",
        int(mujoco.mjtIntegrator.mjINT_IMPLICITFAST): "implicitfast",
    }

    bodies = [
        model.body(i).name
        for i in range(model.nbody)
        if model.body(i).name and _matches(model.body(i).name)
    ][:limit]

    joints: list[dict[str, Any]] = []
    for j in range(model.njnt):
        name = model.joint(j).name or f"joint_{j}"
        if not _matches(name):
            continue
        limited = bool(model.jnt_limited[j])
        jrange = (
            [float(model.jnt_range[j, 0]), float(model.jnt_range[j, 1])]
            if limited
            else None
        )
        joints.append(
            {
                "name": name,
                "exact_regex": f"^{re.escape(name)}$",
                "type": jnt_type_names.get(int(model.jnt_type[j]), str(int(model.jnt_type[j]))),
                "qposadr": int(model.jnt_qposadr[j]),
                "dofadr": int(model.jnt_dofadr[j]),
                "range": jrange,
                "in_equality_constraint": j in coupled_joint_ids,
            }
        )
        if len(joints) >= limit:
            break

    sites: list[dict[str, Any]] = []
    for s in range(model.nsite):
        sname = model.site(s).name or f"site_{s}"
        if not _matches(sname):
            continue
        body_id = int(model.site_bodyid[s])
        sites.append({"name": sname, "body": model.body(body_id).name})
        if len(sites) >= limit:
            break

    is_muscle = model.actuator_gaintype == mujoco.mjtGain.mjGAIN_MUSCLE
    peak_forces = peak_force(model)
    model_actuator_names: set[str] = set()
    actuators: list[dict[str, Any]] = []
    for a in range(model.nu):
        aname = model.actuator(a).name or f"actuator_{a}"
        model_actuator_names.add(aname)
        group_val = fmg_map.get(aname)
        haystack = f"{aname} {group_val or ''}"
        if not _matches(haystack):
            continue
        actuators.append(
            {
                "name": aname,
                "is_muscle": bool(is_muscle[a]),
                "peak_force": float(np.round(peak_forces[a], 4)),
                "functional_group": group_val,
            }
        )
        if len(actuators) >= limit:
            break

    active_groups: dict[str, list[str]] = {}
    for gname, members in group_defs.items():
        present = sorted(m for m in members if m in model_actuator_names)
        if present and (_matches(gname) or any(_matches(m) for m in present)):
            active_groups[str(gname)] = present

    return {
        "source": source,
        "counts": {
            "nq": int(model.nq),
            "nv": int(model.nv),
            "nu": int(model.nu),
            "n_muscles": int(np.sum(is_muscle)),
            "nbody": int(model.nbody),
            "njnt": int(model.njnt),
            "nsite": int(model.nsite),
            "ntendon": int(model.ntendon),
            "neq": int(model.neq),
        },
        "physics": {
            "timestep": float(model.opt.timestep),
            "integrator": integrator_names.get(
                int(model.opt.integrator), str(int(model.opt.integrator))
            ),
        },
        "bodies": bodies,
        "joints": joints,
        "sites": sites,
        "actuators": actuators,
        "functional_groups": active_groups,
    }


def search_envs_and_terms(payload: dict[str, Any]) -> dict[str, Any]:
    """Search registered MyoSuite environments, recipes, and pure MDP terms."""
    import myosuite  # noqa: F401
    from myosuite.core import model_recipes  # noqa: F401
    from myosuite.core.model_builder import _RECIPES, _SPEC_RECIPES
    from myosuite.core.registry import _ENV_REGISTRY
    from myosuite.terms import catalog as term_catalog

    query_str = str(payload.get("query") or "").strip()
    kind = payload.get("kind")
    limit = int(payload.get("limit", 50))
    pattern = re.compile(query_str, re.IGNORECASE) if query_str else None

    def _matches(text: str) -> bool:
        return True if pattern is None else bool(pattern.search(text))

    baseline_dir = Path(myosuite.__file__).resolve().parent / "tests" / "parity_baselines"

    envs: list[dict[str, Any]] = []
    if kind in (None, "", "all", "env"):
        for env_id in sorted(_ENV_REGISTRY):
            meta = _ENV_REGISTRY[env_id]
            entry_point = str(meta.get("entry_point") or "")
            haystack = f"{env_id} {entry_point} {' '.join(meta.get('models', ()))}"
            if not _matches(haystack):
                continue
            envs.append(
                {
                    "env_id": env_id,
                    "entry_point": entry_point,
                    "max_episode_steps": meta.get("max_episode_steps"),
                    "models": list(meta.get("models", ())),
                    "mjlab_task_kwargs": bool(meta.get("mjlab_task_kwargs", False)),
                    # The MyoSuite wheel has no tests, so only a checkout can tell.
                    "has_parity_baseline": (
                        (baseline_dir / f"{env_id}.pkl").is_file()
                        if baseline_dir.is_dir()
                        else None
                    ),
                }
            )
            if len(envs) >= limit:
                break

    recipes: list[str] = []
    if kind in (None, "", "all", "recipe"):
        for rname in sorted(set(_RECIPES) | set(_SPEC_RECIPES)):
            if _matches(rname):
                recipes.append(rname)
                if len(recipes) >= limit:
                    break

    terms: list[dict[str, Any]] = []
    if kind not in ("env", "recipe"):
        cat_kind = str(kind) if kind and kind not in ("all", "") else None
        entries = term_catalog.catalog(kind=cat_kind)
        if query_str:
            entries = term_catalog.search(entries, query_str)
        terms = [entry.to_dict() for entry in entries[:limit]]

    return {
        "envs": envs,
        "recipes": recipes,
        "terms": terms,
        "counts": {
            "total_registered_envs": len(_ENV_REGISTRY),
            "returned_envs": len(envs),
            "returned_recipes": len(recipes),
            "returned_terms": len(terms),
        },
    }


def validate_env_contract(payload: dict[str, Any]) -> dict[str, Any]:
    """Verify MyoSuite CPU contract, seeded reset determinism, and optional parity baseline."""
    import gymnasium as gym
    import myosuite
    import numpy as np
    from myosuite import make_env

    env_id = str(payload["env_id"])
    steps = int(payload.get("steps", 5))
    seed = int(payload.get("seed", 42))
    check_baseline = bool(payload.get("check_parity_baseline", True))
    check_mjlab = bool(payload.get("check_mjlab_cfg", False))

    checks: dict[str, Any] = {}
    failures: list[str] = []

    env = make_env(env_id)
    try:
        obs_space = env.observation_space
        is_box = isinstance(obs_space, gym.spaces.Box)
        if is_box:
            is_f32 = obs_space.dtype == np.float32
            is_unbounded = bool(
                np.all(np.isneginf(obs_space.low)) and np.all(np.isposinf(obs_space.high))
            )
            checks["obs_space_float32"] = is_f32
            checks["obs_space_unbounded"] = is_unbounded
            if not is_f32:
                failures.append(f"observation_space.dtype is {obs_space.dtype}, expected float32")
            if not is_unbounded:
                failures.append("observation_space bounds are clipped; expected (-inf, +inf)")

        rng = np.random.default_rng(seed)
        actions = [
            rng.uniform(
                low=np.maximum(env.action_space.low, -1.0),
                high=np.minimum(env.action_space.high, 1.0),
            ).astype(env.action_space.dtype)
            for _ in range(steps)
        ]

        obs_a, _ = env.reset(seed=seed)
        traj_obs_a = [np.asarray(obs_a)]
        traj_rwd_a: list[float] = []
        step_tuple_ok = True
        finite_ok = bool(np.isfinite(obs_a).all())
        rwd_keys_ok = True

        for act in actions:
            step_out = env.step(act)
            if len(step_out) != 5:
                step_tuple_ok = False
                failures.append(f"step() returned {len(step_out)}-tuple, expected 5-tuple")
                break
            obs_step, rwd, terminated, truncated, info = step_out
            obs_arr = np.asarray(obs_step)
            rwd_val = float(rwd)
            if not (np.isfinite(obs_arr).all() and np.isfinite(rwd_val)):
                finite_ok = False
            rwd_dict = info.get("rwd_dict") if isinstance(info, dict) else None
            if isinstance(rwd_dict, dict) and not {"dense", "done"}.issubset(rwd_dict):
                rwd_keys_ok = False
            traj_obs_a.append(obs_arr)
            traj_rwd_a.append(rwd_val)
            if terminated or truncated:
                break

        obs_b, _ = env.reset(seed=seed)
        traj_obs_b = [np.asarray(obs_b)]
        traj_rwd_b: list[float] = []
        for act in actions[: len(traj_rwd_a)]:
            obs_step, rwd, terminated, truncated, _ = env.step(act)
            traj_obs_b.append(np.asarray(obs_step))
            traj_rwd_b.append(float(rwd))
            if terminated or truncated:
                break

        max_obs_diff = float(
            max(np.max(np.abs(a - b)) for a, b in zip(traj_obs_a, traj_obs_b, strict=True))
        )
        max_rwd_diff = (
            float(max(abs(a - b) for a, b in zip(traj_rwd_a, traj_rwd_b, strict=True)))
            if traj_rwd_a
            else 0.0
        )
        deterministic = max_obs_diff == 0.0 and max_rwd_diff == 0.0
        if not step_tuple_ok:
            checks["step_returns_5_tuple"] = False
        else:
            checks["step_returns_5_tuple"] = True
        checks["finite_obs_and_reward"] = finite_ok
        checks["rwd_dict_has_dense_and_done"] = rwd_keys_ok
        checks["seeded_reset_deterministic"] = deterministic
        checks["max_seeded_obs_diff"] = max_obs_diff
        checks["max_seeded_rwd_diff"] = max_rwd_diff

        if not finite_ok:
            failures.append("Non-finite observation or reward encountered during rollout")
        if not rwd_keys_ok:
            failures.append("info['rwd_dict'] missing required keys {'dense', 'done'}")
        if not deterministic:
            failures.append(
                f"reset(seed={seed}) not deterministic: "
                f"max_obs_diff={max_obs_diff}, max_rwd_diff={max_rwd_diff}"
            )

        cpu_timestep = float(env.unwrapped.model.opt.timestep)
    finally:
        env.close()

    baseline_path = (
        Path(myosuite.__file__).resolve().parent / "tests" / "parity_baselines" / f"{env_id}.pkl"
    )
    if check_baseline and baseline_path.is_file():
        obs_atol = 1e-6
        rwd_atol = 1e-6
        try:
            from myosuite.tests.test_parity import RELAXED_OBS_ATOL, RELAXED_RWD_ATOL

            obs_atol = float(RELAXED_OBS_ATOL.get(env_id, 1e-6))
            rwd_atol = float(RELAXED_RWD_ATOL.get(env_id, 1e-6))
        except Exception:
            obs_atol = 1e-6
            rwd_atol = 1e-6

        records: list[dict[str, Any]] = pickle.loads(baseline_path.read_bytes())
        if records:
            replay_env = make_env(env_id)
            try:
                replay_env.reset()
                current_np_state: Any = None
                max_base_obs_err = 0.0
                max_base_rwd_err = 0.0
                flags_match = True
                for rec in records:
                    if rec["episode_np_state"] is not current_np_state:
                        current_np_state = rec["episode_np_state"]
                        replay_env.unwrapped.np_random.bit_generator.state = current_np_state
                        replay_env.reset()
                    robs, rrwd, rterm, rtrunc, _ = replay_env.step(rec["action"])
                    max_base_obs_err = max(
                        max_base_obs_err,
                        float(np.max(np.abs(np.asarray(robs) - rec["obs"]))),
                    )
                    max_base_rwd_err = max(
                        max_base_rwd_err, abs(float(rrwd) - float(rec["rwd"]))
                    )
                    if bool(rterm) != bool(rec["terminated"]) or bool(rtrunc) != bool(
                        rec["truncated"]
                    ):
                        flags_match = False
                checks["parity_baseline_checked"] = True
                checks["parity_steps_replayed"] = len(records)
                checks["parity_obs_atol"] = obs_atol
                checks["parity_rwd_atol"] = rwd_atol
                checks["parity_max_obs_err"] = max_base_obs_err
                checks["parity_max_rwd_err"] = max_base_rwd_err
                checks["parity_flags_match"] = flags_match
                if max_base_obs_err > obs_atol:
                    failures.append(
                        f"Parity baseline obs drift {max_base_obs_err:.3e} > atol {obs_atol:.3e}"
                    )
                if max_base_rwd_err > rwd_atol:
                    failures.append(
                        f"Parity baseline rwd drift {max_base_rwd_err:.3e} > atol {rwd_atol:.3e}"
                    )
                if not flags_match:
                    failures.append("Parity baseline terminated/truncated flags diverged")
            finally:
                replay_env.close()
    else:
        checks["parity_baseline_checked"] = False

    if check_mjlab:
        import myosuite.envs.myo.backends.mjlab  # noqa: F401
        from mjlab.tasks.registry import load_env_cfg

        cfg = load_env_cfg(env_id)
        mjlab_dt = float(cfg.sim.mujoco.timestep)
        checks["mjlab_timestep_matches_cpu"] = abs(mjlab_dt - cpu_timestep) <= 1e-12
        if not checks["mjlab_timestep_matches_cpu"]:
            failures.append(
                f"mjlab timestep ({mjlab_dt}) != CPU timestep ({cpu_timestep}); "
                "use mujoco_cfg_from_model()"
            )

    return {
        "env_id": env_id,
        "passed": len(failures) == 0,
        "checks": checks,
        "failures": failures,
    }


def summarize_rollout_biomechanics(payload: dict[str, Any]) -> dict[str, Any]:
    """Run seeded CPU episode(s) and compute effort, saturation, and co-contraction metrics."""
    import mujoco
    import numpy as np
    from myosuite import make_env
    from myosuite.biomechanics.effort import (
        MUSCLE_SATURATION_MARGIN,
        cocontraction_index,
        muscle_saturation,
        squared_activation,
        wasted_torque,
    )
    from myosuite.core.config import EnvConfig

    env_id = str(payload["env_id"])
    steps = int(payload.get("steps", 50))
    episodes = int(payload.get("episodes", 1))
    seed = int(payload.get("seed", 0))
    policy_mode = str(payload.get("policy", "zero"))
    feature_args = list(payload.get("features") or [])
    scales = payload.get("scales")
    total_mass = payload.get("total_mass")

    features: tuple[Any, ...] = ()
    if feature_args:
        from myosuite.utils.feature_cli import parse_feature_args

        cli_tokens: list[str] = []
        for item in feature_args:
            cli_tokens.extend(["--feature", str(item)])
        features, _ = parse_feature_args(cli_tokens)

    overrides: dict[str, Any] = {}
    if scales is not None:
        overrides["scales"] = scales
    if total_mass is not None:
        overrides["total_mass"] = float(total_mass)

    cfg = EnvConfig(env_id=env_id, features=features)
    env = make_env(cfg, backend="cpu", **overrides)

    policy_fn = None
    if policy_mode not in {"zero", "random"}:
        from myosuite.utils.checkpoint_utils import load_policy

        policy_fn = load_policy(env, Path(policy_mode).expanduser(), strict=True)

    try:
        model = env.unwrapped.model
        data = env.unwrapped.data
        is_muscle = model.actuator_gaintype == mujoco.mjtGain.mjGAIN_MUSCLE
        muscle_indices = np.flatnonzero(is_muscle)
        muscle_names = [model.actuator(int(i)).name for i in muscle_indices]
        dof_names: list[str] = []
        for d_idx in range(model.nv):
            j_id = int(model.dof_jntid[d_idx])
            dof_names.append(model.joint(j_id).name or f"dof_{d_idx}")

        rng = np.random.default_rng(seed)
        ep_returns: list[float] = []
        ep_lengths: list[int] = []
        ep_solved: list[bool] = []
        all_act: list[np.ndarray] = []
        all_ctrl: list[np.ndarray] = []
        all_forces: list[np.ndarray] = []
        all_moments: list[np.ndarray] = []

        for ep in range(episodes):
            obs, _ = env.reset(seed=seed + ep)
            ep_ret = 0.0
            ep_len = 0
            solved_flag = False
            for _ in range(steps):
                if policy_mode == "zero":
                    action = np.zeros(env.action_space.shape, dtype=env.action_space.dtype)
                elif policy_mode == "random":
                    action = rng.uniform(
                        low=np.maximum(env.action_space.low, -1.0),
                        high=np.minimum(env.action_space.high, 1.0),
                    ).astype(env.action_space.dtype)
                else:
                    assert policy_fn is not None
                    out = policy_fn(obs)
                    action = np.asarray(out[0] if isinstance(out, tuple) else out, dtype=np.float32)

                obs, rwd, terminated, truncated, info = env.step(action)
                ep_ret += float(rwd)
                ep_len += 1
                if isinstance(info, dict) and bool(info.get("solved", False)):
                    solved_flag = True

                if len(muscle_indices) > 0:
                    if model.na > 0 and len(data.act) >= len(muscle_indices):
                        act_addrs = model.actuator_actadr[muscle_indices]
                        valid_act = act_addrs >= 0
                        step_act = np.where(
                            valid_act,
                            data.act[np.maximum(act_addrs, 0)],
                            data.ctrl[muscle_indices],
                        )
                    else:
                        step_act = data.ctrl[muscle_indices].copy()
                    step_ctrl = np.clip(data.ctrl[muscle_indices].copy(), 0.0, 1.0)
                    dense_moment = np.zeros((model.nu, model.nv), dtype=np.float64)
                    mujoco.mju_sparse2dense(
                        dense_moment,
                        data.actuator_moment,
                        data.moment_rownnz,
                        data.moment_rowadr,
                        data.moment_colind,
                    )
                    all_act.append(step_act.copy())
                    all_ctrl.append(step_ctrl)
                    all_forces.append(-data.actuator_force[muscle_indices].copy())
                    all_moments.append(-dense_moment[muscle_indices, :].copy())

                if terminated or truncated:
                    break

            ep_returns.append(ep_ret)
            ep_lengths.append(ep_len)
            ep_solved.append(solved_flag)

        biomechanics: dict[str, Any] = {"n_muscles": len(muscle_indices)}
        if all_act:
            act_arr = np.stack(all_act, axis=0)
            ctrl_arr = np.stack(all_ctrl, axis=0)
            force_arr = np.stack(all_forces, axis=0)
            moment_arr = np.stack(all_moments, axis=0)

            sq_act = float(squared_activation(act_arr))
            sat_frac = float(muscle_saturation(ctrl_arr, margin=MUSCLE_SATURATION_MARGIN))
            wasted = np.asarray(wasted_torque(moment_arr, force_arr), dtype=np.float64)
            cci = np.asarray(cocontraction_index(moment_arr, force_arr), dtype=np.float64)

            per_muscle_sat = np.mean(
                (ctrl_arr <= MUSCLE_SATURATION_MARGIN)
                | (ctrl_arr >= 1.0 - MUSCLE_SATURATION_MARGIN),
                axis=0,
            )
            top_sat_idx = np.argsort(-per_muscle_sat)[:5]
            top_cci_idx = np.argsort(-cci)[:5]

            biomechanics.update(
                {
                    "squared_activation": round(sq_act, 6),
                    "muscle_saturation_fraction": round(sat_frac, 6),
                    "mean_wasted_torque_nm": round(float(np.mean(wasted)), 6),
                    "max_wasted_torque_nm": round(float(np.max(wasted)), 6),
                    "top_cocontracting_dofs": [
                        {
                            "dof": dof_names[int(i)],
                            "cocontraction_index": round(float(cci[int(i)]), 4),
                        }
                        for i in top_cci_idx
                        if float(cci[int(i)]) > 0.0
                    ],
                    "top_saturated_muscles": [
                        {
                            "muscle": muscle_names[int(i)],
                            "saturation_fraction": round(float(per_muscle_sat[int(i)]), 4),
                        }
                        for i in top_sat_idx
                        if float(per_muscle_sat[int(i)]) > 0.0
                    ],
                }
            )

        return {
            "env_id": env_id,
            "episodes": episodes,
            "mean_return": round(float(np.mean(ep_returns)), 6),
            "mean_length": round(float(np.mean(ep_lengths)), 2),
            "solve_rate": round(float(np.mean(ep_solved)), 4),
            "features": feature_args,
            "biomechanics": biomechanics,
        }
    finally:
        env.close()


OPERATIONS = {
    "probe_environment": probe_environment,
    "inspect_anatomy": inspect_anatomy,
    "search_envs_and_terms": search_envs_and_terms,
    "validate_env_contract": validate_env_contract,
    "summarize_rollout_biomechanics": summarize_rollout_biomechanics,
}


def main() -> None:
    """Subprocess entry point: reads JSON payload on stdin and prints sentinel-wrapped JSON."""
    if len(sys.argv) != 2 or sys.argv[1] not in OPERATIONS:
        ops = "|".join(OPERATIONS)
        sys.stderr.write(f"Usage: python -m myosuite_agentic_tools.probes <{ops}>\n")
        sys.exit(2)

    op_name = sys.argv[1]
    payload = json.loads(sys.stdin.read() or "{}")
    real_stdout = sys.stdout
    captured = io.StringIO()
    try:
        with contextlib.redirect_stdout(captured):
            result = OPERATIONS[op_name](payload)
        envelope = {"ok": True, "result": result}
    except Exception as exc:
        envelope = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    real_stdout.write(f"{_STDOUT_SENTINEL}{json.dumps(envelope)}\n")
    real_stdout.flush()


if __name__ == "__main__":
    main()

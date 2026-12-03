---
name: author-paired-task
description: Create a matched CPU MyoGymnasiumEnv and GPU mjlab ManagerBasedRlEnvCfg under one env_id.
requires: [cpu, checkout]
---

# Authoring a Paired CPU + GPU (`mjlab`) Task

Every supported MyoSuite task has two matched halves under a single `env_id`:
1. **CPU (`MyoGymnasiumEnv`):** `myosuite/envs/myo/tasks/<collection>/<family>/` (`basic`, `challenge`, or `mimic`)
2. **GPU (`mjlab`):** `myosuite/envs/myo/backends/mjlab/tasks/<family>/`

## 1. Search Existing Terms and Recipes First

Before writing any new helper or term:
1. Call `search_envs_and_terms(query=..., kind="all")` to check existing `obs`, `reward`, `termination`, and `action` terms in `myosuite/terms/`.
2. Call `inspect_model_anatomy(list_recipes=True)` to check reusable `ModelBuilder` recipes in `myosuite/core/model_recipes.py`.
3. Pure term functions must use `accessor.array_module()` only (no direct `numpy`/`torch` ops) and operate on batched inputs without Python loops over environments.

## 2. CPU `MyoGymnasiumEnv` Non-Negotiables

- Register with `myosuite.core.registry.register_env(...)` (never `gym.register()`).
- Advance physics with `self._step_physics()` (`mj_step` + `mj_forward`), never `mj_kinematics` alone, and finish with `self._finalize_step(obs_dict, rwd_dict)`.
- `get_reward_dict()` must include `"dense"` and `"done"`.
- Declare observation spaces with `self._unbounded_obs_space(dim)` (`float32`, unclipped).
- Draw all random numbers from `self.np_random` so `reset(seed=...)` fully determines the trajectory.
- Write mocap targets to `data.mocap_pos` / `data.mocap_quat` after `mj_resetData` (writing `model.body_pos` only takes effect on the next reset).

## 3. GPU `mjlab` Twin Non-Negotiables

- Build `MujocoCfg` from the compiled CPU model with `tasks.cpu_reference.mujoco_cfg_from_model(cpu_model)` so `mjlab` inherits Euler integration and exact timestep rather than defaulting to `implicitfast`.
- Anchor joint keys in `InitialStateCfg.joint_pos` (`^knee_angle_r$`) so regex matching does not hit coupling joints.
- Rotate free-joint body-frame angular velocities (`qvel[3:6]`) into world frame before `write_root_state_to_sim`.
- Store per-episode state on a `ManagerTermBase` with `reset(env_ids)` (using `normalize_mjlab_env_ids`), never on the env instance.
- Mask `mujoco_warp` contact buffers against `nacon`.

## 4. Mandatory Verification

1. Run `validate_env_contract(env_id="<your_env_id>", steps=20)` (and `check_mjlab_cfg=True` if `mjlab` is installed).
2. Run repository contract tests:
   ```bash
   "<MYOSUITE_PYTHON>" -m pytest \
       "<MYOSUITE_ROOT>/myosuite/tests/test_registry.py" \
       "<MYOSUITE_ROOT>/myosuite/tests/test_terms_cpu.py" \
       "<MYOSUITE_ROOT>/myosuite/tests/test_parity.py" -v
   ```

---
name: anatomy-and-pathology
description: Inspect model anatomy and run sarcopenia, fatigue, motor-noise, anthropometric scaling, or push-recovery sweeps.
requires: [cpu]
---

# Anatomical Inspection, Pathology Features & Push-Recovery Sweeps

Never guess joint, tendon, site, or muscle names. Always inspect the compiled `MjModel` first.

## 1. Inspect Model Anatomy

Call `inspect_model_anatomy` with either `env_id` (e.g. `"myoLegWalk-v0"`) or `recipe` (e.g. `"elbow_standard"`), using `query` to filter large models:
- Check `joints[*].in_equality_constraint` and `joints[*].exact_regex` before writing joint-name patterns (e.g. `^knee_angle_r$` avoids matching knee coupling joints).
- Check `actuators[*].peak_force` (resolved from MuJoCo `gainprm[3] / acc0` when `force="-1"`) and `functional_groups`.

## 2. Apply Physiological Conditions (`EnvConfig.features`)

Always instantiate environments with `myosuite.make_env` (never `gym.make`):

```python
from myosuite import make_env
from myosuite.core.config import EnvConfig

cfg = EnvConfig(
    env_id="myoElbowPose1D6MRandom-v0",
    features=(
        "sarcopenia",
        "fatigue",
        ("motor-noise", {"motor_noise": {"constant_std": 0.05}}),
    ),
)
env = make_env(cfg, backend="cpu")
```

Available feature names (discoverable via `search_envs_and_terms(kind="feature")`):
- `sarcopenia`, `fatigue`, `reafferentation`, `motor-noise`, `perturbation`.

## 3. Subject Anthropometric Scaling

Tasks with `supports_scales = True` accept `scales` and `total_mass` identically on `cpu` and `mjlab`:

```python
env = make_env(
    "myoLegWalk-v0",
    backend="cpu",
    scales={"femur_r": 1.05, "femur_l": 1.05},
    total_mass=72.0,
)
```

## 4. Runtime Geometry / Mass Edits Invariant

If modifying a compiled `MjModel`'s `geom_type`, `geom_size`, `geom_pos`, `geom_quat`, or `body_mass` at runtime, call:

```python
from myosuite.utils.mujoco_geom_utils import refresh_geom_derived_fields

refresh_geom_derived_fields(model, spec, body_ids)
```

Skipping this leaves stale bounding spheres in MuJoCo >= 3.8, causing silent contact culling.

## 5. Paired Push-Recovery & Effort Comparison

- Quick single-condition rollout diagnostics: call `summarize_rollout_biomechanics(env_id=..., features=["sarcopenia"], policy=...)` to compare solve rate, `squared_activation`, `muscle_saturation_fraction`, `mean_wasted_torque_nm`, and `top_cocontracting_dofs`.
- Full paired push-recovery study with bootstrap confidence intervals:
  ```bash
  "<MYOSUITE_PYTHON>" "<MYOSUITE_ROOT>/scripts/eval_push_recovery.py" \
      --config "<MYOSUITE_ROOT>/scripts/configs/walking_push_48.json" \
      --output-dir runs/push_study
  ```

---
name: biomechanical-analysis
description: Run inverse kinematics, inverse dynamics, static optimization, CMC, and rollout effort/co-contraction analysis.
requires: [cpu, biomechanics]
---

# Biomechanical Analysis (IK, ID, Static Optimization, CMC, Effort)

Use `myosuite.biomechanics` submodules directly (do not rely on `myosuite.biomechanics.__init__` re-exports).

## 1. Inverse Kinematics & Inverse Dynamics

- **Site / Landmark IK (`mink`):** `myosuite.biomechanics.inverse_kinematics` (`solve_ik`)
- **Generalized Joint Forces:** `myosuite.biomechanics.inverse_dynamics` (`required_qfrc`)

## 2. Static Optimization & Computed Muscle Control (CMC)

Estimate muscle activations from kinematics `(qpos, qvel, qacc)` on a compiled `MjModel`:

```python
from myosuite.biomechanics.static_optimization import (
    StaticOptimizationConfig,
    static_optimization,
)

result = static_optimization(
    model,
    qpos,
    qvel,
    qacc,
    config=StaticOptimizationConfig(contact_forces=True, on_failure="warn"),
)
```

Key diagnostics to inspect on `result`:
- `result.status`, `result.primal_residual`, `result.dual_residual` (PIQP or DAQP convergence)
- `result.reserve` — large reserve torques on actuated DOFs flag frames where muscles saturate, poses violate physiological joint ranges, or peak forces are too weak; on floating-base roots without `contact_forces=True`, reserves carry the root residual wrench.
- For closed-loop activation dynamics and forward muscle tracking, use `myosuite.biomechanics.computed_muscle_control`.

## 3. Rollout Effort, Co-Contraction & Saturation

For RL policies or interactive rollouts:
1. Call `summarize_rollout_biomechanics(env_id=..., policy=..., steps=200)` via MCP, or
2. Call `myosuite.biomechanics.effort` directly (`squared_activation`, `wasted_torque`, `cocontraction_index`, `muscle_saturation`).
- Remember MuJoCo 3 stores `data.actuator_moment` sparsely: convert with `mujoco.mju_sparse2dense(dense, data.actuator_moment, data.moment_rownnz, data.moment_rowadr, data.moment_colind)` before computing per-DOF moment arms.

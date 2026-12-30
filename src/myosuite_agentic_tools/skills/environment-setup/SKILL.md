---
name: environment-setup
description: Configure and verify MyoSuite CPU and GPU (mjlab/Warp) environments.
requires: []
---

# MyoSuite Environment Setup & Verification

Use this procedure before running training, retargeting, or biomechanics scripts to ensure package boundaries and interpreter paths are configured without version conflicts.

## 1. Check Current State

Call the `check_environment` MCP tool (or run `myosuite-agentic check-env`). Inspect:
- `capabilities.cpu` (`MyoSuite`, `mujoco<4`, `myo-sim`, `gymnasium`)
- `capabilities.biomechanics` (`piqp`, `mink`)
- `capabilities.mjlab` (`torch`, `mjlab`, `mujoco-warp`)

## 2. Standard Installation Layouts

1. **CPU + Biomechanics (Python 3.10–3.14):**
   ```bash
   "<MYOSUITE_PYTHON>" -m pip install -e "<MYOSUITE_ROOT>[rl]"
   ```
2. **GPU Parallel Training (`mjlab` + MuJoCo Warp, Python 3.10–3.13):**
   ```bash
   "<MYOSUITE_PYTHON>" -m pip install -e "<MYOSUITE_ROOT>[mjlab]"
   ```
   - `MyoSuite` pins `mujoco<4`, `mjviser<0.0.17` (newer `mjviser` pulls `mujoco-core>=4`), and `wandb>=0.22.3,<0.29.0` for `rsl_rl` compatibility. Do not override these pins in an environment for `mjlab` or `mjx`.
   - MuJoCo 4 is experimental in `MyoSuite` 3.2 (Python 3.11+). Use a fresh environment, and install it with `uv pip install --override`, as the [install guide](https://github.com/MyoHub/myosuite/blob/v3.2.0/docs/source/install.rst) describes. An in-place `pip` upgrade from MuJoCo 3 breaks `import mujoco`.

## 3. Smoke Verification

Run the fast tier-1 verification suite from `<MYOSUITE_ROOT>`:

```bash
"<MYOSUITE_PYTHON>" -m pip install pytest
"<MYOSUITE_PYTHON>" -m pytest "<MYOSUITE_ROOT>/myosuite/tests/test_registry.py" -v
"<MYOSUITE_PYTHON>" -m pytest "<MYOSUITE_ROOT>/myosuite/tests/test_terms_cpu.py" -v
```

Or call `validate_env_contract(env_id="myoElbowPose1D6MRandom-v0")` via MCP.

---
name: train-eval-and-parity
description: Train RL policies with mjlab or SB3, evaluate deterministically vs stochastically on CPU, and manage parity baselines.
requires: [cpu, checkout]
---

# Training, Cross-Backend Evaluation & Parity Baselines

MyoSuite trains policies in parallel on `mjlab` (GPU) and plays them back unchanged on the CPU `MyoGymnasiumEnv` twin under the same `env_id`.

## 1. Parallel GPU Training (`mjlab` + RSL-RL)

Requires `capabilities.mjlab`:

```bash
"<MYOSUITE_PYTHON>" "<MYOSUITE_ROOT>/scripts/train_mjlab.py" \
    myoElbowPose1D6MRandom-v0 \
    --env.scene.num-envs 1024 \
    --feature fatigue \
    --feature 'motor-noise={"constant_std": 0.05}'
```

- `--stop-on-success` (enabled by default at `--success-threshold 0.95`) requires **both** training (sampled) and deterministic (mean-action) evaluation success rates to exceed the threshold so deployed checkpoints do not collapse without exploration noise.
- For muscle synergy action maps (DynSyn), train via `<MYOSUITE_ROOT>/training/dynsyn/` (method-specific trainers live in `training/<method>/`, never inside `myosuite/`).

## 2. CPU & GPU Policy Evaluation

Evaluate on the CPU twin (default) or `--backend mjlab`, passing the exact same `--feature` flags used during training:

```bash
"<MYOSUITE_PYTHON>" "<MYOSUITE_ROOT>/scripts/eval_mjlab_policy.py" \
    myoElbowPose1D6MRandom-v0 \
    --checkpoint logs/rsl_rl/myo_elbow_pose/<run_dir> \
    --episodes 10 \
    --video eval.mp4
```

- If training logged high success but CPU evaluation scores low, re-run with `--stochastic` to check whether the policy relies on Gaussian exploration std.
- Write deployment manifests with `<MYOSUITE_ROOT>/scripts/write_checkpoint_manifests.py`; never commit `.pt`, `.pth`, `.onnx`, `.ckpt`, or `.safetensors` weights to git (upload to Hugging Face and pin a revision).

## 3. Parity Baselines

Run frozen parity verification (`atol <= 1e-6` unless explicitly documented in `RELAXED_OBS_ATOL`):

```bash
"<MYOSUITE_PYTHON>" -m pytest "<MYOSUITE_ROOT>/myosuite/tests/test_parity.py" -v
```

Only regenerate a baseline (`scripts/generate_parity_baselines.py --env-id <id>`) when a change intentionally alters that environment's contract, accompanied by a `CHANGELOG.md` and `docs/baseline_checkpoints.md` note.

---
name: blender-muscle-rendering
description: Export CPU rollouts with volumetric muscle geometry and skin meshes to USD and render studio videos in Blender.
requires: [cpu, checkout, blender]
---

# Volumetric Muscle & Skin Rendering in Blender

Export a MyoSuite CPU rollout (`.skn` body skin + volumetric muscle tubes in `myosuite.viz`) to USD and render in Blender.

## 1. Check Prerequisites

Call `check_environment` and confirm `capabilities.cpu`, `capabilities.checkout`, and `capabilities.blender` are `true`. If Blender is installed in a non-standard path, register it first with `set_config(blender_bin="/path/to/blender")`.

## 2. Quick Preview Render

Render a short preview clip first (`--preview`, `--seconds 0.2`) before rendering a full episode:

```bash
"<MYOSUITE_PYTHON>" "<MYOSUITE_ROOT>/scripts/render_blender.py" \
    --env myoHandReorient8-v0 \
    --random \
    --seconds 0.2 \
    --output renders/hand-preview \
    --preview
```

## 3. Policy Rollout Studio Render

Inspect full CLI options (checkpoint input, camera selection, skin/muscle visibility, resolution) with:

```bash
"<MYOSUITE_PYTHON>" "<MYOSUITE_ROOT>/scripts/render_blender.py" --help
```

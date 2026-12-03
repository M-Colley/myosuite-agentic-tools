---
name: video-to-mimic-retargeting
description: Extract human motion from monocular video, GVHMR, or AMASS and retarget to MyoFullBody / MyoLegs for myoMimic-v0.
requires: [cpu, biomechanics, checkout]
---

# Video / Mocap to Musculoskeletal Retargeting (`myoMimic-v0`)

Convert monocular video or motion-capture datasets into kinematically fingerprinted clips compatible with `myoMimic-v0`.

## 1. Stage 1 — Monocular Video Extraction (Optional, Isolated Env)

If starting from raw `.mp4`/`.mov` video, run `myosuite-instanthmr-extract` inside the isolated `tools/instanthmr` environment (`<INSTANTHMR_PYTHON>`):

```bash
"<INSTANTHMR_PYTHON>" -m myosuite_instanthmr.extract \
    --input /path/to/videos \
    --output /path/to/instanthmr_npz
```

For GVHMR captures, convert them first using:

```bash
"<MYOSUITE_PYTHON>" "<MYOSUITE_ROOT>/scripts/mimic/convert_gvhmr.py" --help
```

## 2. Stage 2 — Retargeting & Anthropometric Scaling

Retarget InstantHMR `.npz` clips onto `myofullbody` or `myolegs` using `<MYOSUITE_PYTHON>`:

```bash
"<MYOSUITE_PYTHON>" "<MYOSUITE_ROOT>/scripts/mimic/retarget_instanthmr.py" \
    /path/to/instanthmr_npz \
    --model myofullbody \
    --scale
```

For AMASS / SMPL+H datasets:

```bash
"<MYOSUITE_PYTHON>" "<MYOSUITE_ROOT>/scripts/mimic/retarget_amass.py" --help
```

## 3. Stage 3 — Inspect Diagnostics Before Training

Always inspect the generated `retarget_summary.json`, `retarget_summary.md`, and `retarget_clips.jsonl` before launching RL tracking:
- Check long-gap rejections (`--max-gap-s`, `--on-long-gap`).
- Verify `model_fingerprint` matches the target model (`myofullbody` or `myolegs`).
- Check joint-limit clamping and foot-ground penetration/clearance residuals; poor retargeting causes large root residuals in downstream Inverse Dynamics / CMC and unnatural gait in `myoMimic-v0`.

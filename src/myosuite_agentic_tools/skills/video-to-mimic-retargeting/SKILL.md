---
name: video-to-mimic-retargeting
description: Retarget AMASS motion capture to MyoFullBody for myoMimic-v0. Monocular video and GVHMR input are not in MyoSuite 3.2.0.
requires: [cpu, biomechanics, checkout]
---

# Mocap to Musculoskeletal Retargeting (`myoMimic-v0`)

Convert AMASS motion-capture datasets into kinematically fingerprinted clips compatible with `myoMimic-v0`.

## 1. Video and GVHMR Input (Waiting)

MyoSuite 3.2.0 has no `tools/instanthmr`, `scripts/mimic/retarget_instanthmr.py`, or `scripts/mimic/convert_gvhmr.py`. Do not call them. Monocular video input waits for [MyoSuite pull request 1003](https://github.com/MyoHub/myosuite/pull/1003). GVHMR input waits for [MyoSuite pull request 1004](https://github.com/MyoHub/myosuite/pull/1004), which stacks on 1003. Both pull requests are closed and not merged.

## 2. Retargeting

Retarget AMASS SMPL+H `*_poses.npz` clips onto `myofullbody` using `<MYOSUITE_PYTHON>`. The AMASS data and SMPL+H body models are not part of MyoSuite.

```bash
"<MYOSUITE_PYTHON>" "<MYOSUITE_ROOT>/scripts/mimic/retarget_amass.py" \
    /path/to/amass/KIT \
    --body-models /path/to/amass/body_models/smplh \
    --model myofullbody \
    --trim 3 \
    --report-dir retarget_report
```

`--trim 3` drops three frames at each end, as MuscleMimic's KIT clips do. Clips are written to `~/.cache/myosuite/mimic/myofullbody-<myo_sim version>/` unless `--out-root` is set.

## 3. Inspect Diagnostics Before Training

Always inspect `retarget_summary.json`, `retarget_summary.md`, and `retarget_clips.jsonl` in the report directory before launching RL tracking:
- Check the errors and flagged clips against the thresholds listed in the summary.
- Verify `model_fingerprint` in `retarget_clips.jsonl` matches the target model.
- Check joint-limit violations, foot-ground penetration, and foot sliding; poor retargeting causes large root residuals in downstream Inverse Dynamics / CMC and unnatural gait in `myoMimic-v0`.

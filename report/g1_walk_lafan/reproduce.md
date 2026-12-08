# G1 walking experiment record and playback

[Analysis](analysis.md) · [中文对照版](reproduce.zh-CN.md)

## Inputs and evaluation

The local evaluation on 2026-12-08 used checkout `b277d9a` and the saved environment, agent and engine YAML files beside each run's `model.pt`. The counts below describe remote training. The measurements in the report come from fresh evaluation. The first row identifies the official frozen prior used in both runs.

| File or run manifest | Training samples | SHA-256 of weights |
|---|---:|---|
| [LaFAN](../../data/models/smp_priors/smp_prior_lafan.pt) | — | `93f14378cc9501e7ec2d52387c930320fcccc341580cbe69e17d5a61c667142f` |
| [Steering](../../output/g1_steering_newton17_full_20261109_r01/run_manifest.json) | 2,267,676,672 | `1b12be77f1e4fe5095a45d545903d2dc375bdf720addd999491b890159680ceb` |
| [Location](../../output/g1_location_newton17_full_20261111_r01/run_manifest.json) | 2,280,783,872 | `89167eb1d951437db0cd3f93de45c51a65daa91ae44022ebe5d44da81efde306` |

The [diffusion configuration](../../tools/diffusion_model/config/tinymdm_multi_clip.yaml) specifies TinyMDM. GSI used EMA weights and ten DDPM inference steps in 16 batches of 256. Training used SDS timesteps 22, 15 and 8. The [adapter check](assets/check_adapter.py) first projects the original canonical rotations onto valid Humanoid joint coordinates. It then compares those rotations with the G1 round trip using the angle of the relative quaternion. The aggregate includes all 14 channels, including fixed ones.

[Capture](assets/capture.py) used the WarpSim environment on an RTX 5070 with Newton 1.7.0, Warp 1.18, Torch 2.10.0+cu128 and MuJoCo Warp 3.15. NumPy and Torch seeds were 123 for construction and 20261208 before reset. Each TEST rollout stores the active command before stepping and the resulting state afterward. The initial state is separate. The first terminal frame is included. Later resets are excluded. The fixed test sets both speed limits to 1 and disables random direction. The other runs keep their saved commands.

The three archives [straight](assets/straight.npz), [steering](assets/steering.npz) and [location](assets/location.npz) concatenate episodes in environment order. Split at cumulative lengths. Frame columns are XYZ, root rotation vector and 29 G1 angles. All three initial arrays and both raw and converted GSI banks matched across conditions. Only [one bank](assets/steering_gsi.npz) enters the analysis.

The initial default Steering archive lacks foot forces. A supplementary run with the same seeds and force logging did not reproduce its trajectory bit for bit. We retained the original archive and omitted default Steering from the contact comparison. The linked capture script includes the added logging. The other two runs measure contact when the ground-force vector norm on the corresponding ankle exceeds 0.1 N.

## From archives to figures

1. [Analysis](assets/study.py) fits mean-centered PCA without variance scaling. It writes the [measurements](assets/metrics.json), [playback manifest](assets/pca/analysis.json) and G01–G04. Each block record stores episode index, within-episode offset, global offset, net speed, displacement/path length and task error. Offsets start at zero. Each selected block contributes 30 poses and 21 windows. Displacement starts at the frame immediately preceding the block.
2. [Density estimation](assets/density.py) smooths 384 × 384 histograms with walk-based Scott bandwidths. The standard deviations along PC1 and PC2 are 0.29894 and 0.27416 rad for poses, 1.04732 and 0.79298 rad for windows. The color scale is shared within each row.
3. [Rendering](assets/render.py) uses Newton 1.0 for playback only. The [G1 asset](../../data/assets/g1/g1.xml) supplies the original light and dark materials. Maximum forward-kinematics body-position error against the three recorded policy excerpts was below 0.002 mm. Local views fix the pelvis at 0.75608 m. World views translate only the horizontal origin. [Composition](assets/compare.py) checks the [24 source recordings](assets/gifs/recordings.json) against their hashes and frame timings before synchronizing each set of four.

## Inspect the saved motions

Run from the repository root with the local assets directory present and a CUDA display available. These commands read the saved PCA results. They open complete clips, including the parts outside the GIFs. The first five use the classroom view. The last restores Location root motion for comparison. The GIFs use custom framing and the offsets below.

```powershell
conda activate mimickit-newton
python tools/motion_analysis/play_analysis.py --manifest report/g1_walk_lafan/assets/pca/analysis.json --group walk --mode pose --basis independent --clip 0 --components 3 --view classroom
python tools/motion_analysis/play_analysis.py --manifest report/g1_walk_lafan/assets/pca/analysis.json --group prior --mode pose --basis independent --clip 0 --components 3 --view classroom
python tools/motion_analysis/play_analysis.py --manifest report/g1_walk_lafan/assets/pca/analysis.json --group straight --mode pose --basis independent --clip 40 --components 3 --view classroom
python tools/motion_analysis/play_analysis.py --manifest report/g1_walk_lafan/assets/pca/analysis.json --group steering --mode pose --basis independent --clip 99 --components 3 --view classroom
python tools/motion_analysis/play_analysis.py --manifest report/g1_walk_lafan/assets/pca/analysis.json --group location --mode pose --basis independent --clip 98 --components 3 --view classroom
python tools/motion_analysis/play_analysis.py --manifest report/g1_walk_lafan/assets/pca/analysis.json --group location --mode pose --basis independent --clip 98 --components 3 --view comparison
```

| Group | Clip | First frame offset | Frames | Net speed (m/s) |
|---|---:|---:|---:|---:|
| walk | 0 | 0 | 30 | 1.002 over the full reference |
| prior | 0 | 0 | 10 | — |
| straight | 40 | 30 | 30 | 1.00284 |
| steering | 99 | 90 | 30 | 1.00172 |
| location | 98 | 270 | 30 | 0.98851 |

The repository ignores the local assets directory. Keep it beside the Markdown files when sharing this report. The remote training runs and model files are separate inputs.

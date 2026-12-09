# Experiment Record, Asset Inventory, and Interactive Playback Guide

**English source edition.** [中文对照版](reproduce.zh-CN.md) · [Main Analysis Report](analysis.md) · [Literature Review](literature_review.md)

This record documents the exact frozen inputs, software environments, SHA-256 content identities, plotting script, figure-to-asset map, and **playback-only** interactive commands supporting [analysis.md](analysis.md).

---

## 1. Environments and Frozen Experiment Inputs

All offline analysis, plotting, and interactive 3D playback run from the repository root in the `mimickit-newton` Conda environment. G1 policy rollouts were captured separately in the `WarpSim` Conda environment (**Newton 1.7.0**).

| Role | Conda Env | Physics Backend & Versions | GPU |
|---|---|---|---|
| Spinkick sampling, rollout capture, offline PCA, plotting & all 3D playback | `mimickit-newton` | **Newton 1.0.0**, Warp 1.12.0, MuJoCo 3.5.0, MuJoCo-Warp 3.5.0.2, Torch 2.10.0+cu128 | RTX 5070 |
| G1 Steering / Location rollout capture | `WarpSim` | **Newton 1.7.0**, Warp 1.18.0, MuJoCo 3.15.0, MuJoCo-Warp 3.15.0, Torch 2.10.0+cu128 | RTX 5070 |

### 1.1 Verified Model and Motion Checksums (SHA-256)

| Case | Input Asset | Purpose / Budget | SHA-256 |
|---|---|---|---|
| Case 1 | `data/motions/humanoid/humanoid_spinkick.pkl` | 78 frames @ 60 Hz → resampled 39 frames @ 30 Hz (`WRAP`) | `0e2468b1d2812bf625a6847c8aaa53dceb5cb58a0a0ec8e78f0744656dfc77e3` |
| Case 1 | `data/models/smp_priors/smp_prior_spinkick.pt` | Official frozen single-clip prior (EMA, 50-step DDPM, seed 0, 512 clips) | `86d19ae21efda6d494e4d13801d4a82a41ac1ca4ad971243fba955ea2f71e064` |
| Case 1 | `data/models/smp_humanoid_spinkick_model.pt` | **D** — Official Isaac Gym–trained policy | `339276f5ae545928d302cf987d454ab4a64e4d5eb3f6ba3dce9bc5b77b977bc7` |
| Case 1 | `output/a5000_spinkick_full_r01/model.pt` | **E** — Newton 1.0.0–retrained policy (400,031,744 samples) | `38397cf0447cf279d6384d3317475f7b4f66705e12d7e5a3608b9fc42651000c` |
| Case 2 | `data/models/smp_priors/smp_prior_lafan.pt` | Official frozen multi-clip LaFAN prior (EMA, 10-step DDPM GSI, 4,096 clips) | `93f14378cc9501e7ec2d52387c930320fcccc341580cbe69e17d5a61c667142f` |
| Case 2 | `output/g1_steering_newton17_full_20261109_r01/model.pt` | G1 Steering policy (Newton 1.7.0, 2,267,676,672 samples) | `1b12be77f1e4fe5095a45d545903d2dc375bdf720addd999491b890159680ceb` |
| Case 2 | `output/g1_location_newton17_full_20261111_r01/model.pt` | G1 Location policy (Newton 1.7.0, 2,280,783,872 samples) | `89167eb1d951437db0cd3f93de45c51a65daa91ae44022ebe5d44da81efde306` |

### 1.2 Rollout Capture Protocols & Known Caveats

- **Case 1 (Spinkick paired Newton 1.0.0):** Collected at checkout `b277d9a` via [collect.py](../humanoid_spinkick_transfer/assets/collect.py) in separate processes for **D** and **E** using identical [newton_engine.yaml](../../data/engines/newton_engine.yaml), [smp_humanoid_env.yaml](../../data/envs/smp_humanoid_env.yaml), and [smp_humanoid_agent.yaml](../../data/agents/smp_humanoid_agent.yaml). Construction seed `123`, pre-reset seed `20261007`, deterministic `AgentMode.TEST`, 100 parallel envs, 10 s cap, 30 Hz control / 240 Hz physics, GSI off. All 100 initial 69D state vectors match bit-for-bit. Termination codes `1` and `3` denote failure and timeout. Single-env 4-task migration benchmarks are archived in [output/smp_migration/REPORT.md](../../output/smp_migration/REPORT.md).
- **Case 2 (G1 LaFAN Newton 1.7.0):** Collected at checkout `b277d9a` via [capture.py](../g1_walk_lafan/assets/capture.py) using each run's saved YAML configs under `output/g1_*_newton17_full_*/`. Construction seed `123`, pre-reset seed `20261208`, `AgentMode.TEST`, 100 parallel envs, 20 s cap, 30 Hz control / 240 Hz physics, GSI on (10-step DDPM, 16 batches × 256). Fixed Steering overrides speed min/max to `1.0` and disables random direction. All three initial pose arrays and GSI banks match exactly. *Contact logging note:* the initial default `Steering` capture did not record ankle forces; re-running with the same seeds after adding force logging did not reproduce trajectories bit-for-bit, so the original archive was retained and default `Steering` was excluded from foot-contact statistics (`> 0.1 N` force norm on ankle bodies).
- **Playback fidelity checks:** Replayed 3D world-motion FK origins match recorded simulation body origins within `< 0.001 mm` (Case 1) and `< 0.002 mm` (Case 2).

---

## 2. Asset Management and Unified Figure Regeneration

All visual assets (reused plots, newly re-styled/enhanced plots, GIFs, poster frames, and summary JSON files) are copied into or generated inside `report/smp_pca_analysis/assets/` so the integrated report is self-contained for reading and presentation. Original source folders (`report/humanoid_spinkick/`, `report/humanoid_spinkick_transfer/`, and `report/g1_walk_lafan/`) remain completely unmodified.

To regenerate all re-styled plots (`F01`–`F06`, `F11`, `F12`) and the unified diagnostics ([unified_diagnostics.json](assets/data/unified_diagnostics.json)) via [build_assets.py](assets/scripts/build_assets.py) from the existing frozen `.npz` archives (no simulation or diffusion sampling occurs):

```powershell
conda activate mimickit-newton
python report/smp_pca_analysis/assets/scripts/build_assets.py
```

### Figure-to-Asset Inventory

| Figure ID | Local File (`assets/plots/...`) | Origin | Companion GIFs (`assets/gifs/...`) |
|---|---|---|---|
| **F01** | `F01_spinkick_variance.png` | Redrawn by `build_assets.py` (unified colors) | `spinkick/reference_00_*.gif`, `spinkick/generated_00_*.gif` |
| **F02** | `F02_spinkick_k_error.png` | Redrawn by `build_assets.py` (unified colors) | Same K=1/2/3 local replays |
| **F03** | `F03_spinkick_joint_curves.png` | Redrawn by `build_assets.py` | Same K=1/2/3 local replays |
| **F04** | `F04_spinkick_loadings.png` | Redrawn by `build_assets.py` (separate pose/window scales) | Same K=1/2/3 local replays |
| **F05** | `F05_spinkick_gaussian_vs_kde.png` | Redrawn by `build_assets.py` (2×2 Gaussian vs KDE) | `spinkick/reference_00_full.gif`, `spinkick/generated_00_full.gif` |
| **F06** | `F06_spinkick_denoising_stages.png` | Redrawn by `build_assets.py` (unified colors + SDS range) | `spinkick/stage_t{49,39,29,19,09,00}_sample00.gif` |
| **F07** | `F07_spinkick_shared_pca.png` | Copied verbatim from `humanoid_spinkick_transfer/assets/G12.png` | `spinkick/G15.gif`, `spinkick/G16_00.gif`, `spinkick/G16_01.gif` |
| **F08** | `F08_spinkick_divergence.png` | Copied verbatim from `humanoid_spinkick_transfer/assets/G14.png` | `spinkick/G16_00.gif`, `spinkick/G16_01.gif` |
| **F09** | `F09_g1_shared_pca.png` | Copied verbatim from `g1_walk_lafan/assets/G01.png` (original G1 colors) | `g1/world.gif`, `g1/{walk,prior,straight,steering,location}.gif` |
| **F10** | `F10_g1_compression_speed.png` | Copied verbatim from `g1_walk_lafan/assets/G02.png` (original G1 colors) | `g1/world.gif` |
| **F11** | `F11_g1_screened_pca.png` | Redrawn by `build_assets.py` (original G1 colors, visible Location alpha) | `g1/{straight,steering,location}.gif` |
| **F12** | `F12_g1_paths_knees.png` | Redrawn by `build_assets.py` (original G1 colors + `G1 walk` knee ref) | `g1/world.gif`, `g1/{straight,steering,location}.gif` |
| **A01–A04** | `appendix/A01..A04_*.png` | Copied verbatim from `humanoid_spinkick_transfer/assets/plots/` | `spinkick/generated_00..03_full.gif` (for `A02`) |

Key archived JSON diagnostics in `assets/data/`:
- [spinkick_metrics.json](assets/data/spinkick_metrics.json) · [spinkick_policy_metrics.json](assets/data/spinkick_policy_metrics.json) · [spinkick_decode_diagnostics.json](assets/data/spinkick_decode_diagnostics.json)
- [g1_metrics.json](assets/data/g1_metrics.json) · [g1_adapter.json](assets/data/g1_adapter.json) · [unified_diagnostics.json](assets/data/unified_diagnostics.json)

---

## 3. Interactive 3D Playback Commands (Playback-Only)

Activate the environment once from the repository root (requires CUDA OpenGL display and local archived PCA snapshots):

```powershell
conda activate mimickit-newton
```

Every command below uses `tools/motion_analysis/play_analysis.py` to read existing verified PCA snapshots **without sampling, training, or refitting SVD**. View modes: `--view classroom` shows full local motion above cumulative `K=1/2/3`; `--view local` shows side-by-side fixed-root source vs. reconstruction; `--view comparison` restores native root motion with a tracking camera.

### 3.1 Case 1 — Humanoid Spinkick (Prior & Policies)

Reference and prior classroom compression (`F01`–`F04`):
```powershell
python tools/motion_analysis/play_analysis.py --manifest report/humanoid_spinkick_transfer/assets/data/analysis.json --group reference --clip 0 --mode pose --basis independent --view classroom
python tools/motion_analysis/play_analysis.py --manifest report/humanoid_spinkick_transfer/assets/data/analysis.json --group generated --clip 0 --mode pose --basis independent --view classroom
python tools/motion_analysis/play_analysis.py --manifest report/humanoid_spinkick_transfer/assets/data/analysis.json --group generated --clip 0 --mode window --basis shared --components 29 --view local
```

Reverse denoising snapshots of clip 0 (`F06`, `t = 49` vs. `t = 19` vs. `t = 0`):
```powershell
python tools/motion_analysis/play_analysis.py --manifest report/humanoid_spinkick_transfer/assets/data/analysis.json --group stage_49 --clip 0 --mode pose --basis shared --components 28 --view local
python tools/motion_analysis/play_analysis.py --manifest report/humanoid_spinkick_transfer/assets/data/analysis.json --group stage_19 --clip 0 --mode pose --basis shared --components 28 --view local
python tools/motion_analysis/play_analysis.py --manifest report/humanoid_spinkick_transfer/assets/data/analysis.json --group stage_0 --clip 0 --mode pose --basis shared --components 28 --view local
```

Paired Newton policy rollouts (`F07`, `F08`, and synchronized policy replays — Pair 00 early failure & Pair 01 low-posture timeout):
```powershell
python tools/motion_analysis/play_analysis.py --manifest report/humanoid_spinkick_transfer/assets/policy/analysis.json --group D --mode pose --basis independent --clip 1 --view classroom
python tools/motion_analysis/play_analysis.py --manifest report/humanoid_spinkick_transfer/assets/policy/analysis.json --group E --mode pose --basis independent --clip 1 --view classroom
python tools/motion_analysis/play_analysis.py --manifest report/humanoid_spinkick_transfer/assets/policy/analysis.json --group D --mode pose --basis independent --clip 0 --components 28 --view comparison
python tools/motion_analysis/play_analysis.py --manifest report/humanoid_spinkick_transfer/assets/policy/analysis.json --group D --mode pose --basis independent --clip 1 --components 28 --view comparison
python tools/motion_analysis/play_analysis.py --manifest report/humanoid_spinkick_transfer/assets/policy/analysis.json --group E --mode pose --basis independent --clip 1 --components 28 --view comparison
```

### 3.2 Case 2 — Unitree G1 Walking (LaFAN Prior & Tasks)

Full clips open in the viewer (the GIF excerpts in Section 4 use the offsets listed below: `straight` ep 40 offset 30, `steering` ep 99 offset 90, `location` ep 98 offset 270; each 30 frames / 1.00 s):

```powershell
python tools/motion_analysis/play_analysis.py --manifest report/g1_walk_lafan/assets/pca/analysis.json --group walk --mode pose --basis independent --clip 0 --components 3 --view classroom
python tools/motion_analysis/play_analysis.py --manifest report/g1_walk_lafan/assets/pca/analysis.json --group prior --mode pose --basis independent --clip 0 --components 3 --view classroom
python tools/motion_analysis/play_analysis.py --manifest report/g1_walk_lafan/assets/pca/analysis.json --group straight --mode pose --basis independent --clip 40 --components 3 --view classroom
python tools/motion_analysis/play_analysis.py --manifest report/g1_walk_lafan/assets/pca/analysis.json --group steering --mode pose --basis independent --clip 99 --components 3 --view classroom
python tools/motion_analysis/play_analysis.py --manifest report/g1_walk_lafan/assets/pca/analysis.json --group location --mode pose --basis independent --clip 98 --components 3 --view classroom
python tools/motion_analysis/play_analysis.py --manifest report/g1_walk_lafan/assets/pca/analysis.json --group location --mode pose --basis independent --clip 98 --components 3 --view comparison
```

---

## 4. Versioning and Sharing Notes

Git tracks the four Markdown documents (`analysis.md`, `reproduce.md`, `analysis.zh-CN.md`, `reproduce.zh-CN.md`) under `report/smp_pca_analysis/` while ignoring `assets/` per the repository `.gitignore`. When packaging or presenting this report offline, distribute `report/smp_pca_analysis/assets/` alongside the Markdown files (and keep the archived PCA manifests in `report/humanoid_spinkick_transfer/assets/` and `report/g1_walk_lafan/assets/pca/` if live 3D playback is required).

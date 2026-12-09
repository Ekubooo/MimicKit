# Motion Distributions Under Score-Matching Motion Priors: A PCA Study from Recorded Motion to Physics Execution in Newton

**English source edition.** [中文对照版](analysis.zh-CN.md) · [Literature Review](literature_review.md) · [Experiment record and playback guide](reproduce.md)

Human motion occupies a narrow, structured region inside a high-dimensional space of joint angles. **Principal Component Analysis (PCA)** makes that structure directly observable—showing which joints move together, how much motion amplitude survives low-dimensional compression, and where trajectories sit in a shared coordinate frame. **Score-Matching Motion Priors (SMP)** operate on the same distributional view: a frozen diffusion model captures a complex motion distribution from recorded examples and guides reinforcement learning (RL) policies inside a physics simulator.

This study integrates two complementary MimicKit case studies across three aligned stages—**recorded reference motion**, **samples from a frozen SMP diffusion prior**, and **RL policy rollouts executed in Newton**:

1. **Case 1 — Humanoid Spinkick (Single-Clip Prior & Cross-Engine Migration, Newton 1.0.0):** A single-motion, same-skeleton setting with pure prior imitation (`task = 0.0`, `smp = 1.0`). We examine how PCA recovers joint coordination and amplitude, why a single Gaussian fails to describe a curved motion loop, how reverse diffusion converges onto that loop, and why directly transferring an upstream **Isaac Gym (PhysX)** policy to **Newton** degrades execution while retraining in Newton under the *same frozen prior* restores the reference manifold.
2. **Case 2 — Unitree G1 Walking (Multimodal LaFAN Prior, Cross-Skeleton Adaptation & Task Coupling, Newton 1.7.0):** A robotic control setting pairing the upstream frozen Humanoid LaFAN prior with a kinematic G1 adapter and explicit task objectives (`task = 0.5`, `smp = 0.5`). We compare fixed-speed Steering, variable Steering, and Location against a native G1 walk before and after speed/straightness screening, and separate prior-supervised joints from the six G1 wrist degrees of freedom (DOFs) not modeled by the Humanoid prior.

### Key Findings at a Glance

- **Low-dimensional coordination with non-Gaussian geometry:** Three pose PCs retain **77.06%** of variance in recorded Humanoid Spinkick (**77.49%** in the frozen prior; top-3 loading cosines **0.9986, 0.9977, 0.9824**) and **98.59%** in native G1 walking. Yet both actions trace curved, hollow loops in PC1–PC2: fitting a single Gaussian places maximum density in the empty interior, illustrating why modern priors rely on non-Gaussian neural distributions such as diffusion models.
- **Circular boundary effect in short-window PCA:** Including the 9 `WRAP`-boundary windows of the cyclic spinkick recording reduces the prior's full-subspace window residual from **0.0965 rad to 0.0234 rad (−75.7%)**, showing that most of the apparent off-subspace gap along the bottom of the window loop reflects the finite non-wrapping reference cutoff rather than hallucinated motion.
- **Cross-engine migration breaks policies, not frozen priors:** Upstream Isaac Gym RL policies fail broadly when run directly on Newton 1.0.0 (**0/20** completions in single-env Spinkick, Location, and Dodgeball; **1/20** in Steering). In 100 paired Newton spinkick starts, the Newton-retrained policy achieves lower first-20-step pose deviation than the official policy in **100/100 pairs** (median **0.0500 rad** vs. **0.1414 rad**). Meanwhile, **70 of 78** official-policy timeouts end lying below **0.40 m** pelvis height, proving that episode duration alone cannot verify physical execution without posture and PCA checks.
- **Task objectives reshape a shared multimodal prior on G1:** Under the same frozen LaFAN prior, speed- and straightness-screened blocks near 1 m/s bring fixed and default Steering close together (**0.265 rad** vs. **0.271 rad** K=8 window RMSE), whereas Location retains large deviations (**0.543 rad**, only 22 blocks across 19 episodes) with **25.45%** no-contact flight frames vs. **1.73%** in fixed Steering. Splitting G1's upper limbs confirms both free drift in the 6 prior-unsupervised wrists (wrist RMS **0.349 rad** in Location vs. **0.000 rad** in the prior; shared K=8 wrist residual **0.359 rad**) and genuine divergence across the 23 prior-supervised DOFs (**0.583 rad** vs. **0.287–0.290 rad** window RMSE).

---

## 1. Motivation and Conceptual Foundations

### 1.1 Low-Dimensional Motion Manifolds and PCA

An articulated character is a chain of rigid bodies connected by joints. A **pose** specifies the body configuration at one instant via a **root** (pelvis translation and orientation, 6 coordinates) and local joint **degrees of freedom (DOFs)** in radians (28 local DOFs for Humanoid; 29 for Unitree G1). A **motion clip** orders poses over physical time at a fixed frame rate (FPS). **Forward kinematics (FK)** maps root and joint coordinates to 3D body positions using bone lengths; it is purely geometric and does not test balance, forces, or contact.

Because limbs move in coordinated patterns under skeletal constraints and physical laws, natural human motions occupy a low-dimensional manifold inside the full space of joint angles—a foundational observation in statistical character animation ([GAMES 105, Liu](https://games-cn.org/games105/)). **PCA** extracts orthogonal directions (**principal components**, $u_k$) ordered by data variance so that each sample is approximated from the mean $\mu$ plus a weighted sum of dominant coordinated modes (**scores**, $z_{ik}$). In this report, we use PCA in two strictly distinct ways:

- **Independent fits** fit a separate PCA basis to each collection to measure its internal compactness, component loadings, and own-motion reconstruction quality as retained dimension $K$ increases.
- **Shared reference basis** fits PCA *once* on the recorded reference motion and projects every other group onto those identical axes, allowing direct geometric comparison of where distributions lie. Axes from two independent fits are never compared directly.

### 1.2 From Single-Gaussian Priors to SMP Diffusion Priors and Physics Execution

As developed in classical statistical motion modeling ([GAMES 105](https://games-cn.org/games105/); [Safonova et al., 2004](https://graphics.cs.cmu.edu/nsp/papers/sig04.pdf)), standard PCA is mathematically linked to fitting a **single multivariate Gaussian** $p(x) = \mathcal{N}(\mu, \Sigma)$ to motion data, where poses closer to the mean along principal variances $\sigma_k^2$ receive higher likelihood. Combining a task objective $f(x)$ with a statistical motion prior $p(x)$ yields the classic synthesis formulation:

$$
F(x) = f(x) - w \log p(x).
$$

However, **a single Gaussian distribution is not enough** for real human motion: even a single periodic action forms a curved, hollow loop, and multi-skill locomotion is strongly multimodal. Earlier animation work moved toward Gaussian Mixture Models ([Min et al., 2009](https://dl.acm.org/doi/10.1145/1531326.1531336)) and nonlinear latent embeddings ([Levine et al., 2012](https://dl.acm.org/doi/10.1145/2185520.2185524)), while modern physics-based control uses deep generative models.

**SMP (Score-Matching Motion Priors)** ([Mu et al., 2025/2026](https://arxiv.org/abs/2512.03028); [repository guide](../../docs/README_SMP.md)) trains a compact diffusion model (`TinyMDM`) on 10-frame motion windows, then **freezes** its weights during RL policy training. Instead of computing an explicit density, the frozen denoiser estimates the noisy-data score $s_t(x) = \nabla_x \log p_t(x)$ and supplies an imitation reward via **Score Distillation Sampling (SDS)**, combined with a task reward just like the $f(x) - w \log p(x)$ trade-off. For multi-clip tasks, **Generative State Initialization (GSI)** also draws short 10-frame histories from the frozen prior to reset episodes.

```mermaid
flowchart LR
    R["Recorded Reference Motion"] --> PCA["Shared Reference PCA & Local Analysis"]
    P["Frozen Official SMP Diffusion Prior"] --> S["Reverse DDPM Sampling & Decoding"]
    S --> G["Prior Motion Clips"]
    G --> PCA
    P -. "SDS imitation reward (+ optional GSI)" .-> RL["RL Control Policy"]
    T["Task Objective f(x)"] -. "0.0 (Spinkick) / 0.5 (G1)" .-> RL
    RL --> SIM["Newton Physics Rollouts (1.0 / 1.7)"]
    SIM --> PCA
    PCA --> OUT["Distributions, Errors & Synchronized 3D Replays"]
```

To avoid common misinterpretations throughout this report, four distinctions stay explicit:

1. **PCA score vs. diffusion score:** A *PCA score* is a scalar projection coordinate along a principal axis (rad); a *diffusion score* is the gradient vector $\nabla_x \log p_t(x)$ pointing toward higher noisy-data density. All scatter and trajectory plots show PCA scores.
2. **Sampling vs. decoding vs. PCA reconstruction:** *Sampling* draws a 10-frame feature window from the diffusion prior; *decoding* converts generated features into native joint angles; *PCA reconstruction* approximates an existing clip using $K$ linear components.
3. **Observed points vs. learned prior vs. 2D KDE:** A 2D kernel density estimate (KDE) smooths projected samples in the PC1–PC2 plane; it does not evaluate the high-dimensional likelihood of the neural network, and probability is an integral over area rather than surface height at one point.
4. **Linear PCA as a neutral microscope:** We do *not* whiten coordinates or impose a Gaussian prior via Mahalanobis distance; we use unscaled mean-centered SVD strictly as an interpretable linear coordinate system to inspect non-Gaussian prior and policy distributions.

---

## 2. Experimental Design and Unified Methodology

### 2.1 Overview of the Two Integrated Case Studies

Both cases follow the same three-layer pipeline (**Reference → Frozen Prior → Newton Policy Rollout**) at **30 Hz control** and **240 Hz physics simulation**, while contrasting a single-clip transfer benchmark against a multi-clip, cross-skeleton robotic task:

| Dimension | Case 1: Humanoid Spinkick | Case 2: Unitree G1 Walk (LaFAN) |
|---|---|---|
| **Skeleton & local DOFs** | Canonical Humanoid, **28** local DOFs (ball + hinge) | Unitree G1, **29** local hinge DOFs (6 wrists unmodeled by prior) |
| **Reference motion** | `humanoid_spinkick.pkl` resampled to 30 Hz (**39** frames, 1.267 s, `WRAP`) | `g1_walk.pkl` subsampled 120→30 Hz (**32** frames, 1.033 s, `WRAP`, 1.002 m/s) |
| **Frozen official prior** | `smp_prior_spinkick.pt` (single-clip DiT, EMA, **50-step DDPM**, 512 clips) | `smp_prior_lafan.pt` (multi-clip LaFAN DiT, EMA, **10-step DDPM GSI buffer**, 4,096 clips) |
| **Cross-skeleton adapter** | None (native 114-dim Humanoid features) | `G1LafanAdapter` (114-dim canonical ↔ 29-DoF G1; round-trip RMS **0.0772 rad**) |
| **Task / SMP reward** | Pure imitation (**0.0 / 1.0**), `SDS t = [22, 15, 8]`, GSI off | Steering & Location (**0.5 / 0.5**), `SDS t = [22, 15, 8]`, GSI on + `SMPG1` limit penalty |
| **Physics backend** | **Newton 1.0.0** (`mimickit-newton`), 100 parallel envs, 10 s cap, matched starts | **Newton 1.7.0** (`WarpSim`), 100 parallel envs, 20 s cap, matched starts; Newton 1.0 playback |
| **Primary research question** | How faithfully does the prior match the loop, and what fails when migrating Isaac Gym policies to Newton? | Under one frozen multimodal prior, how do task rewards and cross-skeleton DOFs reshape G1 gaits? |

**Unified color encoding:** Across the entire report, **deep navy** marks recorded reference motion (`#24456a` / `#19354e`), **purple** marks frozen diffusion prior samples (`#8763b4` / `#7751aa`), **teal-green** marks target-aligned policies (Newton-retrained Spinkick `E` `#008174`; fixed `1 m/s` G1 Steering `#07816f`), **medium blue** marks variable G1 Steering (`#2771bc`), and **burnt orange** marks strongly diverging policies (official Isaac-to-Newton Spinkick `D` `#cf5628`; G1 Location `#cc572a`). All G1 plots and 3D MJCF renderings preserve their original colors verbatim.

### 2.2 Representations, PCA Projection, and Error Definitions

For each frame, the 6 root coordinates are excluded from PCA and copied unchanged during reconstruction. Let $q_i \in \mathbb{R}^D$ denote the local DOF vector at frame $i$ ($D = 28$ for Humanoid, $D = 29$ for G1):

- **Pose mode:** Each frame is one sample $x_i = q_i \in \mathbb{R}^D$.
- **Window mode:** $H = 10$ consecutive frames (spanning $0.30\text{ s}$ at 30 Hz, matching SMP's 10-frame horizon) are flattened into $x_i \in \mathbb{R}^{10D}$ with stride 1 strictly within each clip boundary.

Both modes use `float64` mean-centered SVD without feature standardization or whitening. Given mean $\mu$ and unit principal directions $U_K = [u_1, \dots, u_K]$, projection and $K$-component reconstruction are:

$$
z_i = U_K^\top (x_i - \mu), \qquad \hat{x}_i = \mu + U_K z_i.
$$

Cumulative explained variance $\operatorname{EV}(K)$, local coordinate error $\operatorname{RMSE}_{\mathrm{DOF}}$, and 3D spatial body-origin error $\operatorname{RMSE}_{\mathrm{FK}}$ (computed in `float32` CPU FK with the original root preserved) are defined as:

$$
\operatorname{EV}(K) = \frac{\sum_{k=1}^{K} \lambda_k}{\sum_{j=1}^{d} \lambda_j}, \qquad
\operatorname{RMSE}_{\mathrm{DOF}} = \sqrt{\frac{1}{TD}\sum_{i=1}^{T}\|\hat{q}_i - q_i\|_2^2}, \qquad
\operatorname{RMSE}_{\mathrm{FK}} = 100\sqrt{\frac{1}{TB}\sum_{i=1}^{T}\sum_{b=1}^{B}\|\hat{p}_{ib} - p_{ib}\|_2^2}.
$$

**Two window-RMSE conventions are kept distinct:** In own-motion $K$-scans (Section 3.1, Figure F02), reconstructed windows are first merged back into frames via equal-weight overlap averaging before computing framewise $\operatorname{RMSE}_{\mathrm{DOF}}$ and $\operatorname{RMSE}_{\mathrm{FK}}$. In shared-basis $K=8$ comparison tables (Sections 3.4 and 4.2–4.3), window RMSE is computed directly over all $10D$ flattened window coordinates without overlap averaging so that all groups—including 10-frame single-window prior clips—are measured identically.

Because generated clips and policy rollouts are not phase-aligned frame by frame with the reference recording, we never compute unpaired framewise "ground-truth error." Instead, in Case 1 we measure phase-free proximity of any local pose $q \in \mathbb{R}^{28}$ to the 38 linear segments joining consecutive reference frames $r_j$:

$$
d(q) = \min_{1 \le j \le 38,\; 0 \le u \le 1} \frac{\|q - [(1-u)r_j + u r_{j+1}]\|_2}{\sqrt{28}}.
$$

---

## 3. Case 1 — Humanoid Spinkick: Single-Clip Prior and Cross-Engine Migration

The spinkick case isolates five anchored groups: **A** (`reference`, 39 poses / 30 non-wrapping windows), **B** (`generated` frozen prior, 512 independent 10-frame clips = 5,120 poses / 512 windows), **C** (official policy in Isaac Gym—unavailable locally, kept explicit as the cross-backend anchor), **D** (official policy executed in Newton 1.0.0, 24,262 poses / 23,362 windows), and **E** (Newton-retrained policy executed in Newton 1.0.0, 30,000 poses / 29,100 windows).

### 3.1 Low-Dimensional Components, Joint Amplitudes, and Compression

How many linear components recover the dominant structure and joint amplitudes of a dynamic spinkick? Figures F01–F04 evaluate **independent fits** of **A** and **B** against their own unreduced motion.

![F01: Humanoid Spinkick independent PCA explained variance](assets/plots/F01_spinkick_variance.png)

![F02: Humanoid Spinkick own-motion reconstruction error versus K](assets/plots/F02_spinkick_k_error.png)

| Independent Fit | Numerical Rank | EV at K=3 | DOF RMSE at K=3 | FK RMSE at K=3 | FK RMSE at K=8 |
|---|---:|---:|---:|---:|---:|
| A Reference / pose | 28 | 77.06% | 0.1804 rad | 12.50 cm | 2.84 cm |
| B Prior / pose | 28 | 77.49% | 0.1766 rad | 12.94 cm | 2.80 cm |
| A Reference / window | 29 | 80.24% | 0.1525 rad | 8.84 cm | 1.84 cm |
| B Prior / window | 280 | 74.27% | 0.1887 rad | 12.20 cm | 3.14 cm |

In pose space, **A** and **B** follow virtually indistinguishable compression curves: 3 components capture ~77% of variance (~12.5–12.9 cm FK RMSE), while 8 components cut FK body-origin error to **2.80–2.84 cm**. Full-rank own-basis reconstruction recovers stored DOFs to floating-point precision (maximum absolute error `< 4 × 10⁻¹⁵ rad`). Yet aggregate variance can hide sharp local excursions: Figure F03 tracks `right_knee` (hinge DOF 17) and `right_shoulder.z` (highest-variance spherical exponential-map coordinate, DOF 8) on clip 0 (fixed index 0, not cherry-picked). While `K=3` tracks the broad shoulder swing, it visibly flattens the sharp peak and extension of the kicking knee—confirmed directly by the synchronized local 3D replays below.

![F03: Humanoid Spinkick joint amplitude recovery under independent pose PCA](assets/plots/F03_spinkick_joint_curves.png)

| A Reference: Full | K = 1 | K = 2 | K = 3 |
|---|---|---|---|
| ![Ref full](assets/gifs/spinkick/reference_00_full.gif) | ![Ref K1](assets/gifs/spinkick/reference_00_K1.gif) | ![Ref K2](assets/gifs/spinkick/reference_00_K2.gif) | ![Ref K3](assets/gifs/spinkick/reference_00_K3.gif) |

| B Prior clip 0: Full | K = 1 | K = 2 | K = 3 |
|---|---|---|---|
| ![Gen full](assets/gifs/spinkick/generated_00_full.gif) | ![Gen K1](assets/gifs/spinkick/generated_00_K1.gif) | ![Gen K2](assets/gifs/spinkick/generated_00_K2.gif) | ![Gen K3](assets/gifs/spinkick/generated_00_K3.gif) |

Figure F04 inspects the first three independent component loadings with separate color scales for pose (28D) and window (280D) so that temporal wave structure across frames `0..9` remains legible. Each PC coordinates shoulders, hips, torso, and knees simultaneously rather than isolating one named joint. Quantitatively, the absolute cosine similarities between the top-3 independent pose components of **A** and **B** are **0.9986 (PC1)**, **0.9977 (PC2)**, and **0.9824 (PC3)**, confirming that the frozen prior reproduces the reference's dominant linear coordination axes almost identically.

![F04: Humanoid Spinkick pose and window loadings with separate scales](assets/plots/F04_spinkick_loadings.png)

**Resolving the window subspace residual (`WRAP` boundary check):** In window mode, the 30 non-wrapping windows of **A** have rank 29, and projecting **B** onto all 29 reference window components leaves **0.0965 rad DOF RMSE** (**5.23 cm FK RMSE**). However, `humanoid_spinkick.pkl` has `loop_mode = WRAP`, meaning prior training samples 10-frame windows seamlessly across the clip end-to-start boundary. When we add those 9 circular wrap-around windows to **A** (39 circular windows, rank 38), **B**'s full-subspace window residual drops from **0.0965 rad to 0.0234 rad (−75.7%)**, and its $K=8$ window RMSE drops from **0.1241 rad to 0.0777 rad** ([unified diagnostics](assets/data/unified_diagnostics.json)). Thus, roughly three-quarters of the apparent window subspace residual stems from the finite non-wrapping reference cutoff rather than out-of-distribution prior drift.

### 3.2 Why a Single Gaussian Is Not Enough—and How Diffusion Converges

Projecting **A** and **B** onto the shared reference pose basis (Figure F05) directly illustrates the central lesson of statistical motion modeling: **a single Gaussian prior is insufficient even for a single action.**

![F05: Humanoid Spinkick pose single Gaussian versus shared-bandwidth KDE](assets/plots/F05_spinkick_gaussian_vs_kde.png)

In shared pose PC1–PC2, the spinkick traces a curved, hollow loop. A maximum-likelihood single Gaussian (top row) concentrates its highest density right in the empty interior near `(0, 0)` where no valid spinkick pose occurs. A shared-bandwidth KDE (bottom row; reference Scott covariance diagonal `(0.5282, 0.2693) rad²`) preserves the curved boundary and matches closely between **A** and **B**. (We omit window KDE surfaces from the main text because the `N = 30` reference window bandwidth—std `2.47 / 1.79 rad`—over-smooths the window loop; raw window marginals remain in Appendix A.)

To observe how the frozen SMP diffusion model actually constructs samples on this non-Gaussian loop, Figure F06 tracks the predicted clean window estimate $\hat{x}_0^{(t)}$ for the same 512 seeds across reverse DDPM timesteps `t = 49, 39, 29, 19, 9, 0` (where `t = 49` is the *first* reverse-denoising input):

$$
x_t = \sqrt{\bar{\alpha}_t}\,x_0 + \sqrt{1-\bar{\alpha}_t}\,\epsilon, \qquad
\hat{x}_0^{(t)} = \frac{x_t - \sqrt{1-\bar{\alpha}_t}\,\epsilon_\theta(x_t, t)}{\sqrt{\bar{\alpha}_t}}.
$$

Here $x$ denotes a normalized 10 × 114 diffusion feature window (distinct from native DOF PCA vectors), and $\hat{x}_0^{(t)}$ is denormalized and decoded into native 34D motion frames via the repository's `tan_norm_to_quat` and `rot_to_dof` without extra orthogonalization or contact repair.

![F06: Humanoid Spinkick window clean-estimate denoising trajectory across DDPM steps](assets/plots/F06_spinkick_denoising_stages.png)

At `t = 49`, the retained signal $\sqrt{\bar{\alpha}_t}$ is tiny, so noise-prediction error explodes upon division: clean estimates scatter inside the hollow interior and decode into erratic poses (key-body FK consistency error **573.3 cm**, 6D rotation unit-length RMSE **5.11**; see Appendix A). By `t = 39` the loop outline emerges; by **`t = 29 → 19 → 9`**, nearly all 512 windows snap onto the reference contour (including the bottom `WRAP`-transition bridge connecting the open ends of **A**'s 30 non-wrapping windows), and `t = 0` matches the final output bitwise (key-body FK consistency **3.29 cm**). **Crucially, SMP RL training evaluates its SDS reward specifically at `diffusion_steps = [22, 15, 8]`** ([agent config](../../data/agents/smp_humanoid_agent.yaml))—precisely the medium-to-low noise regime in Figure F06 where the frozen denoiser resolves the manifold sharply without high-noise instability.

| t = 49 | t = 39 | t = 29 | t = 19 | t = 9 | t = 0 |
|---|---|---|---|---|---|
| ![t49](assets/gifs/spinkick/stage_t49_sample00.gif) | ![t39](assets/gifs/spinkick/stage_t39_sample00.gif) | ![t29](assets/gifs/spinkick/stage_t29_sample00.gif) | ![t19](assets/gifs/spinkick/stage_t19_sample00.gif) | ![t9](assets/gifs/spinkick/stage_t09_sample00.gif) | ![t0](assets/gifs/spinkick/stage_t00_sample00.gif) |

### 3.3 Cross-Engine Migration: Upstream Isaac Gym Policies Failing on Newton

A central engineering motivation of this study is understanding what happens when **upstream MimicKit SMP checkpoints**—released by the original authors after training in **Isaac Gym (PhysX)** at 30 Hz control / 120 Hz physics—are migrated to **Newton (MuJoCo-Warp / Warp GPU)** at 30 Hz control / 240 Hz physics.

A crucial architectural separation emerged from our migration tests ([migration report](../../output/smp_migration/REPORT.md); [Newton 1.7 migration record](../../docs/NEWTON_1_7_MIGRATION.md)):

- **Frozen diffusion priors transfer cleanly:** `smp_prior_spinkick.pt` and `smp_prior_lafan.pt` operate purely on kinematic feature windows with no simulator state dependency. They load with identical weights and normalizers across Newton 1.0 and Newton 1.7 (and even adapt across skeletons to Unitree G1 in Section 4).
- **Isaac Gym–trained RL control policies fail systematically on Newton 1.0.0:** In controlled single-environment deterministic TEST benchmarks (20 episodes per task across seeds `20261007` and `20261008`, requiring at least 18/20 full-horizon completions for acceptance), all four upstream Humanoid SMP policies fell far short:

| Upstream Isaac Gym Policy | Horizon | Completed (Baseline / Post-FK Fix) | Mean Duration (Baseline / Post-FK Fix) | Failure Mode (Post-FK Fix) |
|---|---:|---:|---:|---|
| Spinkick (`smp_humanoid_spinkick_model.pt`) | 10 s | **0 / 20** · **0 / 20** | 1.142 s · 1.177 s | 20/20 non-foot fall contact |
| Location (`smp_location_humanoid_model.pt`) | 20 s | **0 / 20** · **0 / 20** | 1.823 s · 2.260 s | 20/20 non-foot fall contact |
| Steering (`smp_steering_humanoid_model.pt`) | 20 s | **1 / 20** · **1 / 20** | 3.992 s · 3.992 s | 19/20 non-foot fall contact |
| Dodgeball (`smp_dodgeball_humanoid_model.pt`) | 20 s | **0 / 20** · **0 / 20** | 3.647 s · 3.337 s | 16 falls, 4 ball hits |

**Engineering diagnosis of the migration gap:** Systematic interface audits identified and fixed a real kinematic synchronization bug in Newton 1.0's generic `SimState.eval_fk()`—its ball-joint velocity transform and child body linear-velocity reference disagreed with `SolverMuJoCo` by up to **0.4247** on non-zero test poses, reduced to **0.00079** after fixing the adapter. However, fixing initialization FK alone did not stabilize continuous rollout stepping. Four restricted diagnostic calibrations (quaternion spherical-joint PD drive, contact time constant `0.00833 s`, root-origin velocity reference, and parent-frame ball-joint velocity observation) each regressed at least one of the four demos and were not adopted. Subsequent verification further noted differences between PhysX and MuJoCo-Warp in spherical-joint actuation/limits (converted Humanoid ball joints lacked active limits in Newton 1.0 conversion), solver internal FK body velocities, and contact/constraint handling.

Consequently, **reusing the exact same frozen official diffusion prior while retraining only the RL control policy on the target physics engine** became the practical migration route—first on Newton 1.0.0 for Humanoid Spinkick (below), and later on **Newton 1.7.0 (`WarpSim`)**—which updated the joint state/target layout, spherical-joint transforms, and split contact sensors—for Unitree G1 locomotion (Section 4).

### 3.4 Paired Newton Rollout Analysis in Shared Reference PCA Space (D vs. E)

To observe cross-engine policy failure and recovery directly in motion-distribution space, we ran the official Isaac Gym spinkick checkpoint (**D**) and the Newton-retrained checkpoint (**E**, trained with the same frozen `smp_prior_spinkick.pt`) in **100 parallel Newton 1.0.0 environments** with **bit-identical 69-dimensional initial states** (including velocities) drawn from the recording, deterministic TEST actions, and a 10 s cap.

![F07: Shared pose and window PCA projections across A, B, D, and E](assets/plots/F07_spinkick_shared_pca.png)

Figure F07 places all four collections in the same reference PC1–PC2 coordinate frame:
- **B (Prior, purple)** and **E (Retrained on Newton, teal)** closely trace **A**'s curved outline in both pose and window views (and both populate the bottom `WRAP`-transition bridge).
- **D (Official on Newton, burnt orange)** collapses heavily into the empty interior of the loop—especially in window space, where sustained off-manifold postures accumulate.

| Group | Source & Observations | Pose EV3 (Indep.) | Window EV3 (Indep.) | Shared Pose RMSE, K=8 (rad) | Shared Window RMSE, K=8 (rad) |
|---|---|---:|---:|---:|---:|
| **A** | Reference (39 poses / 30 windows) | 77.06% | 80.24% | 0.0592 | 0.0564 |
| **B** | Frozen Prior (5,120 / 512) | 77.49% | 74.27% | 0.0576 | 0.1241 *(0.0777 WRAP)* |
| **D** | Official on Newton (24,262 / 23,362) | 67.25% | 65.29% | 0.3643 | 0.3960 |
| **E** | Retrained on Newton (30,000 / 29,100) | 79.39% | 75.78% | 0.0585 | 0.1183 |

**When do the controllers diverge—and why episode length misleads:** Figure F08 tracks closest reference pose distance $d(q)$, pelvis height, and active episode counts from reset. Neither **D** nor **E** exhibits any `> π` adjacent DOF branch jumps (max step **0.924 rad** in **D**, **0.672 rad** in **E**).

![F08: Paired pose deviation, pelvis height, and episode survival for D versus E](assets/plots/F08_spinkick_divergence.png)

| Paired Newton 1.0.0 Metric (100 Matched Starts) | D — Official Policy | E — Newton-Retrained Policy |
|---|---:|---:|
| Median of first-20-step episode mean distance $d(q)$ (rad) | **0.1414** | **0.0500** *(lower in 100/100 pairs)* |
| First-20-step shared K=8 pose RMSE (rad) | **0.1365** | **0.0635** |
| All-frame $d(q)$ median / 95th percentile (rad) | 0.4448 / 0.4901 | 0.0354 / 0.0735 |
| Mean recorded duration (s) | 8.087 | 10.000 |
| Time-limit (code 3) / failure flag (code 1) | 78 / 22 | 100 / 0 |
| Median terminal pelvis height (m) | **0.180** | **0.857** |
| Time-limit episodes ending below 0.40 m pelvis height | **70 / 78** *(69 at 0.30 m; 75 at 0.50 m)* | **0 / 100** |
| Upright frames (pelvis ≥ 0.40 m) fraction / K=8 pose RMSE | 22.2% / 0.2673 rad | 100.0% / 0.0585 rad |

Two critical diagnostics emerge from these numbers:
1. **Divergence starts immediately while upright:** The shortest episode lasted 25 steps, so the first 20 post-step frames (0.667 s) give an equal-length, survivorship-bias-free comparison before any termination. **E** beats **D** in **all 100 paired starts** (median $d(q)$ **0.0500 vs. 0.1414 rad**; shared K=8 pose RMSE **0.0635 vs. 0.1365 rad**; for reference, pure kinematic prior **B** has all-frame $d(q)$ median/p95 of **0.0068 / 0.0201 rad**). Even restricting **D** to its 22.2% upright frames (`pelvis ≥ 0.40 m`), its K=8 pose RMSE is **0.2673 rad** versus **0.0585 rad** in **E**.
2. **"Timeout" does not mean upright execution:** Of **D**'s 78 episodes that ran to the 10 s cap, **70 ended collapsed below 0.40 m** (77.8% of all **D** frames lie below 0.40 m, driving the dense orange central mass in Figure F07). Why 70 collapsed episodes continued without triggering forbidden-contact failure under 100 parallel Newton 1.0 environments—contrasting with 20/20 fast falls in the 1-environment test—remains an open simulator-protocol question (pose termination is disabled in `smp_humanoid_env.yaml`, and multi-env contact capacity/sensor behavior is not diagnosed here). Regardless of that termination mechanism, the synchronized 3D replays make the physical difference unmistakable.

**Synchronized 3D PCA compression (Pair 01, steps 1–39, fixed pelvis):** Using each policy's own 100-episode independent pose basis, the synchronized local replay below isolates joint motion from global falling. At step 39, **D**'s full posture folds both legs tightly while `K=3` still extends one leg; **E** remains structured and much easier to reconstruct.

![Synchronized full pose and cumulative K=1/2/3 PCA reconstructions for D and E](assets/gifs/spinkick/G15.gif)

| Policy (Pair 01, first 39 steps) | Full | K = 1 RMSE (rad) | K = 2 RMSE (rad) | K = 3 RMSE (rad) |
|---|---|---:|---:|---:|
| **D** Official on Newton | [Full](assets/gifs/spinkick/D_01_full.gif) | [0.3910](assets/gifs/spinkick/D_01_K1.gif) | [0.3717](assets/gifs/spinkick/D_01_K2.gif) | [0.2979](assets/gifs/spinkick/D_01_K3.gif) |
| **E** Retrained on Newton | [Full](assets/gifs/spinkick/E_01_full.gif) | [0.2686](assets/gifs/spinkick/E_01_K1.gif) | [0.2035](assets/gifs/spinkick/E_01_K2.gif) | [0.1658](assets/gifs/spinkick/E_01_K3.gif) |

**Synchronized 3D world-motion replays:** Retaining measured root translation, height, and orientation reveals both failure modes directly—an early fall flag at step 36 (`1.20 s`, pelvis `0.472 m` in **D** vs. `0.733 m` in **E**) in Pair 00, and full floor collapse (`0.153 m` at `2.03 s` vs. `1.042 m` upright in **E**) persisting through timeout in Pair 01.

| Pair 00 — Early failure flag in D (1.20 s, 36 steps) | Pair 01 — Low-posture collapse during timeout in D (3.00 s, 90 steps) |
|---|---|
| ![Pair 00 world replay](assets/gifs/spinkick/G16_00.gif) | ![Pair 01 world replay](assets/gifs/spinkick/G16_01.gif) |

---

## 4. Case 2 — Unitree G1 Walking: Multimodal LaFAN Prior, Cross-Skeleton Adaptation, and Task Coupling

Case 2 moves from a single-clip, same-skeleton test to full robotic control in **Newton 1.7.0** (`WarpSim`), where the **same upstream frozen Humanoid LaFAN prior** (`smp_prior_lafan.pt`) guides two different Unitree G1 tasks—**Steering** and **Location**—each combining task and prior rewards equally (**0.5 / 0.5**) as in $F(x) = f(x) - w \log p(x)$.

### 4.1 Synchronized World Replay, Prior Provenance, and Cross-Skeleton Adaptation

![Synchronized native G1 movement: walk, fixed Steering, default Steering, and Location](assets/gifs/g1/world.gif)

From left to right, the opening replay shows native `G1 walk`, `Steering 1 m/s` (commanded along `+X` at 1 m/s), default `Steering` (changing speed/direction), and `Location` (moving toward changing destinations), all rendered with G1's original light/dark MJCF materials and aligned at the horizontal start origin while preserving heading, height, and displacement. Each policy excerpt has net speed near 1 m/s—yet even at a glance, **Location** exhibits a deeply crouched, bouncing flight-phase stride rather than an upright walk.

| Group | What Was Measured | Poses | 10-Frame Windows |
|---|---|---:|---:|
| **G1 walk** | Native G1 recording (`g1_walk.pkl`), 120→30 Hz every 4th frame, 1.033 s, 1.002 m/s | 32 | 23 |
| **LaFAN to G1** | 4,096 generated LaFAN histories from the **10-step DDPM GSI buffer**, adapted to G1 | 40,960 | 4,096 |
| **Steering 1 m/s** | Fixed `+X`, `1.0 m/s` command evaluation of the Steering checkpoint (100 envs × 20 s) | 60,000 | 59,100 |
| **Steering** | Default changing velocity (`0.5–5.0 m/s`) and direction every 4–7 s (100 envs × 20 s) | 60,000 | 59,100 |
| **Location** | Default changing destination (`1–10 m`) every 5–10 s (100 envs, up to 20 s) | 56,343 | 55,443 |

Three provenance and control details must be kept explicit when interpreting the G1 results:
1. **Separate reference provenance & 10-step GSI prior:** `g1_walk.pkl` is an independent native G1 comparison axis, *not* the training data of the Humanoid LaFAN prior. The purple `LaFAN to G1` collection comes directly from the policies' shared **GSI initialization bank** (**10-step DDPM** inference with EMA weights, identical across all three evaluation runs), representing the mixed-locomotion prior distribution actually supplied to the policies (unlabeled across standing, walking, and running).
2. **Cross-skeleton adaptation & missing wrist DOFs:** Each LaFAN history has 10 × 114 canonical Humanoid features. `G1LafanAdapter` ([adapter code](../../mimickit/envs/g1_lafan_adapter.py)) solves G1 joint chains within physical limits and adjusts sole clearance, producing 29 local G1 DOFs. Mapping converted poses back to the canonical Humanoid skeleton yields an RMS rotation discrepancy of **0.0772 rad** across all 14 channels, led by the fixed G1 head (**0.2391 rad**) and 2-DOF ankles vs. 3-DOF canonical feet (**0.1173 / 0.1118 rad**; [adapter.json](assets/data/g1_adapter.json)). Crucially, **canonical Humanoid has no wrist joints**: the adapter pins all 6 G1 wrist DOFs to neutral `0.0 rad` in `LaFAN to G1` and ignores wrists when computing SDS rewards.
3. **`SMPG1` physical joint-target protection:** Both G1 policies were trained with `SMPG1Agent` ([smp_g1_agent.py](../../mimickit/learning/smp_g1_agent.py)), adding an actor out-of-range position-target penalty (`physical_target_weight = 1.0`, scale `0.25 rad`) and environment target clipping (including a `0.03 rad` knee lower override), with `action_reg_weight = 0.0`.

### 4.2 Global Distributions and Speed Conditioning in Walk Coordinates

Figures F09 and F10 project all five groups onto the native `G1 walk` shared PC1–PC2 axes and summarize independent compression alongside the 1-second net speed CDF (computed over non-overlapping 1 s blocks after skipping the first second and dropping incomplete or target-change blocks). All plots preserve the exact original G1 palette.

![F09: G1 Walk shared PCA projections across all five groups](assets/plots/F09_g1_shared_pca.png)

![F10: G1 Walk independent PCA compression curves and 1-second net speed CDF](assets/plots/F10_g1_compression_speed.png)

| Group | Pose EV3 (Indep.) | Window EV3 (Indep.) | Shared Pose RMSE, K=8 (rad) | Shared Window RMSE, K=8 (rad) |
|---|---:|---:|---:|---:|
| **G1 walk** *(in-sample)* | 98.59% | 96.27% | 0.0009 | 0.0013 |
| **LaFAN to G1** *(10-step GSI)* | 70.59% | 65.72% | 0.2009 | 0.2553 |
| **Steering 1 m/s** | 91.42% | 89.00% | 0.2052 | 0.2656 |
| **Steering** | 78.69% | 72.09% | 0.2718 | 0.3375 |
| **Location** | 55.07% | 50.64% | 0.4977 | 0.5859 |

| Policy Evaluation (100 Envs, 20 s Cap) | Reaching 20 s | Mean Duration | Eligible 1 s Blocks | Median Net Speed | Share < 0.25 m/s | Task Metric (Median) |
|---|---:|---:|---:|---:|---:|---|
| **Steering 1 m/s** | 100 / 100 | 20.00 s | 1,900 | **0.833 m/s** | 0.00% | 0.173 m/s vel err |
| **Steering** | 100 / 100 | 20.00 s | 1,596 | **2.469 m/s** | 0.06% | 0.204 m/s vel err |
| **Location** | 87 / 100 | 18.78 s | 1,576 | **0.349 m/s** | **32.68%** | 0.282 m goal dist (66.2% ≤ 0.5 m) |

Two structural patterns stand out immediately in Figures F09–F10:
- **Multimodal prior vs. task-sculpted rings:** `LaFAN to G1` spans both a dense central idle/slow cluster near `(0, -0.8)` in window PC1–PC2 and a broader locomotion envelope. `Steering 1 m/s` collapses onto a tight, hollow periodic ring (EV3 **91.42% / 89.00%**), shifted slightly below and inside the `G1 walk` arc—reflecting a lower median speed (**0.833 m/s** vs. the `1.0 m/s` command and `1.002 m/s` native walk, ~17% underspeed) and deeper knee flexion. (Note: we omit the original G1 KDE surface from the main text because computing Scott's rule on only `N = 23` walk windows yields an oversized bandwidth of `1.047 / 0.793 rad` that fills in the hollow `Steering 1 m/s` ring with an artificial central peak where zero observations lie.)
- **Confounding by task speed distribution:** Default `Steering` spends most of its time running (median **2.469 m/s**), widening the ring, while `Location` spends **32.68%** of eligible blocks nearly stationary (`< 0.25 m/s`) lingering near goals (66.20% of frames within 0.50 m; 13 episodes failed early), producing a broad, low-EV3 cloud (**55.07% / 50.64%**). Comparing unscreened rollouts therefore confounds gait style with task speed mix.

### 4.3 Gait Divergence at Matched Speeds—and Separating Unsupervised Wrists

To control for speed and turning, Figure F11 retains only eligible 1-second blocks with net speed in **0.75–1.25 m/s** (shaded band in Figure F10) and straightness (net horizontal displacement / path length) **≥ 90%**, then rebuilds 10-frame windows strictly within each retained block.

![F11: G1 Walk speed- and straightness-screened shared PCA projections](assets/plots/F11_g1_screened_pca.png)

| Screened Condition (0.75–1.25 m/s, ≥ 90% Straight) | Retained Blocks | Episodes | Median Speed | All-29 Pose RMSE | All-29 Window RMSE | **23-DOF Supervised Window RMSE** |
|---|---:|---:|---:|---:|---:|---:|
| **Steering 1 m/s** | 1,900 / 1,900 | 100 | 0.833 m/s | 0.2043 rad | **0.2646 rad** | 0.2871 rad |
| **Steering** | 174 / 1,596 | 52 | 1.016 m/s | 0.2120 rad | **0.2712 rad** | 0.2904 rad |
| **Location** | 22 / 1,576 | 19 | 1.097 m/s | 0.4481 rad | **0.5431 rad** | **0.5825 rad** |

Once speed and direction changes are controlled, default `Steering`'s window residual drops from **0.3375 to 0.2712 rad**, nearly matching fixed `Steering 1 m/s` (**0.2646 rad**)—confirming both rings represent essentially the same walking gait. **Location**, however, yields only **22 blocks across 19 episodes** and still deviates by **0.5431 rad** (over twice Steering's error).

**Decomposing upper-limb residuals (prior-supervised vs. unsupervised wrists):** Because G1 has 6 wrist DOFs that the Humanoid LaFAN prior never supervises (and `action_reg_weight = 0.0`), a critical question is whether Location's high upper-limb residual (**0.542 rad**) is merely free wrist drift. Splitting the 29 DOFs into four anatomical/supervision groups on the screened blocks answers this directly ([unified diagnostics](assets/data/unified_diagnostics.json)):

| Screened Group (Shared K=8 Pose Residual, rad) | Legs (12 DOF, supervised) | Waist (3 DOF, supervised) | Shoulder + Elbow (8 DOF, supervised) | **Wrists (6 DOF, unsupervised)** | Wrist RMS / Std (rad) |
|---|---:|---:|---:|---:|---:|
| **LaFAN to G1** *(full prior, reference check)* | 0.147 | 0.152 | 0.322 | 0.044 *(from mean offset)* | **0.000 / 0.000** |
| **Steering 1 m/s** *(screened)* | 0.133 | 0.091 | 0.326 | **0.142** | 0.146 / 0.066 |
| **Steering** *(screened)* | 0.135 | 0.108 | 0.330 | **0.172** | 0.179 / 0.111 |
| **Location** *(screened)* | **0.315** | **0.419** | **0.645** | **0.359** | **0.349 / 0.292** |

This split yields two clean conclusions:
1. **Cross-skeleton DOF gaps produce measurable drift:** Whereas `LaFAN to G1` keeps all 6 wrists identically at `0.000 rad`, RL policies drift away from neutral—mildly in fixed Steering (wrist RMS `0.146 rad`, std `0.066 rad`; shared K=8 wrist residual `0.142 rad`) and substantially in Location (wrist RMS `0.349 rad`, std `0.292 rad`; shared K=8 wrist residual `0.359 rad`).
2. **Unsupervised wrists do *not* explain away Location's gait divergence:** Excluding all 6 wrists and re-fitting/evaluating strictly on the **23 prior-supervised DOFs** leaves Location's window residual at **0.5825 rad** versus **0.2871 / 0.2904 rad** for the two Steering conditions, driven by real whole-body divergence in shoulders/elbows (**0.645 rad**), waist (**0.419 rad**), and legs (**0.315 rad**).

**Foot contact and knee amplitude evidence:** In every retained block of `Steering 1 m/s` and `Location`, both ankles registered ground force (`> 0.1 N`) at least once; however, instants with **neither foot in contact** (flight phase) accounted for **25.45%** of sampled frames in `Location` versus only **1.73%** in `Steering 1 m/s`. *(Default `Steering` was omitted from contact statistics because its initial archive lacked contact-force logging and a supplementary run with identical seeds did not reproduce trajectories bit-for-bit; see [reproduce.md](reproduce.md).)* Figure F12 locates each representative 1 s excerpt (closest net speed to 1 m/s) along its episode path and compares left/right knee angles directly against native `G1 walk` (dashed gray: left `0.08–1.11 rad`, right `0.18–1.19 rad`). Both Steering excerpts stay more flexed (`~0.5–1.8 rad`), while `Location` operates in a deeply crouched, high-frequency bounding stride (`~0.9–2.25 rad`), explaining both its 25.45% flight fraction and the airborne posture seen in the opening world replay.

![F12: G1 Walk selected episode paths and knee angles versus native G1 walk](assets/plots/F12_g1_paths_knees.png)

### 4.4 Low-Dimensional Posture Survival Under Independent PCA (K = 1, 2, 3)

Echoing the classical *PCA of Walking* visualization ([GAMES 105](https://games-cn.org/games105/)), the synchronized local replays below fix the pelvis at the reference initial height (`0.75608 m`) with identity rotation and reconstruct each group's chosen excerpt using `K = 1, 2, 3` components from its own independent pose basis. Over the three policy excerpts, `K = 3` own-motion DOF RMSE is **0.1477 rad** (`Steering 1 m/s`), **0.0940 rad** (`Steering`), and **0.2492 rad** (`Location`), visually confirming how much broader and harder to compress Location's crouched bounding gait remains.

| Native G1 Walk (first 30 frames, 1.00 s loop) |
|---|
| ![G1 walk K1-K3](assets/gifs/g1/walk.gif) |

| LaFAN to G1 Prior (sample 0, 10 frames, 0.33 s loop) |
|---|
| ![LaFAN prior K1-K3](assets/gifs/g1/prior.gif) |

| Steering 1 m/s (episode 40, steps 31–60, 1.00 s loop) |
|---|
| ![Fixed Steering K1-K3](assets/gifs/g1/straight.gif) |

| Default Steering (episode 99, steps 91–120, 1.00 s loop) |
|---|
| ![Default Steering K1-K3](assets/gifs/g1/steering.gif) |

| Location (episode 98, steps 271–300, 1.00 s loop) |
|---|
| ![Location K1-K3](assets/gifs/g1/location.gif) |

---

## 5. Cross-Case Synthesis, Scope Boundaries, and Conclusions

### 5.1 Comparing the Two SMP Settings Side by Side

| Aspect | Case 1: Humanoid Spinkick | Case 2: Unitree G1 Walk (LaFAN) |
|---|---|---|
| **Prior structure** | Single-clip curved loop; 50-step DDPM closely reproduces reference axes (`|cos| > 0.98`) and loop (`0.0234 rad` full circular window residual) | Multimodal locomotion bank (10-step DDPM GSI) covering idle, walking, and running; adapted across skeletons (`0.0772 rad` round-trip RMS) |
| **Role of task objective $f(x)$** | Absent (`0.0 / 1.0`): policy optimizes pure SDS motion imitation | Strong (`0.5 / 0.5`): velocity-tracking Steering preserves a clean walking ring near 1 m/s; distance-based Location drives a crouched bounding/stopping distribution |
| **Physics-engine lesson** | Upstream Isaac Gym policies collapse directly on Newton 1.0 (both early upright drift and 70/78 low-posture timeouts); retraining in Newton with the *same frozen prior* restores the manifold | Reusing the same frozen LaFAN prior in Newton 1.7 + `SMPG1` target limits yields stable G1 policies, but cross-skeleton DOF gaps allow free wrist drift (wrist RMS `0.349 rad`, K=8 residual `0.359 rad` in Location) |
| **Diagnostic value of PCA** | Separates early dynamics divergence from late floor collapse and exposes why episode length alone is unreliable | Isolates task-speed confounding from true gait divergence and connects low-dimensional ring shifts directly to knee-flexion amplitude and contact modes |

### 5.2 Scope Boundaries and Limitations

To keep conclusions strictly grounded in measured evidence, five explicit boundaries apply:

1. **Single-clip reference bases:** Both reference recordings cover roughly one action cycle (`39` frames for spinkick, `32` frames for G1 walk). Adjacent frames and overlapping windows are temporally correlated, longer episodes receive more frame weight, and a different reference walk could shift G1 residual magnitudes.
2. **Missing native Isaac Gym rollout (Group C) and unresolved 100-env low timeouts:** Without matched-start Isaac Gym trajectories for `D`, Case 1 measures checkpoint performance on Newton rather than directly isolating backend deltas. Likewise, why 70 collapsed official-policy episodes ran to 10 s without contact termination under 100 parallel Newton 1.0 environments (unlike 20/20 rapid falls in 1-env tests) remains open for future engine-level contact debugging.
3. **10-step GSI prior and default Steering contact omission on G1:** `LaFAN to G1` reflects the 10-step DDPM GSI buffer actually used during policy runs rather than a separate 50-step sampling pass; default Steering was omitted from contact statistics to preserve exact archive consistency after adding force logging.
4. **Cross-task confounding:** Between G1 Steering and Location, rewards, target sequences, and trained weights all change together; this observational study quantifies their combined behavior without isolating the causal weight of the prior alone.
5. **Local PCA excludes root dynamics:** Excluding the 6 root coordinates makes posture geometry clean to inspect, but local proximity alone never guarantees balance, heading accuracy, or foot contact. PCA must therefore be read alongside pelvis height, speed, ground contact forces, and world-coordinate 3D replays.

### 5.3 Conclusion

Using unscaled, mean-centered PCA as a transparent coordinate lens across recorded motion, frozen SMP diffusion priors, and Newton physics rollouts connects classical statistical character animation directly to modern physics-based control. Recorded actions form compact yet distinctly non-Gaussian loops that a frozen diffusion prior captures accurately by the medium-to-low noise regime (`t ≈ 29 → 9`) used in SDS training. When executed inside a physics engine, however, **distribution alignment is governed by dynamics and task coupling as much as by the prior**: direct Isaac Gym–to–Newton policy transfer breaks down immediately while retraining in Newton under the *same frozen prior* recovers the reference loop, and on Unitree G1 a shared multimodal prior supports strikingly different physical gaits depending on how task rewards, speed profiles, and unmodeled joints interact with physics.

---

## Appendix A. Decoding Diagnostics, Supplementary Plots, and References

### A.1 Diffusion Feature-to-Native Decoding Consistency (Case 1)

Each Humanoid diffusion frame outputs 114 features: root position (3), root 6D rotation (6), 14 joint 6D rotations (84), 5 root-relative key-body positions (15), and root linear/angular velocities (6). Native motion files store 34 coordinates (root pos 3, root exponential map 3, local DOFs 28), so decoding is non-invertible. Comparing raw predicted key-body positions and velocities against decoded FK and finite differences verifies internal consistency across reverse DDPM stages ([decode diagnostics](assets/data/spinkick_decode_diagnostics.json)):

| Stage | Key-Body FK Consistency RMSE (cm) | Root Velocity Consistency RMSE (m/s) | 6D Unit-Length RMSE | 6D Mean `|dot|` Orthogonality |
|---|---:|---:|---:|---:|
| `t = 49` | 573.27 | 78.952 | 5.1131 | 12.7606 |
| `t = 39` | 29.27 | 0.426 | 0.0636 | 0.0167 |
| `t = 29` | 18.00 | 0.231 | 0.0374 | 0.0076 |
| `t = 19` | 11.41 | 0.166 | 0.0237 | 0.0041 |
| `t = 9` | 6.77 | 0.143 | 0.0142 | 0.0021 |
| `t = 0` (`generated`) | **3.29** | **0.129** | **0.0069** | **0.0007** |

### A.2 Archived Supplementary Figures

Additional diagnostic figures moved out of the main narrative to keep the report concise are archived locally under `assets/plots/appendix/`:
- [A01 — Spinkick K=3 DOF absolute error heatmaps](assets/plots/appendix/A01_spinkick_error_heatmaps.png)
- [A02 — Spinkick 3D shared pose PCA trajectories (clips 0–3)](assets/plots/appendix/A02_spinkick_3d_trajectories.png) — companion prior clips: [clip 0](assets/gifs/spinkick/generated_00_full.gif) · [clip 1](assets/gifs/spinkick/generated_01_full.gif) · [clip 2](assets/gifs/spinkick/generated_02_full.gif) · [clip 3](assets/gifs/spinkick/generated_03_full.gif)
- [A03 — Spinkick shared pose scatter and 1D normalized histograms](assets/plots/appendix/A03_spinkick_pose_marginals.png)
- [A04 — Spinkick shared window scatter and 1D normalized histograms](assets/plots/appendix/A04_spinkick_window_marginals.png)

### A.3 References

- **Liu, L.** *GAMES 105: Fundamentals of Character Animation — Statistical Models of Human Motion*, Peking University. Course slides motivating low-dimensional motion manifolds, PCA of walking, Gaussian motion priors, and $F(x) = f(x) - w \log p(x)$.
- **Mu, Y., Zhang, Z., Shi, Y., et al. (2025/2026).** *SMP: Reusable Score-Matching Motion Priors for Physics-Based Character Control.* [arXiv:2512.03028](https://arxiv.org/abs/2512.03028) (ACM TOG / SIGGRAPH 2026).
- **Ho, J., Jain, A., & Abbeel, P. (2020).** *Denoising Diffusion Probabilistic Models.* [arXiv:2006.11239](https://arxiv.org/abs/2006.11239).
- **Safonova, A., Hodgins, J. K., & Pollard, N. S. (2004).** *Synthesizing Physically Realistic Human Motion in Low-Dimensional, Behavior-Specific Spaces.* SIGGRAPH 2004. [PDF](https://graphics.cs.cmu.edu/nsp/papers/sig04.pdf).
- **Min, J., Chen, Y.-L., & Chai, J. (2009).** *Interactive Generation of Human Animation with Deformable Motion Models.* SIGGRAPH 2009.
- **Levine, S., Wang, J. M., Haraux, A., Popović, Z., & Koltun, V. (2012).** *Continuous Character Control with Low-Dimensional Embeddings.* SIGGRAPH 2012.
- **Wang, J. M., Fleet, D. J., & Hertzmann, A. (2008).** *Gaussian Process Dynamical Models for Human Motion.* IEEE TPAMI. [PDF](https://www.dgp.toronto.edu/~jmwang/gpdm/pami.pdf).
- **MimicKit Repository.** [github.com/xbpeng/MimicKit](https://github.com/xbpeng/MimicKit) · [Local SMP Guide](../../docs/README_SMP.md) · [Motion Analysis Tool](../../tools/motion_analysis/README.md).

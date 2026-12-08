# Humanoid Spinkick from a frozen SMP prior to control in Newton

**English source edition.** [中文译本](analysis.zh-CN.md) · [Experiment record and playback commands](reproduce.md)

How much of a recorded kick survives motion generation and physics-based control? We compare one recording, 512 short samples from a frozen diffusion prior and two control policies tested on the same 100 starting states in Newton. The Newton-trained policy had the smaller mean pose deviation in every pair over the first 20 steps. Its median was **0.0500 rad**, compared with **0.1414 rad** for the official policy.

Start with [the synchronized 3D replays](#8-what-the-3d-replays-show) to see the difference between loss of balance and loss of detail during compression. Sections 1–3 explain the samples and PCA. Sections 4–5 follow the prior distribution through denoising. Sections 6–9 compare execution. The appendices document decoding and validation.

## Reader guide

### A. A pose, a clip and a moving skeleton

The Humanoid is an articulated skeleton: connected rigid bodies with joints. A **pose** describes the body at one instant; a **motion clip** is a time-ordered sequence of poses. The player reads numerical joint coordinates, uses the skeleton to compute body positions, and draws the result. It is not playing a camera video.

A **degree of freedom (DOF)** is an independent coordinate allowed by a joint. A knee hinge has one angular DOF; a ball-like joint needs three rotation coordinates. This asset has 28 local DOFs. Its **root** additionally describes the whole body's position and orientation. Moving the root moves the character as a whole; changing local DOFs changes its posture. **Forward kinematics (FK)** turns root and joint coordinates into body positions using known bone connections and lengths. This geometric calculation does not test whether a character could balance or produce the required forces.

The native motion format stores those coordinates directly. FPS means frames per second. In this report, a ten-frame generated clip is only a short part of an action, not a complete kick. Pose PCA compares individual poses; window PCA also retains their local order within a short sequence.

### B. Observed points, distributions and probability density

Imagine collecting the right-knee angle from every frame. A histogram shows which ranges occur often. Keeping knee and hip angles instead gives one point per frame in a two-dimensional plane. Our scatter plots use two PCA coefficients rather than two named joint angles, so they summarize more of the body's variation.

A **distribution** describes how observations or samples occupy this space. For a finite collection, the empirical probability of a region is its fraction of sampled points. A **density estimate** replaces the discrete points with a smooth surface. Probability is the integral over a region, not the height at one exact pose. This also explains why a probability-density axis has units.

Three objects must remain separate: the observed finite dataset, the high-dimensional distribution represented by the learned generator, and the low-dimensional Gaussian/KDE estimate drawn from projected samples. The plots show the third object alongside the first. They do not directly evaluate the generator's full probability density. A slow part of a recorded motion can contribute many similar frames; a dense area therefore need not indicate better motion.

### C. ML, DL, RL and a motion prior

**Machine learning (ML)** learns patterns or model parameters from examples. **Deep learning (DL)** uses neural networks with multiple learned layers; the motion generator here is such a model. PCA also fits a representation from data, but this tool computes it directly by singular value decomposition (SVD), a matrix factorization, rather than training a neural network. **Reinforcement learning (RL)** learns a decision rule through interaction and reward. RL can use deep networks; it is not a mandatory next stage after DL. These distinctions follow the introductory treatments in the [Deep Learning textbook](https://www.deeplearningbook.org/contents/intro.html) and [Sutton and Barto's RL textbook](https://mitpress.ublish.com/book/reinforcement-learning-an-introduction-2).

A **policy** maps observations of a simulated character to control actions. Its actions influence the next state through physics. A **motion prior** encodes motion patterns learned from examples and can guide what movements should be preferred. **Frozen** means its learned parameters are held fixed. Here an official checkpoint, a file of previously learned parameters, is loaded for sampling; its parameters are not trained again.

### D. Diffusion generation and the SMP connection

During diffusion-model training, clean examples are corrupted with different amounts of noise and a network learns denoising predictions. At generation time, new random noise is repeatedly updated into a structured sample. It is not necessary to start from a particular recorded clip and recover that same clip. The 50 denoising steps in this case are inference steps, not training epochs. This is the basic distinction between training and sampling in [DDPM](https://arxiv.org/abs/2006.11239).

**SMP means Score-Matching Motion Priors.** A frozen diffusion model supplies a motion-imitation reward through score distillation sampling (SDS) during policy training. In evaluation, a trained policy selects control targets repeatedly. The resulting sequence of physical states is a **rollout**. An **episode** starts at reset and ends when the environment signals failure or a time limit in this experiment. [SMP paper](https://arxiv.org/abs/2512.03028) · [Repository guide](../../docs/README_SMP.md)

The statistical **score** is a vector, $s_t(x)=\nabla_x\log p_t(x)$: it describes the local direction in which a noisy-motion density increases. Here x is the motion-feature vector, $p_t$ the noisy-motion density at level t, and $\nabla_x$ the vector of derivatives with respect to those coordinates. It is different from a **PCA score**, which is a coordinate along a principal component. Our figures use PCA scores; they do not plot the SMP reward or the diffusion score field.

```mermaid
flowchart LR
    R["Recorded motion"] --> A["Reference collection"]
    P["Official pretrained diffusion prior"] --> S["Denoising sampling"]
    S --> G["Generated clips"]
    A --> C["PCA comparison"]
    G --> C
    P -->|SDS reward during training| T["Trained policies"]
    T --> N["Newton rollouts"]
    N --> C
    C --> V["Plots and motion replay"]
```

The report uses three distinct operations: **sampling** produces a clip with the generator; **decoding** converts generated features into native motion coordinates; **PCA reconstruction** approximates an existing clip from selected components. The density surfaces are a separate visualization step after PCA projection.

## Findings at a glance

- Pose PCA has similar compression curves for the reference and generated collections. At K=3, the retained variance is 77.06% and 77.49%, respectively.
- Window PCA separates the collections more clearly. The reference has only 30 windows and a numerical rank of 29; the generated collection has 512 windows and a rank of 280. These ranks describe this dataset and representation, not a quality score.
- In the first two window coordinates, the early clean estimates at t=49 cluster inside the reference outline. Later estimates follow its curved boundary more closely.
- At eight reference components, the window residuals were 0.1241 rad for prior samples, 0.1183 rad for the Newton-trained policy and 0.3960 rad for the official policy.
- Of 78 official-policy episodes reaching the time limit, 70 ended with the pelvis below 0.40 m. The native Isaac Gym recording is missing, so this comparison measures two policies on Newton.

## 1. Experiment design

The original recording and direct samples provide two anchors. The paired experiment changes the policy weights while holding the Newton environment and starting states fixed.

| ID | Source | Observations | Interpretation |
|---|---|---:|---|
| A | Official recording at 30 Hz | 39 poses, 30 windows | Reference trajectory |
| B | Frozen prior, 512 independent ten-frame draws | 5,120 poses, 512 windows | Decoded motion samples |
| C | Official policy in Isaac Gym | Unavailable | Required for a same-policy backend comparison |
| D | Official policy in Newton | 24,262 poses, 23,362 windows | Direct transfer |
| E | Newton-trained policy in Newton | 30,000 poses, 29,100 windows | Target-backend training |

Newton 1.0.0 represents Newton throughout. D and E used deterministic actions, 100 parallel environments, one first episode per environment, 30 Hz control, 240 Hz simulation and a 10 s limit. All 100 initial state vectors matched exactly across policies, including velocities. Each run sampled initial states from the recording. Later observations include terminal frames and exclude subsequent resets. [Settings](reproduce.md)

The next table details the recording and generator inputs used for G01–G11. G12 adds both collections of executed motion. The letters D and E keep the Isaac Gym comparison slot C explicit.

### Data and sampling

| Collection | Clips | Frames per clip | FPS | First-to-last timestamp | Pose matrix | Window matrix |
|---|---:|---:|---:|---:|---:|---:|
| Official source file | 1 | 78 | 60 | 1.28333 s | Resampled before analysis | Resampled before analysis |
| `reference` | 1 | 39 | 30 | 1.26667 s | 39 × 28 | 30 × 280 |
| `generated` | 512 | 10 | 30 | 0.30000 s | 5120 × 28 | 512 × 280 |
| Each `stage_*` | 512 | 10 | 30 | 0.30000 s | 5120 × 28 | 512 × 280 |

The source is `data/motions/humanoid/humanoid_spinkick.pkl`; the checkpoint is `data/models/smp_priors/smp_prior_spinkick.pt`. Sampling uses EMA weights, the existing DDPM scheduler with 50 steps, seed 0 and batches of 64. Model weights are not copied into the report directory.

EMA (exponential moving average) selects weights smoothed over earlier training updates. DDPM (denoising diffusion probabilistic model) names the sampling process; its scheduler sets the noise levels and update rule. A seed initializes the random-number generator, and batch size controls how many independent clip samples are processed together. Neither is the clip's frame count.

The reference is sampled on a regular 30 FPS grid through MimicKit's existing `MotionLib` interpolation. No irregular endpoint is appended, which explains the slightly shorter analyzed duration. The original 60 FPS file remains unchanged. Generated clips retain their individual boundaries and are never concatenated into an artificial full-length kick.

### Representation and reconstruction

Pose PCA treats one frame's 28 local native degrees of freedom (DOFs) as a sample. Window PCA flattens H=10 consecutive frames into 280 coordinates, using stride 1. Windows are built separately within each clip. A generated clip therefore contributes exactly one window, while the reference contributes 30 overlapping windows. Reference samples are not duplicated to match the generated sample count.

Both modes use float64 mean-centered SVD without feature standardization or whitening. A selected set of components I reconstructs a feature sample as:

```text
x_hat = mean + sum(score[k] * component[k] for k in I)
```

In mathematical notation, for feature vector $x_i$ and selected components I,

$$
z_{ik}=u_k^{\top}(x_i-\mu),\qquad
\hat{x}_i=\mu+\sum_{k\in I}z_{ik}u_k.
$$

Here $\mu$ is the mean feature vector, $u_k$ is a unit principal direction and $z_{ik}$ is its coefficient for sample i. The feature length is 28 in pose mode and 280 in window mode. This is a change of coordinates followed by an approximation; it does not assign a probability to the pose. The code expression above and this equation describe the same computation.

The mean is included once. K=0 selects no components; in window mode this reconstructs an average window, whose overlap-averaged sequence need not be a static pose. Window outputs are combined by equal-weight overlap averaging within their original clip.

The six root coordinates are excluded from PCA and copied through reconstruction. Frame count, FPS and loop mode are preserved. Spherical-joint DOFs are exponential-map coordinates, not independent Euler angles. The analysis does not unwrap rotation branches, clamp joint limits or amplify component coefficients. The final generated collection has no flagged adjacent DOF-coordinate jumps larger than π.

### Two experiments with different purposes

| Experiment | Basis fitting | Valid use |
|---|---|---|
| Independent fits | Fit each of A, B, D and E separately for each PCA mode | Within-group compression, explained variance, loadings and reconstruction against each clip's own input |
| Shared reference basis | Fit A once per mode and project A, B, denoising stages, D and E with those same axes and mean | Coordinates, trajectories, histograms, projected densities and reference reconstruction errors |

Axes from independently fitted models are not interchangeable. All distribution comparisons below use the shared reference basis.

Independent fits ask how compact each collection is in its own best linear coordinates. A shared basis asks where both collections lie on the same measuring axes: use the reference mean and directions in the projection formula above. Two similar-looking independently fitted scatter plots would not, by themselves, establish that the collections occupy the same coordinates.

RMSE means root-mean-square error: squared discrepancies are averaged and then square-rooted, making larger errors matter more. DOF RMSE measures differences in native coordinates in radians. FK RMSE is the root-mean-square Euclidean distance between body origins in centimetres, using MimicKit CPU forward kinematics in float32, with equal weighting over frames and bodies. Each reconstructed clip is compared with its own input. There is no framewise reference-versus-generated ground-truth error: the two collections are not paired or phase-aligned.

## 2. Compression and recovered motion detail

The question here is how much motion detail is lost when only a few components are retained. Each collection is compared with itself before compression. This tests the PCA approximation, rather than whether a generated kick matches a particular recorded performance.

### G01–G02: variance and reconstruction versus K

Read the horizontal axis as the number K of retained directions. In G01, a larger cumulative variance fraction means that more of the dataset's squared variation is retained; it is not the percentage of physically correct motion. In G02, lower error means closer reconstruction of that collection's own coordinates or body positions.

![G01: explained variance from independent fits](assets/plots/G01_variance.png)

![G02: each collection's own-motion reconstruction error](assets/plots/G02_k_error.png)

Some K axes use log or symlog spacing to accommodate the full rank. This changes axis spacing, not the values of K. The core quantities are cumulative explained variance and reconstruction error:

$$
\operatorname{EV}(K)=\frac{\sum_{k=1}^{K}\lambda_k}{\sum_{j=1}^{d}\lambda_j},\qquad
\operatorname{RMSE}_{\mathrm{DOF}}=\sqrt{\frac{1}{TD}\sum_{i=1}^{T}\|\hat q_i-q_i\|_2^2}.
$$

The eigenvalue $\lambda_j$ is variance along principal direction j; d is the feature length, T the total number of frames, and $D=28$ the local DOF count. The vectors $q_i$ and $\hat q_i$ are input and reconstructed local DOFs in radians. For windows, EV is measured before overlap averaging, while RMSE is measured on restored frames.

$$
\operatorname{RMSE}_{\mathrm{FK}}=100\sqrt{\frac{1}{TB}\sum_{i=1}^{T}\sum_{b=1}^{B}\|\hat p_{ib}-p_{ib}\|_2^2}.
$$

The vectors $p_{ib}$ and $\hat p_{ib}$ are input and reconstructed FK body origins in metres, B is the number of bodies, and 100 converts the result to centimetres. Both inputs use the same root. FK makes the error spatially interpretable, but it still does not measure forces or balance.

The K scan uses 0, 1, 2, 3, 4, 8 and all retained components, clipped to the numerical rank and deduplicated. Window explained variance is measured in flattened feature space; DOF and FK errors are measured after overlapping windows have been combined.

| Independent fit | Rank | Variance at K=3 | DOF RMSE at K=3 | FK RMSE at K=3 | FK RMSE at K=8 |
|---|---:|---:|---:|---:|---:|
| reference / pose | 28 | 77.06% | 0.1804 rad | 12.50 cm | 2.84 cm |
| generated / pose | 28 | 77.49% | 0.1766 rad | 12.94 cm | 2.80 cm |
| reference / window | 29 | 80.24% | 0.1525 rad | 8.84 cm | 1.84 cm |
| generated / window | 280 | 74.27% | 0.1887 rad | 12.20 cm | 3.14 cm |

The table's main practical message is that three components recover broad coordination but leave visible local differences, while eight reduce body-position errors considerably. Numerical rank is the number of non-negligible independent directions found in the centered samples. Centering 30 window samples allows at most 29 independent sample directions, which helps explain the reference-window rank.

The pose curves suggest similar dominant variance structure in this coordinate representation. At low K, generated windows are harder to compress than reference windows. Sample count, phase coverage and overlapping-reference sampling all differ, so the rank difference alone cannot establish greater useful diversity.

Full-rank reconstruction with each collection's own model recovers the stored DOFs to floating-point precision; the largest checked absolute error is below 4 × 10⁻¹⁵. In contrast, projecting generated windows through all 29 reference-window components leaves **0.09654 rad DOF RMSE and 5.23 cm FK RMSE**. Unseen windows can lie outside that reference subspace. The reference pose basis spans all 28 pose coordinates, so its full-component projection has no analogous dimensional restriction.

### G03–G04: local detail that aggregate variance can hide

These panels locate the remaining errors. In G03, the horizontal axis is clip time and the vertical axis is one joint coordinate; compare each reconstruction with the full-motion line in the same panel. In G04, time runs horizontally, DOF index vertically, and color is $|\hat q_{ij}-q_{ij}|$ in radians. A brighter cell marks a larger approximation error at that frame and coordinate, not a higher probability or a stronger physical force.

![G03: representative DOF time series and cumulative reconstructions](assets/plots/G03_joint_curves.png)

![G04: absolute DOF reconstruction errors with a common color scale](assets/plots/G04_error_heatmaps.png)

G03 follows DOF17 (`right_knee`, a hinge angle) and DOF8 (`right_shoulder.z`, the highest-variance reference coordinate, an exponential-map component). K=1/2/3 retain the mean and cumulative component contributions. Low-rank reconstructions miss the knee's sharp variation even when aggregate explained variance is substantial. Time is local to each clip; reference and generated phases are not aligned. G04 uses a common error scale across its four panels while preserving each clip's actual time range.

The following GIFs use independent pose fits. Every cell is an individual clip, with no extension of a generated sample into a complete kick.

| Reference, full | Reference, K=1 | Reference, K=2 | Reference, K=3 |
|---|---|---|---|
| ![Reference full](assets/gifs/reference_00_full.gif) | ![Reference K1](assets/gifs/reference_00_K1.gif) | ![Reference K2](assets/gifs/reference_00_K2.gif) | ![Reference K3](assets/gifs/reference_00_K3.gif) |

| Generated clip 0, full | Generated clip 0, K=1 | Generated clip 0, K=2 | Generated clip 0, K=3 |
|---|---|---|---|
| ![Generated full](assets/gifs/generated_00_full.gif) | ![Generated K1](assets/gifs/generated_00_K1.gif) | ![Generated K2](assets/gifs/generated_00_K2.gif) | ![Generated K3](assets/gifs/generated_00_K3.gif) |

## 3. Coordinates, loadings and temporal structure

This section asks what the reduced coordinates represent. **Loadings** describe a component's pattern across joints; **scores** describe how much that pattern contributes to a particular pose or window. A component can coordinate several joints at once and need not correspond to a named action such as kicking.

For G05, compare the sign and magnitude of colors within a component: opposite signs mean coordinates contribute in opposite directions along that axis. Large loadings identify strong participation in that unit direction, not the amount of variance by themselves. For G06, follow connected points to see changes through time. G07 keeps time as an explicit axis instead of compressing it into a third PCA coordinate.

![G05: first three component loadings](assets/plots/G05_loadings.png)

G05 shows independent bases. In the pose panels, rows are components and columns are DOFs. Each window panel contains three component blocks, each with 28 DOF columns and 10 time rows; temporal loadings are not averaged away. Colors are dimensionless loadings of unit-norm components. A component's largest absolute loading is assigned a positive sign for reproducibility; that convention does not align components between groups.

![G06: trajectories in three shared pose PCA coordinates](assets/plots/G06_pca_trajectories.png)

G06 uses PC1, PC2 and PC3 scores from the reference pose model, in radians. Points are poses, lines follow time within a clip, and black squares mark starts. Generated clips 0–3 occupy different local portions of the reference trajectory; they are not complete cycles. The third axis is another coordinate, not probability.

![G07: time and two native DOF coordinates](assets/plots/G07_time_joint_curve.png)

G07 instead uses time in seconds on x, DOF17 on y and DOF8 on z, in radians. It answers a temporal question without introducing an unsupported probability axis. The two panels share DOF ranges but retain their different durations.

## 4. From projected samples to density surfaces

The question changes from reconstructing a particular clip to describing where many poses or windows occur. Start with the actual points in G08, then inspect the smooth summaries in G09. A similar projected pattern is evidence about these coordinates only; different high-dimensional motions can overlap after projection.

![G08: shared pose scatter and normalized histograms](assets/plots/G08_pose_scatter_histograms.png)

![G08: shared window scatter and normalized histograms](assets/plots/G08_window_scatter_histograms.png)

G08 compares shared PC scores, not variances. A pose point represents a frame; a window point represents a ten-frame segment. The pose and window models define different coordinate spaces. Histogram bins are shared across groups and normalized by area, so raw sample counts do not set histogram height. Uniformly sampled reference frames describe empirical pose occupancy over time. Generated frames within a clip are correlated: 5120 frames are not 5120 independent motions.

![G09: pose Gaussian density surface and contours](assets/plots/G09_pose_gaussian_density.png)

![G09: pose KDE surface and contours](assets/plots/G09_pose_kde_density.png)

![G09: window Gaussian density surface and contours](assets/plots/G09_window_gaussian_density.png)

![G09: window KDE surface and contours](assets/plots/G09_window_kde_density.png)

For G09, **x and y are PC1 and PC2 scores; z is the probability density of that two-dimensional projection**, in 1/rad². A height is not the probability of an individual pose. Region probabilities require integration. Both the reference observations and generated samples support density estimation.

KDE (kernel density estimation) places a small smooth bump at each projected point and averages the bumps:

$$
\hat p(z)=\frac{1}{N}\sum_{i=1}^{N}\mathcal N(z;z_i,\Sigma_h),\qquad
\Pr(z\in A)\approx\int_A\hat p(z)\,dz.
$$

Here $z=(z_1,z_2)$ is a location in the shared PCA plane, $z_i$ one observed projected point, N the number of points, and $\Sigma_h$ the common kernel covariance. The symbol $\mathcal N(z;z_i,\Sigma_h)$ denotes a normalized Gaussian bump centered at $z_i$. A is a region of the plane. The matrix $\Sigma_h$ controls smoothing; it is separate from window length H. Wide kernels merge nearby structure; narrow kernels emphasize individual observations. The factor 1/N makes the total mass one regardless of how many samples a group contains.

Read the G09 surface height and its contour color as the same density quantity. The Gaussian panels summarize one overall center and spread; KDE can retain several concentrations. Their agreement or disagreement describes the chosen estimates, not which generator is intrinsically better.

The Gaussian model uses each group's fitted mean and maximum-likelihood covariance. It summarizes location and spread while smoothing over rings or multiple modes. KDE is an equal-weight mixture of Gaussian kernels. Its covariance is set once using Scott's rule on the reference and reused unchanged for the generated collection and all stages. Approximate diagonal entries are (0.52821, 0.26933) rad² for pose and (6.10368, 3.21882) rad² for window. The fitted Gaussian's covariance is a model parameter, not this KDE bandwidth.

Within each comparison, grids, surface heights and color scales are shared. Densities integrate to one over the full plane; they are not renormalized to the displayed rectangle. The implementation was checked against SciPy's reference KDE and by numerical integration over a large domain. The much thinner scatter trajectory in G08 is a reminder that a KDE's filled regions can come from smoothing, rather than observed or successfully generated motion.

These four full clips connect the projected trajectories and densities to visible motion:

| Clip 0 | Clip 1 | Clip 2 | Clip 3 |
|---|---|---|---|
| ![Clip 0](assets/gifs/generated_00_full.gif) | ![Clip 1](assets/gifs/generated_01_full.gif) | ![Clip 2](assets/gifs/generated_02_full.gif) | ![Clip 3](assets/gifs/generated_03_full.gif) |

## 5. Denoising snapshots: clean estimates, not raw noise

This section follows one sampling procedure rather than comparing differently trained models. All stages use the same frozen network. Physical time runs across the frames within each GIF; diffusion timestep indexes the repeated refinement of that whole clip. A change from t=49 to t=0 is therefore not the character's next movement in time.

The recorded timesteps are 49, 39, 29, 19, 9 and 0. **Timestep 49 is the first reverse-denoising input, not the forty-ninth reverse iteration.** At each selected step, the cache retains both normalized input x_t and predicted clean x₀. Figures and replay clips use the latter after denormalization and motion decoding. They do not depict the raw x_t distribution. Sample IDs remain aligned across stages; the timestep-0 clean estimate is bitwise identical to the final output.

![G10: pose clean-estimate densities across stages](assets/plots/G10_pose_stages.png)

![G11: all pose clean-estimate projections across stages](assets/plots/G11_pose_stage_scatter.png)

![G10: window clean-estimate densities across stages](assets/plots/G10_window_stages.png)

![G11: all window clean-estimate projections across stages](assets/plots/G11_window_stage_scatter.png)

For the checkpoint's noise-prediction setting, the denoising relation is:

$$
\begin{aligned}
 x_t &= \sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\,\epsilon,\quad \epsilon\sim\mathcal N(0,I),\\
 \hat x_0^{(t)} &= \frac{x_t-\sqrt{1-\bar\alpha_t}\,\epsilon_\theta(x_t,t)}{\sqrt{\bar\alpha_t}}.
\end{aligned}
$$

In this subsection, x denotes a normalized generated-feature window, not the earlier native-DOF PCA vector. $x_0$ is a clean feature window, $x_t$ its noisy state, $\epsilon$ standard Gaussian noise with identity covariance I, $\bar\alpha_t$ the scheduler's retained-signal fraction, and $\epsilon_\theta$ the neural network's noise prediction with fixed parameters $\theta$. During generation the true clean window is unknown; $\hat x_0^{(t)}$ is the current estimate. The first relation describes noise corruption; the second explains the clean estimate stored by the scheduler. A full DDPM update also constructs the next noisy state. These equations provide background for the existing sampler, not an additional computation in this report. See [DDPM's training and sampling formulation](https://arxiv.org/html/2006.11239v2).

When the retained signal is small, errors in the predicted noise can produce large errors in the clean estimate. This helps explain the erratic t=49 GIF: early rotation features may be far from a consistent pose, direct decoding adds no smoothing or contact repair, and looping a very short clip makes jumps conspicuous. It is an early estimate to inspect, not a usable completed motion or a sign that training is still running.

Read G10 from earlier to later estimates using the shared scale, and use the G11 point clouds to check that smoothing does not hide outliers. The observed change is a transition toward the reference motion region, not a numerical evaluation of a policy or an exact likelihood.

G10 overlays reference observations as white circles and clip 0 in red. In window mode, clip 0 contributes a single point. G11 retains every projected sample, with reference points in blue and stage estimates in orange. Each stage comparison uses the same reference basis, axis limits, KDE kernel and density scale.

The initial clean estimates are dispersed and can decode into implausible poses. Later estimates move toward the observed motion region. A sharper density is not itself a quality metric, and diffusion timestep is not the physical time axis of a character's movement. Each GIF below replays a separate 0.3 s estimate of the same clip 0:

| t=49 | t=39 | t=29 |
|---|---|---|
| ![t49](assets/gifs/stage_t49_sample00.gif) | ![t39](assets/gifs/stage_t39_sample00.gif) | ![t29](assets/gifs/stage_t29_sample00.gif) |

| t=19 | t=9 | t=0 |
|---|---|---|
| ![t19](assets/gifs/stage_t19_sample00.gif) | ![t9](assets/gifs/stage_t09_sample00.gif) | ![t0](assets/gifs/stage_t00_sample00.gif) |

## 6. How policy rollouts occupy the reference space

G12 compares the geometry of individual poses and ordered movement. The upper row uses 28 local DOFs per frame. The lower row flattens ten successive poses into 280 coordinates, advancing one frame within each clip. For each row, only A determines the mean and directions.

![Shared pose and ten-frame PCA projections](assets/G12.png)

**G12.** The dark line connects reference samples in time. Both axes are PCA scores in radians with common limits within each row. Purple B and green E trace much of the reference outline. Orange D accumulates inside the outline, especially in the window view. The reference polyline stays open. B and E also occupy the gap between its ends. The finite reference excludes windows crossing the recording boundary, so this gap alone cannot establish novel motion.

G12 uses the first two scores defined in Section 1. For the following table, EV3 uses each group's independent fit. RMSE uses the first eight directions of A for every group. The window error averages squared residuals over all 280 coordinates before taking the square root. G02 instead measures the resulting frames after overlap averaging. The two window errors answer different questions.

| Group | Pose EV3 | Window EV3 | Pose RMSE at K=8 (rad) | Window RMSE at K=8 (rad) |
|---|---:|---:|---:|---:|
| A | 77.06% | 80.24% | 0.0592 | 0.0564 |
| B | 77.49% | 74.27% | 0.0576 | 0.1241 |
| D | 67.25% | 65.29% | 0.3643 | 0.3960 |
| E | 79.39% | 75.78% | 0.0585 | 0.1183 |

E and B have similar residuals in both rows. Their timing and frequency of visiting each pose can still differ. A supplies only 30 overlapping windows and also defines the basis, giving it an in-sample advantage. The root is excluded. A close local fit leaves global turning, balance and contact quality unresolved. [Measurements](assets/metrics.json)

### G13 What reaching the time limit looks like

![Matched skeletons during the first three seconds](assets/G13.gif)

Pair 01 is the first pair in index order where both runs reached the time limit. D is orange and E is green. Dots are measured body origins. Lines show skeletal connections. The vertical axis gives height in metres. The horizontal axis projects world position onto a fixed direction. The animation retains root travel and restarts after three seconds. Depth is lost in projection.

At 2.03 s, the pelvis is **0.153 m** high in D and **1.042 m** in E. Both records continue to 10 s. The example illustrates why episode length needs a posture check. [Still frame](assets/G13.png)

## 7. When the controllers diverged

For each local pose $q$ in radians, find the closest point on the 38 straight segments joining consecutive reference poses $r_j$. The distance per coordinate is

$$
d(q)=\min_{1\le j\le38,\ 0\le u\le1}
\frac{\|q-[(1-u)r_j+u r_{j+1}]\|_2}{\sqrt{28}}.
$$

The interpolation fraction $u$ allows matches between recorded frames. This uses all 28 coordinates and permits any reference phase. It measures pose proximity. It cannot establish correct phase order or speed. Exponential-map coordinates can also change across rotation branches.

![Paired distance, pelvis height and episode counts](assets/G14.png)

**G14.** Time starts at reset. For the first two seconds the lines give medians and the bands give the middle 50% of recorded episodes at each step. The right panel counts episodes contributing a frame through 10 s. After early terminations the contributing population changes. At step 10, median distance is 0.1493 rad in D and 0.0440 rad in E. By step 20 the values are 0.1755 and 0.0312 rad. The fall in D's median pelvis height becomes more pronounced later.

| Quantity | D Official | E Newton-trained |
|---|---:|---:|
| Median of first 20-step episode means (rad) | 0.1414 | 0.0500 |
| All-frame median / 95th percentile (rad) | 0.4448 / 0.4901 | 0.0354 / 0.0735 |
| Mean recorded duration (s) | 8.087 | 10.000 |
| Time limit / failure flag | 78 / 22 | 100 / 0 |
| Median terminal pelvis height (m) | 0.180 | 0.857 |
| Time-limit episodes ending below 0.40 m | 70 / 78 | 0 / 100 |

The shortest episode lasted 25 steps. The first 20 post-step frames (0.667 s after reset) give an equal comparison before any termination. E had lower mean distance in **100 of 100 pairs**. All-frame summaries give longer episodes more weight, including time spent near the floor. B's all-frame median and 95th percentile are 0.0068 and 0.0201 rad. B has no control or contact requirement.

The 0.40 m screen was chosen after inspecting low poses. With thresholds of 0.30 and 0.50 m, D gives 69 and 75 low endings among 78 timeouts. E gives zero at both thresholds. The environment checks forbidden ground contacts and disables pose termination. A low pelvis is a descriptive diagnostic. The exact reason some low states continued to timeout remains unresolved. [Termination logic](../../mimickit/envs/deepmimic_env.py) · [Environment](../../data/envs/smp_humanoid_env.yaml)

## 8. What the 3D replays show

### G15 How much posture detail survives compression

![Two synchronized rows of full poses and cumulative PCA reconstructions](assets/gifs/G15.gif)

Read each row from left to right. The first column shows the recorded local rotations. Each next column adds one principal component to the group mean. The top row uses the official policy (D) and the bottom row the Newton-trained policy (E). Both show the first 39 post-step frames of pair 01. The pelvis stays at the reference height with identity rotation so the joint motion is easy to inspect. The display hides global turning and falling.

Each basis uses all frames of its own 100 episodes. A column therefore fixes the number of components across rows, while the learned directions differ. The links open the individual 520 × 520 recordings. Errors in the last three columns are DOF RMSE in radians over the displayed 39 frames relative to the full pose in that row.

| Policy | Full | K=1 | K=2 | K=3 |
|---|---|---:|---:|---:|
| D Official | [Full](assets/gifs/D_01_full.gif) | [0.3910](assets/gifs/D_01_K1.gif) | [0.3717](assets/gifs/D_01_K2.gif) | [0.2979](assets/gifs/D_01_K3.gif) |
| E Newton-trained | [Full](assets/gifs/E_01_full.gif) | [0.2686](assets/gifs/E_01_K1.gif) | [0.2035](assets/gifs/E_01_K2.gif) | [0.1658](assets/gifs/E_01_K3.gif) |

At step 39, the official policy's full pose has both legs folded. Its three-component reconstruction still extends one leg. In both rows, adding components reduces the error over this excerpt. These errors measure how well each row reconstructs itself. Section 7 measures distance to the recorded kick.

### G16 Two outcomes under the same Newton settings

Both panels replay measured root translation, height, orientation and joint motion with a common fixed camera within each pair. D is on the left and E on the right. The clock starts at the first post-step sample, 1/30 s after reset. Each loop returns to that sample.

**Pair 00, failure at step 36.** D received failure code 1 at 1.20 s. Its pelvis was at 0.472 m, above the descriptive 0.40 m screen. E was at 0.733 m and continued through step 300. The replay ends at D's final recorded frame for both sides.

![Pair 00 through the first failure flag](assets/gifs/G16_00.gif)

**Pair 01, low posture during a timeout.** These are the first 90 frames of the same episodes as G13 and G15. By 2.03 s the official character is near the floor while the Newton-trained character continues moving upright. Both episodes ran for 10 s. Compare this three-second view with the fixed pelvis in G15 to see how much global motion that view suppresses.

![Pair 01 with world motion over three seconds](assets/gifs/G16_01.gif)

Together these examples show why a termination code, a height screen and a local pose residual describe different aspects of execution. G14 summarizes the full set of starts.

## 9. What the evidence supports

For this recording and these checkpoints, the Newton-trained policy kept local poses closer to the reference from the start and reproduced much of its projected short-window pattern. The official policy often reached low postures that persisted in the logs. The paired early comparison shows that late low poses explain only part of the difference.

An older single-environment Newton test recorded 20 falls in 20 episodes and a mean of 1.142 s. The present 100-environment evaluation has a different reset protocol and execution context. The disagreement in termination counts warrants retaining both records separately. The current data do not identify the cause. [Historical test](../../output/smp_migration/baseline/smp_humanoid.json)

One recording, one checkpoint per policy and one set of starts limit generalization. The comparison estimates a checkpoint difference on Newton. To measure transfer directly, run the same official weights in Isaac Gym from matched states and record post-step joint coordinates, pelvis heights and termination codes. The official training log contains aggregates only. Until C is available, the effect of changing the backend and the extent of recovery relative to native Isaac execution remain open. [Official log](../../data/logs/smp_humanoid_spinkick_log.txt)

## Appendix A. Decoding and display

This section explains what the numbers and GIFs actually preserve. Decoding changes the representation of a generated clip; PCA reconstruction changes how much of that clip's variation is retained. They are different operations. The redundant key-position/velocity features let us check internal agreement, not measure distance from an unavailable ground-truth generated motion.

In geometric terms, $p_b=\operatorname{FK}_b(\rho,q)$: root pose $\rho$ and local DOFs q determine body b's position using the skeleton. Playback sets these poses for drawing. It does not ask a controller to create them by applying forces. Fixing the displayed root is like holding the character's base at a stand: it isolates posture while suppressing whole-body travel and turning.

Before decoding, denormalization restores the training feature means and scales so that values return to their coordinate units. This diffusion preprocessing is separate from the choice not to standardize native DOFs for PCA.

A rotation can have different numerical encodings. The three exponential-map coordinates together encode an axis and angle; the six-dimensional encoding uses two direction vectors that ideally have unit length and are perpendicular. Generated vectors, especially early estimates, may violate those conditions. Gram–Schmidt would orthogonalize such vectors, but this case preserves the repository decoder instead of adding that repair. A change of encoding alone does not establish a physically valid motion.

Each generated frame contains 114 features: root position (3), root rotation in 6D (6), fourteen joint rotations in 6D (84), five root-relative key-body positions (15), and root linear/angular velocities (6). A native motion frame stores 34 coordinates: root position (3), root exponential map (3), and local DOFs (28). Decoding reuses `tan_norm_to_quat` and `rot_to_dof`, preserves the training sequence's past-to-present ordering, and adds no Gram–Schmidt projection, limit correction or contact repair.

The complete raw features remain available. Key positions and velocities are not independent fields in the native motion file, so 114-to-34 decoding is not an invertible, lossless conversion. For final samples, raw key positions differ from decoded FK key positions by about **3.29 cm RMSE**. Forward root-position differences versus adjacent predicted-velocity midpoints give about **0.129 m/s coordinate RMSE**, which also includes finite-difference approximation error. See [decode diagnostics](assets/data/decode_diagnostics.json).

The 17 reference and prior GIFs are rendered through Newton with UI hidden and one visible actor. They share a camera, fixed crop, root heading, horizontal position and reference height, with local rotations retained. Output size is 520 × 520. Frame sampling is exactly 30 FPS; GIF timing is quantized to 10 ms using 30/40 ms holds. The 39-frame reference spans 1.26667 s in timestamps and loops over 1.30 s including its final hold; a ten-frame clip spans 0.30 s and has a 0.33 s encoded loop. Restart discontinuities are replay boundaries, not generated transitions.

Fixing the root removes global turning, displacement and vertical motion from the display. Sliding feet, floating or intersections should not be interpreted as contact-corrected physics. The interactive `comparison` view restores native root motion; `classroom` displays the full local motion above cumulative K=1/2/3 reconstructions.

For G15 and G16 the replay converts the recorded root quaternion to an exponential map and retains the 28 local DOFs. Over the displayed world-motion excerpts, the largest discrepancy between replayed FK origins and stored body origins was below 0.001 mm. This checks the coordinate conversion. The paired rollouts provide the physics measurements. [Pair 00](assets/gifs/failure.json) · [Pair 01](assets/gifs/recordings.json)

## Appendix B. Implementation and validation

The [policy capture](assets/collect.py) saves post-step states, [analysis](assets/analyze.py) projects them, and the [Newton recorder](assets/record_rl.py) renders the reconstructed poses and world motion. The [synchronized layouts](assets/paired_views.py) align frames by control step. The following implementation record covers the original reference and prior analysis.

The final section records how the result can be located and checked. A saved PCA model contains its mean and component directions; a collection snapshot also preserves source frames, scores and window boundaries. A cache reuses those verified files instead of repeating a computation. Hashes identify file contents so that a changed input or model is not silently treated as the same experiment.

The flow below is an implementation map, not a learning algorithm or an extra scientific result. Readers interested only in the motion findings can return to the figures; readers reproducing them can use it with the playback document.

```text
run_smp.py -> smp/sampling.py
  TinyMDM + EMA + existing DDPM -> optional stage callback
  -> denormalize -> existing rotation decoder -> sampled features and native frames

prepare_case.py -> workflows/spinkick.py
  data/resampling.py -> core/collection.py independent fits and shared projections
  -> analysis.json + deduplicated model, frame and projection snapshots

play_analysis.py -> core/collection.load_collection() -> for_clip()
  -> AnalysisSession.reconstruct(indices) -> player/environment.py
  -> animation interpolation -> display-only root transform -> MimicKit FK -> Newton/Warp

case_plots.py -> reporting/metrics.py, density.py and plots.py
case_gifs.py  -> reporting/gifs.py -> fixed-camera frame rendering and cropping
```

PCA math, selection and overlap averaging belong to `core/`; native data and atomic persistence belong to `data/`. Shared paths live in `paths.py`. Sampling does not depend on a PCA session to write artifacts. The top-level commands remain stable while `smp/`, `player/`, `reporting/` and `workflows/` have separate responsibilities.

Sampling cache identity includes model/configuration/environment/character hashes, seed, batch size, EMA, device and processing version. Valid preparation caches avoid both inference and SVD. Playback reads verified snapshots and never repairs a missing fit by silently recomputing it. Generated assets stay local and are Git-ignored; the English source reports and Chinese translations are versioned.

The recorded implementation validation used `mimickit-newton`: 67 motion/PCA/CLI tests and 9 sampling/case-cache tests passed, with two opt-in GL tests skipped in those ordinary runs. Separate native-window runs covered reference/pose, generated/window and stage_49/pose, including view changes, pause, selection updates, stepping, restart and shutdown. Callback tracing preserved ordinary EMA output and RNG state. The 512-sample artifacts passed finite-value, shape, boundary, full-component reconstruction and cache checks. All 17 plots and 17 GIFs were reviewed; 29 playback examples were checked for loading without sampling or SVD. These are recorded implementation checks, not newly measured scientific performance results; see [validation.json](assets/data/validation.json).

### Related visualization choices

These references explain why the report uses compression curves and low-dimensional motion trajectories. GPLVM and GPDM, mentioned below, are nonlinear latent-variable models from the related literature; they are not additional models fitted in this experiment. Understanding their algorithms is not required to read the present PCA results.

- [Safonova, Hodgins and Pollard, SIGGRAPH 2004](https://graphics.cs.cmu.edu/nsp/papers/sig04.pdf): low-dimensional motion representation and error versus dimension motivate G01–G02. This case does not implement the paper's physical optimization.
- [Wang, Fleet and Hertzmann, TPAMI 2008](https://www.dgp.toronto.edu/~jmwang/gpdm/pami.pdf): Fig. 3(a) shows a 3D PCA initialization of walking trajectories. G06 uses linear PCA only; GPDM confidence visualizations are not treated as this case's density estimates.
- [Urtasun et al., CGF 2004](https://www.cs.toronto.edu/~urtasun/publications/urtasun-etal-cgf04.pdf): Fig. 4 relates speed to component coefficients for temporally discretized motion vectors. The present short-window representation is not that full-cycle style model.
- [SMP](https://arxiv.org/abs/2512.03028) describes how a frozen diffusion model provides guidance for training the policies evaluated here.

The Gaussian and KDE surfaces in G09 are additional explanatory views for this case, not replicas of those papers' experiments.

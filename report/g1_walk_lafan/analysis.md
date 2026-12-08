# G1 walking under Steering and Location with the official LaFAN prior

**English source** · [中文对照版](analysis.zh-CN.md) · [Experiment record and playback](reproduce.md)

**The two Steering conditions produced similar joint patterns at walking speeds. Location remained different even after limiting speed and direction changes.** In the selected one-second blocks, eight principal components of a recorded G1 walk reconstructed ten-frame motion with errors of **0.265 rad** for fixed Steering, **0.271 rad** for default Steering and **0.543 rad** for Location. The last estimate comes from only **22 blocks in 19 episodes**. The three groups still have different speed distributions within the selected band.

![Synchronized native G1 movement from the walk, fixed Steering, default Steering and Location](assets/gifs/world.gif)

**Reading the replay.** From left to right, the columns show the recorded walk, the Steering policy commanded to move along +X at 1 m/s, the same policy with changing commands, and the Location policy moving toward a point. Each policy example has net speed close to 1 m/s. The camera and scale are shared. Each start is translated to the same horizontal origin, preserving orientation, height and travel. The clips start at different gait phases. A restart jumps back to the first frame.

For the distribution comparison, read G01 and G03 together. G02 explains the speed filter, G04 locates the examples within their episodes, and Section 5 shows the effect of retaining one to three components.

## 1. What the prior and the walk represent

A pose describes the robot at one instant. Its root gives pelvis position and orientation. The articulated skeleton adds 29 local joint coordinates, or degrees of freedom (DOFs), in radians. A clip orders poses in physical time. A policy maps observations to motor targets. A rollout records the states produced when those targets drive the physics simulator.

Both reinforcement learning (RL) policies used **the same released, frozen LaFAN model** under Score-Matching Motion Priors (SMP). During training, a neural denoiser supplied motion guidance and a separate task reward specified the goal. Each had weight 0.5. A second use of this model, generative state initialization (GSI), draws short motion histories by denoising random samples and uses the last state to start an episode. The evaluation used the existing trained policies. [Steering configuration](../../output/g1_steering_newton17_full_20261109_r01/agent_config.yaml) · [Location configuration](../../output/g1_location_newton17_full_20261111_r01/agent_config.yaml)

| Source | What was measured | Poses | Ten-frame windows |
|---|---|---:|---:|
| G1 walk | One native recording sampled at 30 Hz | 32 | 23 |
| LaFAN to G1 | 4,096 generated histories after conversion to G1 | 40,960 | 4,096 |
| Steering 1 m/s | Fixed-direction evaluation of the Steering checkpoint | 60,000 | 59,100 |
| Steering | Default changing speed and direction | 60,000 | 59,100 |
| Location | Default changing destination | 56,343 | 55,443 |

**The walk defines the measuring axes.** The 125-frame, 120 Hz G1 recording covers 1.033 s with net horizontal speed 1.002 m/s. Sampling every fourth frame preserves both endpoints. The repository uses G1 walk/run files to construct the environment. The frozen prior operates on canonical Humanoid features. Its generated histories cover mixed movements and have no walk label. The native walk serves as a comparison example with separate provenance. [Walk asset](../../data/motions/g1/g1_walk.pkl) · [Dataset](../../data/datasets/dataset_g1_locomotion.yaml) · [G1 interface](../../mimickit/envs/g1_lafan_env.py)

**Conversion matters.** Each generated history has 10 × 114 canonical features. The adapter solves G1 joint chains within limits, places the wrists at neutral and corrects foot clearance. The result has 35 coordinates per frame, with six root coordinates and 29 joint angles. Mapping these poses back to the canonical skeleton yielded a rotation-angle RMS discrepancy of 0.0772 rad over 14 local rotations. The head contributed 0.2391 rad and the right and left feet 0.1173 and 0.1118 rad. Differences involving the purple group include this conversion. [Adapter](../../mimickit/envs/g1_lafan_adapter.py) · [Round-trip measurements](assets/adapter.json)

## 2. Which patterns occupy the walk coordinates

**G01.** Each point in the upper row is one pose. Each point below holds ten ordered poses spanning 0.30 s, flattened into 290 coordinates. Windows advance one frame within each clip. The dark line joins recorded observations in order. The axes show the first two PCA scores in radians, with shared limits within each row.

![Shared PCA projections for the walk, adapted prior and three evaluation conditions](assets/G01.png)

Fixed Steering traces a narrow loop in the window view. Changing the command widens the loop. Location concentrates lower in the plane and fills much of the interior. The recorded arc has an opening because the analysis uses only windows fully contained in the recording. Its 23 overlapping windows provide limited coverage.

For each row, let $x$ contain 29 or 290 angles, $\mu$ be the walk mean and $U_K$ contain the first $K$ orthonormal walk directions. The projection and reconstruction are

$$
z=U_K^\top(x-\mu),\qquad \hat x=\mu+U_Kz .
$$

The table reports the root mean square of the coordinate differences $x-\hat x$ at $K=8$, before any averaging of overlapping windows. EV3 measures the percentage of each group's own variance captured by its first three independently fitted components. A high EV3 indicates concentration in a few linear directions. The shared residual measures the fit to one specific walk.

| Group | Pose EV3 | Window EV3 | Pose RMSE (rad) | Window RMSE (rad) |
|---|---:|---:|---:|---:|
| G1 walk | 98.59% | 96.27% | 0.0009 | 0.0013 |
| LaFAN to G1 | 70.59% | 65.72% | 0.2009 | 0.2553 |
| Steering 1 m/s | 91.42% | 89.00% | 0.2052 | 0.2656 |
| Steering | 78.69% | 72.09% | 0.2718 | 0.3375 |
| Location | 55.07% | 50.64% | 0.4977 | 0.5859 |

The walk's residual is an in-sample value. The fit excludes root translation and rotation. These measurements alone leave balance, heading and progress toward the goal unresolved.

### Projected density

![Common-bandwidth density estimates with the recorded walk in white](assets/KDE.png)

The white line repeats the walk. Each panel smooths equal-weight observations with a Gaussian kernel using a common walk-derived bandwidth per row. Brighter colors mean higher estimated probability density per square radian. The total probability in a region is the integral over it. The fixed Steering loop in G01 becomes a bright central region after smoothing. The scatter plot shows which locations were actually observed. The density describes two projected coordinates. [Bandwidths and peaks](assets/density.json)

## 3. How the task changes the speed distribution

All three evaluations used Newton 1.7.0, 30 Hz control and 240 Hz simulation. Each used the first episode in 100 parallel environments with a 20 s limit. The three initial pose arrays and the generated LaFAN histories matched exactly. The target sequence and policy depend on the condition. The two Steering tests share one checkpoint.

![Independent compression curves and cumulative net speed](assets/G02.png)

**G02.** The first two panels show cumulative variance against the number of components. The third gives the percentage of eligible one-second blocks at or below each net speed. The shaded band spans 0.75–1.25 m/s. We skip the first second, divide the rest into non-overlapping seconds, and discard incomplete blocks and blocks containing a target change. Net speed is horizontal displacement divided by one second.

| Condition | Episodes reaching 20 s | Mean duration | Eligible blocks | Median net speed | Below 0.25 m/s |
|---|---:|---:|---:|---:|---:|
| Steering 1 m/s | 100/100 | 20.00 s | 1,900 | 0.833 m/s | 0.00% |
| Steering | 100/100 | 20.00 s | 1,596 | 2.469 m/s | 0.06% |
| Location | 87/100 | 18.78 s | 1,576 | 0.349 m/s | 32.68% |

Steering commands 0.5–5.0 m/s and changes direction and speed every 4–7 s. The median magnitude of the difference between one-second mean velocity and requested velocity was 0.204 m/s under default commands and 0.173 m/s under the fixed command. Location draws a destination 1–10 m away every 5–10 s. Its task reward depends on distance. Across all recorded frames, median horizontal distance to the active destination was 0.282 m and 66.20% of frames lay within 0.50 m. Thirteen episodes received the failure flag. These quantities describe different tasks. [Steering settings](../../output/g1_steering_newton17_full_20261109_r01/env_config.yaml) · [Location settings](../../output/g1_location_newton17_full_20261111_r01/env_config.yaml)

## 4. What remains at comparable speeds

**G03.** Keep eligible blocks inside the shaded speed band whose net displacement is at least 90% of the horizontal path length. Rebuild the ten-frame windows within each selected block. This screen identifies relatively straight movement at walking speeds. It permits different foot-contact patterns and residual speed differences.

![Speed-screened local pose and window projections](assets/G03.png)

| Condition | Retained blocks | Episodes | Median speed (m/s) | Pose RMSE (rad) | Window RMSE (rad) |
|---|---:|---:|---:|---:|---:|
| Steering 1 m/s | 1,900/1,900 | 100 | 0.833 | 0.2043 | 0.2646 |
| Steering | 174/1,596 | 52 | 1.016 | 0.2120 | 0.2712 |
| Location | 22/1,576 | 19 | 1.097 | 0.4481 | 0.5431 |

The default Steering window residual falls from 0.3375 to 0.2712 rad under this screen. The two Steering loops now occupy similar regions. Location retains larger deviations in several body regions. Using the same eight-direction pose reconstruction, the leg, waist and arm residuals for Location are 0.315, 0.419 and 0.542 rad. For default Steering they are 0.135, 0.108 and 0.274 rad.

For the fixed Steering and Location blocks, both feet registered ground force at some point in every selected second. At 1.73% and 25.45% of sampled instants respectively, neither foot exceeded the force screen. This limits how confidently the selected Location movement can be described as walking. Contact sampling at 30 Hz can miss short contacts. [Measurements](assets/metrics.json)

### G04 Where the examples come from

![Episode paths and the left and right knee angles for the selected seconds](assets/G04.png)

The upper row shows horizontal paths in metres relative to the first recorded frame. A square marks the start, gold marks the displayed excerpt and crosses mark Location goals. Below, blue and orange show left and right knee angles in radians. The chosen Location example has deeper and more frequent knee bends. Each example minimizes the absolute difference between its net speed and 1 m/s among retained blocks. This favors faster-than-typical fixed Steering motion. The panels illustrate individual cases.

## 5. How much posture survives compression

The following synchronized Newton replays use the original G1 mesh materials. Each row shows the measured or decoded pose followed by cumulative reconstructions at $K=1,2,3$. The root is fixed at the recording's initial height with identity orientation. The basis for each row uses all poses in its own group. Replay shows how much detail survives compression. Only the opening animation displays physical root motion.

**Native G1 walk** · first 30 frames

![Native walk and its first three cumulative reconstructions](assets/gifs/walk.gif)

**LaFAN sample after G1 conversion** · sample 0, all 10 frames

![One short LaFAN history with cumulative reconstructions](assets/gifs/prior.gif)

**Steering with a fixed 1 m/s command** · episode 40, steps 31–60

![Fixed Steering reconstructions](assets/gifs/straight.gif)

**Default Steering** · episode 99, steps 91–120

![Default Steering reconstructions](assets/gifs/steering.gif)

**Location** · episode 98, steps 271–300

![Location reconstructions](assets/gifs/location.gif)

Over these three policy excerpts, the respective three-component errors against each excerpt's own full poses are 0.1477, 0.0940 and 0.2492 rad. The ten-frame prior loop restarts after 0.33 s. Each other replay loops after 1.00 s. Repeated playback creates a visible boundary.

## 6. Interpretation

A shared LaFAN prior supported distinct movement patterns across the two tasks. Restricting motion to relatively straight travel near 1 m/s brought the two Steering projections closer. Location retained a broader range of poses, even in its small selected subset. The task rewards, policy weights and commands vary together across tasks. The experiment measures their combined behavior and cannot isolate the causal contribution of the prior.

The reference covers one short cycle. Adjacent frames and windows are correlated, longer episodes contribute more points, and the speed screen selects very few Location examples. These results describe the two saved policies and the observed starts. The native walk provides a reproducible coordinate system for comparison. A different walk could give different residuals.

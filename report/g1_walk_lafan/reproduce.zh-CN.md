# G1 行走实验记录与回放

[中文分析](analysis.zh-CN.md) · [English source](reproduce.md)

## 输入与评估

2026-12-08 的本地评估基于 `b277d9a`，使用各次训练的 `model.pt` 同目录下保存的环境、智能体和引擎 YAML 配置。下表样本数来自远端训练，报告中的测量值来自本地重新评估。首行为两项任务共用的官方冻结先验。

| 文件或训练清单 | 训练样本数 | 权重 SHA-256 |
|---|---:|---|
| [LaFAN](../../data/models/smp_priors/smp_prior_lafan.pt) | — | `93f14378cc9501e7ec2d52387c930320fcccc341580cbe69e17d5a61c667142f` |
| [Steering](../../output/g1_steering_newton17_full_20261109_r01/run_manifest.json) | 2,267,676,672 | `1b12be77f1e4fe5095a45d545903d2dc375bdf720addd999491b890159680ceb` |
| [Location](../../output/g1_location_newton17_full_20261111_r01/run_manifest.json) | 2,280,783,872 | `89167eb1d951437db0cd3f93de45c51a65daa91ae44022ebe5d44da81efde306` |

[扩散配置](../../tools/diffusion_model/config/tinymdm_multi_clip.yaml) 使用 TinyMDM。GSI 采用 EMA 权重和 10 步 DDPM 推理，分 16 批，每批 256 段。训练时的 SDS 时间步为 22、15 和 8。[适配器检查](assets/check_adapter.py) 先将原始标准骨架旋转投影到 Humanoid 有效关节坐标，再用相对四元数的旋转角与 G1 往返转换结果比较。整体误差计入全部 14 个通道，包括固定通道。

[采样脚本](assets/capture.py) 在 RTX 5070 上使用 WarpSim 环境，版本为 Newton 1.7.0、Warp 1.18、Torch 2.10.0+cu128 和 MuJoCo Warp 3.15。构建时 NumPy 和 Torch 的种子均为 123，重置前设为 20261208。TEST 模式下，每步记录执行前的有效指令和执行后的状态。初始状态单独保存，保留首次终止帧，排除后续重置后的数据。固定条件将速度上下限都设为 1，关闭随机方向。其他条件沿用保存的指令配置。

[固定指令](assets/straight.npz)、[默认 Steering](assets/steering.npz) 和 [Location](assets/location.npz) 按环境编号拼接各回合，用累计长度拆分。每帧依次为 XYZ、根节点旋转向量和 29 个 G1 关节角。三组初始状态、转换前及转换后的 GSI 样本逐项相同，分析只计入[一份先验样本](assets/steering_gsi.npz)。

首次默认 Steering 采样未记录足部接触力。补充接触力记录后使用同样种子重新运行，轨迹未能逐位复现。报告保留原始轨迹，接触对比仅使用另外两组。链接中的采样脚本已加入接触力记录。某侧脚踝的地面接触力向量模长超过 0.1 N 时判为该侧接触。

## 从采样记录到图表

1. [分析脚本](assets/study.py) 将数据中心化，保留各维原有尺度，拟合 PCA 并输出[测量结果](assets/metrics.json)、[回放清单](assets/pca/analysis.json) 和 G01–G04。各秒记录依次为回合编号、回合内偏移、全局偏移、净速度、净位移与路径长度之比、任务误差。偏移从零开始。每个入选片段提供 30 帧姿态和 21 个窗口，位移从片段前一帧起算。
2. [密度估计](assets/density.py) 对 384 × 384 的直方图做平滑，按参考行走计算 Scott 带宽。姿态沿 PC1 和 PC2 的核标准差为 0.29894 和 0.27416 rad，窗口为 1.04732 和 0.79298 rad。同一行共用色标。
3. [渲染脚本](assets/render.py) 仅在回放阶段使用 Newton 1.0，保留 [G1 资产](../../data/assets/g1/g1.xml) 自带的深浅材质。三个策略示例的正向运动学刚体位置与仿真记录之间的最大误差低于 0.002 mm。局部视图将骨盆固定在 0.75608 m 高处，世界视图只平移水平原点。[合成脚本](assets/compare.py) 按[录制清单](assets/gifs/recordings.json) 核对 24 个源动图的哈希和逐帧时长，再将每四个画面同步合成。

## 查看已保存的动作

请在仓库根目录执行，并确保本地包含 assets 目录且有可用的 CUDA 图形显示环境。以下命令读取已保存的 PCA 结果，打开完整片段，包含动图截取范围之外的部分。前五条使用课堂视图，最后一条恢复 Location 根节点运动以便对照。报告动图使用单独的取景和下表所示的偏移。

```powershell
conda activate mimickit-newton
python tools/motion_analysis/play_analysis.py --manifest report/g1_walk_lafan/assets/pca/analysis.json --group walk --mode pose --basis independent --clip 0 --components 3 --view classroom
python tools/motion_analysis/play_analysis.py --manifest report/g1_walk_lafan/assets/pca/analysis.json --group prior --mode pose --basis independent --clip 0 --components 3 --view classroom
python tools/motion_analysis/play_analysis.py --manifest report/g1_walk_lafan/assets/pca/analysis.json --group straight --mode pose --basis independent --clip 40 --components 3 --view classroom
python tools/motion_analysis/play_analysis.py --manifest report/g1_walk_lafan/assets/pca/analysis.json --group steering --mode pose --basis independent --clip 99 --components 3 --view classroom
python tools/motion_analysis/play_analysis.py --manifest report/g1_walk_lafan/assets/pca/analysis.json --group location --mode pose --basis independent --clip 98 --components 3 --view classroom
python tools/motion_analysis/play_analysis.py --manifest report/g1_walk_lafan/assets/pca/analysis.json --group location --mode pose --basis independent --clip 98 --components 3 --view comparison
```

| 组别 | 片段编号 | 首帧偏移 | 帧数 | 净速度 (m/s) |
|---|---:|---:|---:|---:|
| walk | 0 | 0 | 30 | 完整参考动作为 1.002 |
| prior | 0 | 0 | 10 | — |
| straight | 40 | 30 | 30 | 1.00284 |
| steering | 99 | 90 | 30 | 1.00172 |
| location | 98 | 270 | 30 | 0.98851 |

仓库默认忽略本地 assets 目录。分享报告时请将该目录与 Markdown 文件一起保留。远端训练目录和模型文件需要单独提供。

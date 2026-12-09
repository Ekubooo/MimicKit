# 实验记录、资产清单与交互回放指南

**中文对照译版，英文为原版。** [English source](reproduce.md) · [主分析报告](analysis.zh-CN.md) · [文献综述](literature_review.zh-CN.md)

本文档记录支持 [analysis.zh-CN.md](analysis.zh-CN.md) 的全部冻结输入、软件环境、SHA-256 校验值、重绘脚本、图表-资产映射以及**仅播放**交互命令。

---

## 1. 运行环境与冻结实验输入

所有离线分析、绘图及交互式 3D 回放均在仓库根目录的 `mimickit-newton` Conda 环境中执行。G1 策略轨迹另行采集于 `WarpSim` Conda 环境（**Newton 1.7.0**）。

| 用途 | Conda 环境 | 物理后端与核心包版本 | GPU |
|---|---|---|---|
| 回旋踢采样与轨迹采集、离线 PCA、统一绘图及全部 3D 回放 | `mimickit-newton` | **Newton 1.0.0**、Warp 1.12.0、MuJoCo 3.5.0、MuJoCo-Warp 3.5.0.2、Torch 2.10.0+cu128 | RTX 5070 |
| G1 Steering / Location 策略轨迹采集 | `WarpSim` | **Newton 1.7.0**、Warp 1.18.0、MuJoCo 3.15.0、MuJoCo-Warp 3.15.0、Torch 2.10.0+cu128 | RTX 5070 |

### 1.1 已核验的模型与动作校验值（SHA-256）

| 案例 | 输入资产 | 用途与训练规模 | SHA-256 |
|---|---|---|---|
| 案例一 | `data/motions/humanoid/humanoid_spinkick.pkl` | 78 帧 @ 60 Hz → 重采样 39 帧 @ 30 Hz（`WRAP`） | `0e2468b1d2812bf625a6847c8aaa53dceb5cb58a0a0ec8e78f0744656dfc77e3` |
| 案例一 | `data/models/smp_priors/smp_prior_spinkick.pt` | 官方冻结单动作先验（EMA，50 步 DDPM，seed 0，512 段） | `86d19ae21efda6d494e4d13801d4a82a41ac1ca4ad971243fba955ea2f71e064` |
| 案例一 | `data/models/smp_humanoid_spinkick_model.pt` | **D**——官方 Isaac Gym 预训练策略 | `339276f5ae545928d302cf987d454ab4a64e4d5eb3f6ba3dce9bc5b77b977bc7` |
| 案例一 | `output/a5000_spinkick_full_r01/model.pt` | **E**——Newton 1.0.0 自训练策略（400,031,744 样本） | `38397cf0447cf279d6384d3317475f7b4f66705e12d7e5a3608b9fc42651000c` |
| 案例二 | `data/models/smp_priors/smp_prior_lafan.pt` | 官方冻结多动作 LaFAN 先验（EMA，10 步 DDPM GSI，4,096 段） | `93f14378cc9501e7ec2d52387c930320fcccc341580cbe69e17d5a61c667142f` |
| 案例二 | `output/g1_steering_newton17_full_20261109_r01/model.pt` | G1 Steering 策略（Newton 1.7.0，2,267,676,672 样本） | `1b12be77f1e4fe5095a45d545903d2dc375bdf720addd999491b890159680ceb` |
| 案例二 | `output/g1_location_newton17_full_20261111_r01/model.pt` | G1 Location 策略（Newton 1.7.0，2,280,783,872 样本） | `89167eb1d951437db0cd3f93de45c51a65daa91ae44022ebe5d44da81efde306` |

### 1.2 轨迹采集协议与已知说明

- **案例一（回旋踢 Newton 1.0.0 配对评测）：** 基于代码版本 `b277d9a`，通过 [collect.py](../humanoid_spinkick_transfer/assets/collect.py) 在独立进程中分别采集 **D** 与 **E**，共用 [newton_engine.yaml](../../data/engines/newton_engine.yaml)、[smp_humanoid_env.yaml](../../data/envs/smp_humanoid_env.yaml) 与 [smp_humanoid_agent.yaml](../../data/agents/smp_humanoid_agent.yaml)。构建种子 `123`，重置前种子 `20261007`，确定性 `AgentMode.TEST`，100 并行环境，10 s 时限，30 Hz 控制 / 240 Hz 仿真，关闭 GSI。100 对 69 维初始状态逐位一致。终止码 `1` 与 `3` 分别表示失败与超时。四任务单环境迁移基准归档于 [output/smp_migration/REPORT.md](../../output/smp_migration/REPORT.md)。
- **案例二（G1 LaFAN Newton 1.7.0 评测）：** 基于代码版本 `b277d9a`，通过 [capture.py](../g1_walk_lafan/assets/capture.py) 加载 `output/g1_*_newton17_full_*/` 下各次训练保存的 YAML 配置。构建种子 `123`，重置前种子 `20261208`，`AgentMode.TEST`，100 并行环境，20 s 时限，30 Hz 控制 / 240 Hz 仿真，开启 GSI（10 步 DDPM，16 批 × 256）。固定指令条件将目标速度上下限均设为 `1.0` 并关闭随机方向。三组初始姿态数组与 GSI 样本库逐位一致。*接触力记录说明：* 首次默认 `Steering` 采样未记录脚踝接触力；补充日志后用同种子重跑未能逐位复现原轨迹，因此保留原始档案，足部接触统计（脚踝地面接触力模长 `> 0.1 N`）仅纳入固定 Steering 与 Location 两组。
- **回放运动学校验：** 3D 世界坐标回放的 FK 刚体位置与仿真保存的刚体位置最大差异在案例一 `< 0.001 mm`，在案例二 `< 0.002 mm`。

---

## 2. 资产统一管理与图表重绘

全部视觉资产（复用原图、重绘/优化新图、动图、预览静帧与汇总 JSON）均已统一复制或生成到 `report/smp_pca_analysis/assets/` 下，使整合报告阅读与展示完全自包含。原有目录（`report/humanoid_spinkick/`、`report/humanoid_spinkick_transfer/` 与 `report/g1_walk_lafan/`）保持原样未改动。

如需通过 [build_assets.py](assets/scripts/build_assets.py) 依据已有冻结 `.npz` 档案重新生成重绘图（`F01`–`F06`、`F11`、`F12`）与综合诊断数据（[unified_diagnostics.json](assets/data/unified_diagnostics.json)）（不启动物理仿真或扩散采样）：

```powershell
conda activate mimickit-newton
python report/smp_pca_analysis/assets/scripts/build_assets.py
```

### 图表与资产对应清单

| 图号 | 本地文件（`assets/plots/...`） | 来源说明 | 配套动图（`assets/gifs/...`） |
|---|---|---|---|
| **F01** | `F01_spinkick_variance.png` | `build_assets.py` 重绘（统一色板） | `spinkick/reference_00_*.gif`、`spinkick/generated_00_*.gif` |
| **F02** | `F02_spinkick_k_error.png` | `build_assets.py` 重绘（统一色板） | 同上 K=1/2/3 局部回放 |
| **F03** | `F03_spinkick_joint_curves.png` | `build_assets.py` 重绘 | 同上 K=1/2/3 局部回放 |
| **F04** | `F04_spinkick_loadings.png` | `build_assets.py` 重绘（姿态与窗口独立色标） | 同上 K=1/2/3 局部回放 |
| **F05** | `F05_spinkick_gaussian_vs_kde.png` | `build_assets.py` 重绘（2×2 单高斯 vs. KDE） | `spinkick/reference_00_full.gif`、`spinkick/generated_00_full.gif` |
| **F06** | `F06_spinkick_denoising_stages.png` | `build_assets.py` 重绘（统一色板 + 标注 SDS 区间） | `spinkick/stage_t{49,39,29,19,09,00}_sample00.gif` |
| **F07** | `F07_spinkick_shared_pca.png` | 原样复制自 `humanoid_spinkick_transfer/assets/G12.png` | `spinkick/G15.gif`、`spinkick/G16_00.gif`、`spinkick/G16_01.gif` |
| **F08** | `F08_spinkick_divergence.png` | 原样复制自 `humanoid_spinkick_transfer/assets/G14.png` | `spinkick/G16_00.gif`、`spinkick/G16_01.gif` |
| **F09** | `F09_g1_shared_pca.png` | 原样复制自 `g1_walk_lafan/assets/G01.png`（保留 G1 原色） | `g1/world.gif`、`g1/{walk,prior,straight,steering,location}.gif` |
| **F10** | `F10_g1_compression_speed.png` | 原样复制自 `g1_walk_lafan/assets/G02.png`（保留 G1 原色） | `g1/world.gif` |
| **F11** | `F11_g1_screened_pca.png` | `build_assets.py` 重绘（保留 G1 原色，提升 Location 可见度） | `g1/{straight,steering,location}.gif` |
| **F12** | `F12_g1_paths_knees.png` | `build_assets.py` 重绘（保留 G1 原色 + 叠加 `G1 walk` 膝角） | `g1/world.gif`、`g1/{straight,steering,location}.gif` |
| **A01–A04** | `appendix/A01..A04_*.png` | 原样复制自 `humanoid_spinkick_transfer/assets/plots/` | `spinkick/generated_00..03_full.gif`（对应 `A02`） |

`assets/data/` 下的关键归档 JSON 数值文件：
- [spinkick_metrics.json](assets/data/spinkick_metrics.json) · [spinkick_policy_metrics.json](assets/data/spinkick_policy_metrics.json) · [spinkick_decode_diagnostics.json](assets/data/spinkick_decode_diagnostics.json)
- [g1_metrics.json](assets/data/g1_metrics.json) · [g1_adapter.json](assets/data/g1_adapter.json) · [unified_diagnostics.json](assets/data/unified_diagnostics.json)

---

## 3. 交互式 3D 回放命令（仅播放）

在仓库根目录激活一次环境（需要可用的 CUDA OpenGL 显示环境及本地归档的 PCA 快照）：

```powershell
conda activate mimickit-newton
```

以下全部命令均调用 `tools/motion_analysis/play_analysis.py` 读取已校验快照，**不执行采样、不训练模型、也不重算 SVD**。视图选项：`--view classroom` 上方显示完整局部动作、下方并排累计 `K=1/2/3`；`--view local` 为固定根节点双角色对比；`--view comparison` 恢复原生根节点运动并使用跟随镜头。

### 3.1 案例一——Humanoid 回旋踢（先验与控制策略）

参考动作与先验片段的课堂压缩对比（对应 `F01`–`F04`）：
```powershell
python tools/motion_analysis/play_analysis.py --manifest report/humanoid_spinkick_transfer/assets/data/analysis.json --group reference --clip 0 --mode pose --basis independent --view classroom
python tools/motion_analysis/play_analysis.py --manifest report/humanoid_spinkick_transfer/assets/data/analysis.json --group generated --clip 0 --mode pose --basis independent --view classroom
python tools/motion_analysis/play_analysis.py --manifest report/humanoid_spinkick_transfer/assets/data/analysis.json --group generated --clip 0 --mode window --basis shared --components 29 --view local
```

片段 0 的反向去噪快照对比（对应 `F06`：`t = 49`、`t = 19`、`t = 0`）：
```powershell
python tools/motion_analysis/play_analysis.py --manifest report/humanoid_spinkick_transfer/assets/data/analysis.json --group stage_49 --clip 0 --mode pose --basis shared --components 28 --view local
python tools/motion_analysis/play_analysis.py --manifest report/humanoid_spinkick_transfer/assets/data/analysis.json --group stage_19 --clip 0 --mode pose --basis shared --components 28 --view local
python tools/motion_analysis/play_analysis.py --manifest report/humanoid_spinkick_transfer/assets/data/analysis.json --group stage_0 --clip 0 --mode pose --basis shared --components 28 --view local
```

Newton 配对策略执行轨迹（对应 `F07`、`F08` 与同步策略回放——编号 00 早期跌倒与编号 01 倒地超时）：
```powershell
python tools/motion_analysis/play_analysis.py --manifest report/humanoid_spinkick_transfer/assets/policy/analysis.json --group D --mode pose --basis independent --clip 1 --view classroom
python tools/motion_analysis/play_analysis.py --manifest report/humanoid_spinkick_transfer/assets/policy/analysis.json --group E --mode pose --basis independent --clip 1 --view classroom
python tools/motion_analysis/play_analysis.py --manifest report/humanoid_spinkick_transfer/assets/policy/analysis.json --group D --mode pose --basis independent --clip 0 --components 28 --view comparison
python tools/motion_analysis/play_analysis.py --manifest report/humanoid_spinkick_transfer/assets/policy/analysis.json --group D --mode pose --basis independent --clip 1 --components 28 --view comparison
python tools/motion_analysis/play_analysis.py --manifest report/humanoid_spinkick_transfer/assets/policy/analysis.json --group E --mode pose --basis independent --clip 1 --components 28 --view comparison
```

### 3.2 案例二——Unitree G1 行走（LaFAN 先验与任务策略）

播放器将打开完整片段（正文第 4 节动图截取的 30 帧 / 1.00 s 偏移分别为：`straight` 回合 40 偏移 30、`steering` 回合 99 偏移 90、`location` 回合 98 偏移 270）：

```powershell
python tools/motion_analysis/play_analysis.py --manifest report/g1_walk_lafan/assets/pca/analysis.json --group walk --mode pose --basis independent --clip 0 --components 3 --view classroom
python tools/motion_analysis/play_analysis.py --manifest report/g1_walk_lafan/assets/pca/analysis.json --group prior --mode pose --basis independent --clip 0 --components 3 --view classroom
python tools/motion_analysis/play_analysis.py --manifest report/g1_walk_lafan/assets/pca/analysis.json --group straight --mode pose --basis independent --clip 40 --components 3 --view classroom
python tools/motion_analysis/play_analysis.py --manifest report/g1_walk_lafan/assets/pca/analysis.json --group steering --mode pose --basis independent --clip 99 --components 3 --view classroom
python tools/motion_analysis/play_analysis.py --manifest report/g1_walk_lafan/assets/pca/analysis.json --group location --mode pose --basis independent --clip 98 --components 3 --view classroom
python tools/motion_analysis/play_analysis.py --manifest report/g1_walk_lafan/assets/pca/analysis.json --group location --mode pose --basis independent --clip 98 --components 3 --view comparison
```

---

## 4. 版本控制与分享说明

按仓库 `.gitignore` 规则，Git 仅跟踪 `report/smp_pca_analysis/` 下的四份 Markdown 文档（`analysis.md`、`reproduce.md`、`analysis.zh-CN.md`、`reproduce.zh-CN.md`），本地 `assets/` 默认忽略。离线分享或汇报展示时，请将 `report/smp_pca_analysis/assets/` 与四份 Markdown 一起打包；如需现场启动交互式 3D 回放，还需一并保留 `report/humanoid_spinkick_transfer/assets/` 与 `report/g1_walk_lafan/assets/pca/` 下的归档快照。

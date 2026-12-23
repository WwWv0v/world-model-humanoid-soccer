# World-Model Humanoid Soccer

**人形机器人射门策略 · 第 20,486 轮 D 方案在 24,576 次仿真射门中进球 19,432 次，三档平均进球率为 79.07%。**

[下载 v0.2.0 最优权重](https://github.com/WwWv0v/world-model-humanoid-soccer/releases/download/v0.2.0/checkpoint-20486-D-v0.2.0.tar.gz) · [校验与安装](#下载和评估) · [配对实验报告](results/paired_continuation/README.md) · [逐回合数据](results/paired_continuation)

SuperMimic-inspired differentiable world-model auxiliary updates for retraining the open-source T1 soccer policy on one consumer GPU. An independent experiment, not an official implementation of either paper.

本项目基于 [Learning Vision-Driven Reactive Soccer Skills for Humanoid Robots](https://arxiv.org/abs/2511.03996) 的公开代码，在原有 PPO/AMP 中加入动力学预测、短时可微 rollout 和受 KL 约束的辅助策略更新。策略和判别器从随机初始化开始训练，物理采样由 Isaac Gym 完成。训练时，D 方案优先从触球前的状态展开预测，用球速、方向和过门线位置构造可微射门奖励。部署时，策略直接输出动作，无需运行世界模型。

## 最新结果 · 触球前的策略优化

从同一份第 19,886 轮权重出发，原方法和 D 方案各续训 600 轮。两组均使用 4 步可微想象，每组采集 58,982,400 次物理环境转移。终评每档 8,192 回合，三档等权。

| 第 20,486 轮策略 | 静止球 | 0.3 m/s | 0.5 m/s | 移动球平均 | 三档平均 |
|---|---:|---:|---:|---:|---:|
| 原方法（on） | 85.57% | 81.31% | 61.46% | 71.39% | 76.11% |
| **触球优化（D）** | **85.63%** | **85.93%** | **65.65%** | **75.79%** | **79.07%** |
| D − on（百分点） | +0.06 | +4.61 | +4.19 | +4.40 | +2.95 |

**D 方案多进了 726 球，其中 721 球来自移动球。** 三档平均差的 97.5% 配对区间为 [+2.07, +3.87] 个百分点。差值按原始计数计算。起点会影响结果，在第 17,400 轮起点，D 方案的三档平均进球率为 70.38%，低于同起点原方法的 73.27%。

79.07% 是目前本项目最高的三档平均实测值。与历史发布的第 19,886 轮模型（78.52%）相比高 **0.55 个百分点**。两次评测使用不同设备，探索性 95% 配对区间为 [−0.21, +1.34] 个百分点，尚不能确认相对旧纪录有稳定提升。所有训练起点来自同一条轨迹。

[两个起点的设计与样本量](results/paired_continuation/README.md) · [统计汇总](results/paired_continuation/summary.json) · [发布权重 SHA256](artifacts/checkpoint_20486.json)

## 动作对比演示 · 作者原模型与 79.07% 模型

![作者原模型与第 20,486 轮 D 方案的三档射门对比，自动循环播放](docs/assets/policy-comparison.gif)

**蓝色半透明为作者原模型，金色实体为第 20,486 轮 D 方案。** 动图约 95 秒，自动循环播放。展开下方播放器可暂停或拖动进度。GitHub 启用“减少动画”时，自动播放会遵循访客设置。

<details>
<summary>完整视频播放器与原始视频下载</summary>

https://github.com/user-attachments/assets/37b8bbcf-75ae-4ab7-9c4a-0506aa309353

[下载原始分辨率视频（2880 × 1620，30 fps，约 90 MB）](https://github.com/WwWv0v/world-model-humanoid-soccer/releases/download/v0.2.0/author-vs-20486-D-original.mp4)

</details>

视频依次展示静止球、0.3 m/s 和 0.5 m/s 滚动球，每档保留前 4 个固定试次。两套策略在相同初始条件下独立仿真，再将动作与球路叠加。触球附近同步慢放至 0.5 倍速，侧栏显示仿真时间和射门结果。

这 12 对试次用于观察动作。**79.07%** 来自第 20,486 轮 D 方案的 [24,576 回合独立评测](results/paired_continuation/README.md)。[查看轨迹与配对校验](results/paired_continuation/visualization) · [视频时间轴](docs/assets/policy-comparison.json)

## 从头训练至第 19,886 轮

**原论文报告：8 张 NVIDIA V100，训练约 1 天。本项目实测：1 张 RTX 4070 12GB，累计纯训练约 24 小时，得到 19886 轮模型。**

| 配置 | 原论文报告 | 本项目选中保存点 |
|---|---|---|
| 显卡 | 8 × NVIDIA V100 | **1 × RTX 4070 12GB** |
| 并行训练环境 | 16384 | 4096 |
| 更新轮数 | 20000 | 19886 |
| 用时 | 约 1 天 | **约 1 天累计纯训练**，评估和调试另计 |

原配置来自论文附录 Training details，不代表最低硬件需求。本项目计时包含世界模型、辅助更新及训练保存开销，扣除独立评估；初始化、恢复预热、排队、调试和其他实验也不计入。硬件、采样规模和计时口径不同；目前没有同机从头训练 PPO 对照，**不宣称世界模型实现 8 倍加速**。见 [方法与限制](docs/METHOD.md)。

## v0.1.0 基线评估 · 同 GPU、同种子、同脚本

同一张 RTX 4070 上顺序重新评估三套模型：三档各 **8192 回合**，共 **73728 回合**。评估采用 256 个环境分批运行；4096 是训练环境数。

| 模型 | 0 m/s | 0.3 m/s | 0.5 m/s | 三档平均进球率 |
|---|---:|---:|---:|---:|
| 作者发布模型 | **89.17%** | 64.89% | 61.56% | 71.88% |
| 自训 17400 轮 | 79.63% | 79.63% | **75.96%** | 78.41% |
| **自训 19886 轮** | 85.79% | **83.12%** | 66.65% | **78.52%** |

19886 轮比作者发布模型平均高 **6.64 个百分点**，配对分组 bootstrap 95% 区间 **[5.60, 7.64]**。与 17400 轮只差 **0.11 个百分点**，95% 区间 **[-0.77, 0.98]**，尚不能判定二者有明确平均差异；按预先声明的平均值规则选 19886 轮展示。作者静态球更强，17400 轮的最快滚动球档更强。

![三档进球率](docs/assets/goal_rates.png)

作者完整评估器未公开。本仓库根据公开条件重建统一脚本，直接比较发布模型；作者分数不是论文原表数值。结论限于仿真三档射门任务，尚未证明完整足球、实机能力或世界模型的因果加速效果，且只有一个训练种子。

- [完整对照报告](results/paired_8192/comparison.md)、[机器可读结果](results/paired_8192/comparison.json)、[逐回合记录](results/paired_8192/evaluations)
- [训练时间记录](results/training_provenance.json)、[原始协议与代码哈希](results/paired_8192/plan.json)
- [模型 manifest / SHA256](artifacts/checkpoints.json)、[v0.1.0 模型发布](https://github.com/WwWv0v/world-model-humanoid-soccer/releases/tag/v0.1.0)

## 辅助梯度消融与触球前策略优化

在世界模型拟合时增加触球样本，能让模型更多地学习碰撞。策略更新还需要回答另一个问题——**哪些动作能让球更快、更准地射向球门？** 为此，D 组优先从触球前的状态开始想象，并根据预测球速、方向和过门线位置的变化计算可微奖励。两项改动仅用于训练，推理时仍使用原策略接口。

下表比较原接触分支 A 与组合方案 D。每组从同一阶段的检查点续训 600 轮，每档评估 1,024 回合。移动球进球率取 0.3 和 0.5 m/s 两档平均。

| 续训起点 | A 组 | D 组 | D − A（百分点） | 更换评估种子后 D − A（百分点） |
|---:|---:|---:|---:|---:|
| 8,800 轮 | 54.00% | 43.85% | −10.16 | −10.01 |
| 13,000 轮 | 66.65% | **74.66%** | **+8.01** | **+6.45** |

**改进效果随起点变化。** D 组在 13,000 轮起点多进了 164 球，在 8,800 轮起点少进了 208 球。两组都使用辅助梯度。另有四个训练阶段的开关对照，单独检验辅助梯度本身的作用。所有起点来自同一条训练轨迹。本节的 A 组采用接触建模，和最新续训实验的原方法（on）不同。

[五组对照、开关实验与复现步骤](docs/CONTACT_GRADIENT.md) · [汇总数据](results/contact_gradient/summary.json) · [匿名逐回合记录](results/contact_gradient/trials.csv.gz)

## 安装

验证环境：Linux、Python 3.8.20、PyTorch 2.4.1+cu118、NumPy 1.23.5、Pinocchio 2.7.0、Isaac Gym Preview 4。RTX 4070 12GB、Ryzen 5 9600X、约 48GB RAM 已完成长时间训练。RTX 50 系显卡不在这个旧版 CUDA 环境的已验证支持范围内。

```bash
git clone https://github.com/WwWv0v/world-model-humanoid-soccer.git
cd world-model-humanoid-soccer
```

先安装 Conda，再从 [NVIDIA](https://developer.nvidia.com/isaac-gym) 获取并解压 Isaac Gym Preview 4，本仓库不重新分发 SDK。环境路径避免空格。

```bash
export ISAAC_GYM_ROOT=/absolute/path/to/isaacgym
bash scripts/setup_soccer_env.sh cuda
conda activate soccer_legacy_cuda
./soccer-small prepare
./soccer-small doctor --device cuda:0
./soccer-small native-smoke --device cuda:0
./soccer-small self-test
```

`prepare` 下载并校验作者原始代码与模型；`third_party/` 不入 Git。自定义环境可设置 `SOCCER_PYTHON=/absolute/path/to/env/bin/python`。编译依赖与详细步骤见 [复现说明](docs/REPRODUCE.md)。

## 下载和评估

下载第 20,486 轮 D 方案的完整检查点，安装脚本只依赖 Python 标准库，自动校验压缩包和权重的 SHA256。运行仿真前需完成上方安装步骤。

```bash
python3 -m scripts.release_assets --best

# 每档 8,192 回合，每个进程独立评测一档。请使用新的输出目录。
for speed in 0.0 0.3 0.5; do
  ./soccer-small eval --device cuda:0 --config configs/evaluate_8192.json \
    --checkpoint checkpoints/ours_20486_D.pth --speed "$speed" \
    --output "outputs/ours_20486_D/speed_$speed"
done
```

[发布页与离线下载](https://github.com/WwWv0v/world-model-humanoid-soccer/releases/tag/v0.2.0) · [复现实验命令](results/paired_continuation/README.md#复算与复现)

旧版安装入口仍提供第 17,400 和 19,886 轮两个基础模型。以下命令复现原有的三模型评测与回放。

```bash
python3 -m scripts.release_assets
python -m scripts.reproduce compare --output outputs/comparison
```

自训检查点保留策略、判别器、优化器、世界模型、归一化和随机状态。发布前将训练路径改为相对路径，并验证所有张量内容一致。作者权重通过 `prepare` 从原归档获取。当前续训入口支持从原架构基础模型开始训练，D 方案权重可直接评测，暂不支持用它恢复接触分支续训。

## 从头训练

```bash
# 重新测量作者模型，再明确冻结公开条件重建协议。
python -m scripts.reproduce align --config configs/train_4070.json

./soccer-small train --group world_model --device cuda:0 \
  --config configs/train_4070.json --output outputs/world_model

# 纯 PPO 对照：独立输出目录，与世界模型组顺序运行。
./soccer-small train --group ppo --device cuda:0 \
  --config configs/train_4070.json --output outputs/ppo
```

默认最多纯训练 24 小时，每 200 轮监控评估 256 次/档，最终评估 8192 次/档，实际墙钟时间超过 24 小时。发布模型经历 11000、13200 轮的分段续训；一次连续的新训练不保证逐位复现相同轨迹或分数。历史配置保留审计，推荐使用 `train_4070.json`，不直接使用 `soccer_author_resume_*` 的历史路径。

## 作者蓝色透明 / 自训实体可视化

仓库已包含上方演示的两组 GPU 仿真轨迹，无需重新训练或运行 GPU 仿真。先运行 `prepare` 获取机器人 URDF/网格，再使用独立的 Python 3.11 环境：

```bash
conda create -n soccer_viewer python=3.11 -y
conda activate soccer_viewer
python -m pip install -r requirements-soccer-viewer.txt
python -m scripts.soccer_small.overlay_viewer \
  --recordings results/paired_continuation/visualization --port 16008
```

打开 <http://127.0.0.1:16008>。作者原模型为蓝色半透明，第 20,486 轮 D 方案为金色实体。可切换球速、固定试次和播放速度。保留全部试次，包括未进球的片段。

## 来源、引用与许可

- 足球项目：[Humanoid Kick](https://humanoid-kick.github.io/)、[论文](https://arxiv.org/abs/2511.03996)、[作者代码](https://doi.org/10.5281/zenodo.21620490)、[实验数据](https://doi.org/10.5061/dryad.jwstqjqps)。
- 方法启发：[Uni-SuperMimic](https://github.com/Motphys/Uni-SuperMimic)，不声称复现其完整算法。
- 新增代码：[BSD-3-Clause](LICENSE)；第三方代码、资源与 SDK 范围见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

使用时请同时引用原足球论文，说明采用本仓库的辅助训练和公开条件重建评估；仓库引用见 [CITATION.cff](CITATION.cff)。

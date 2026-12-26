# 复现说明

训练与可视化环境分开，避免现代 NumPy/PyTorch 破坏旧版 Isaac Gym。验证机器为 Ubuntu 24.04.4、驱动 580.178.04、RTX 4070 12GB、Ryzen 5 9600X、约 48GB RAM。`nvidia-smi` 的 CUDA 能力上限不等于 Torch 实际使用的 CUDA 版本。

缺少编译器或 `crypt.h` 时，在训练环境中安装：

```bash
conda install -c conda-forge c-compiler cxx-compiler libxcrypt -y
export CPATH="$CONDA_PREFIX/include${CPATH:+:$CPATH}"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

SDK 自行从 NVIDIA 下载，设置 `ISAAC_GYM_ROOT` 后安装。`doctor` 导入成功不替代原生物理测试，应运行 `native-smoke`。作者资源由 `prepare` 下载校验；自训权重从 Releases 获取。

## 入口

- 使用 `python -m scripts.release_assets --best` 安装第 20,486 轮关闭组（种子 2027）的完整检查点和推理权重。离线安装时追加 `--archive /path/to/checkpoint-20486-off-seed2027-v0.3.0.tar.gz`。见[多种子续训复验](../results/continuation_ablation/README.md)。
- 使用 `python -m scripts.release_assets --d-20486` 安装第 20,486 轮 D 方案。离线安装时追加 `--archive /path/to/checkpoint-20486-D-v0.2.0.tar.gz`。见[同起点续训实验](../results/paired_continuation/README.md)。
- 运行 `python -m scripts.continuation_results --check` 可从 30,720 对回合复算两个起点的统计结果，仅依赖 NumPy 和标准库。

- `python -m scripts.release_assets`：下载并验证两份完整自训保存点；也可 `--archive /path/to/checkpoints-v0.1.0.tar.gz` 离线安装。
- `python -m scripts.reproduce compare --output outputs/comparison`：当前机器上同 GPU、同种子、同脚本重新评估三模型并录制回放。不等待历史机器的队列。GPU 必须没有其他计算任务，输出目录必须不存在。
- `python -m scripts.reproduce align --config configs/train_4070.json`：测量作者模型并保存是否对齐原表的审计，再明确冻结公开条件重建协议。原审计返回未对齐时保留该事实，不将其冒充通过。
- `python -m scripts.reproduce verify-results`：不运行仿真，从全部逐回合记录重算摘要与配对分组区间，核对发布结果。
- `./soccer-small self-test`：需先 `prepare`，覆盖 CPU 逻辑与梯度，不替代 GPU 物理验证。

新机器训练采用 `configs/train_4070.json`，评估采用 `configs/evaluate_8192.json`；其他 `soccer_*` 配置为历史审计材料，可能引用并未发布的早期检查点。

4096 训练环境每轮产生 98304 个转移；评估是 256 并行、每档累计 8192 回合。每 200 轮评估和最终评估另计，24 小时纯训练对应超过 24 小时的墙钟时间。改变并行数后相同轮数不代表相同样本预算。

若新一轮失败，保留日志，修复后使用新的输出目录。原论文数值仅作外部目标；本仓库作者发布模型的直接测量不能冒充原表值。

# 作者原模型与 84.64% 策略的动作回放

每个球速单独启动两个 Isaac Gym Preview 4 进程，均使用 CPU PhysX 和 256 个环境。按环境编号保留前 4 个试次。两个进程分别加载作者公开权重与第 20,486 轮关闭组的精简权重，独立计算动作、接触和球路。三档的初始状态与观测摘要、物理参数摘要均通过[配对校验](paired_conditions.json)。

| 初始球速 | 作者轨迹 | 自训轨迹 | 作者进球 | 自训进球 |
|---|---|---|---:|---:|
| 静止球 | [蓝色](author_v0) | [金色](ours_v0) | 2/4 | 4/4 |
| 0.3 m/s | [蓝色](author_v03) | [金色](ours_v03) | 2/4 | 3/4 |
| 0.5 m/s | [蓝色](author_v05) | [金色](ours_v05) | 1/4 | 3/4 |

每个目录中的 `result.json` 记录权重、触球时间和终止结果。`trajectory.npz` 以 50 Hz 保存机器人根姿态、关节和球的运动。终止后停留在自动重置前的最后姿态。视频仅在首次触球附近同步慢放，保留全部试次。[正式进球率](../README.md)来自单独的 GPU 评测。

按[项目首页](../../../README.md#下载和评估)准备权重和环境后，可在仓库根目录重录动作。请使用新的输出目录。

```bash
for speed in 0 0.3 0.5; do
  for policy in author ours; do
    checkpoint=third_party/soccer_small/code/logs/model.pth
    if [ "$policy" = ours ]; then
      checkpoint=checkpoints/ours_20486_off_seed2027.pth
    fi
    ./soccer-small record --device cpu --config configs/evaluate_8192.json \
      --checkpoint "$checkpoint" --speed "$speed" --seconds 60 \
      --num-envs 256 --record-trials 4 --output "outputs/replay/${policy}_v${speed/./}"
  done
done
```

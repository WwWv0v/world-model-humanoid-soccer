from __future__ import annotations

import json
from pathlib import Path

from .common import ROOT, write_json


def compare(output):
    output = Path(output).resolve()
    reference = json.loads((ROOT / "configs/soccer_author_reference.json").read_text())
    results = {}
    for name in ("original", "ppo", "world_model"):
        path = output / ("eval_" + name) / "result.json"
        if path.is_file():
            results[name] = json.loads(path.read_text())
    if not results:
        raise RuntimeError("No completed evaluations in " + str(output))
    # Refuse comparisons with mismatched test distributions or trial budgets.
    evaluation_keys = ("evaluation_seed", "evaluation_envs", "trials_per_speed", "speeds_m_s",
                       "robot_xy", "robot_yaw_rad", "ball_xy", "rolling_direction_xy", "episode_seconds",
                       "kick_horizontal_impulse_ns", "kick_foot_distance_m")
    first = next(iter(results.values()))["configuration"]
    for name, result in results.items():
        if result["status"] != "complete":
            raise ValueError("Incomplete evaluation: " + name)
        if any(result["configuration"][key] != first[key] for key in evaluation_keys):
            raise ValueError("Mismatched evaluation protocol: " + name)
    timing = {}
    for name in ("ppo", "world_model"):
        path = output / name / "result.json"
        if path.is_file():
            timing[name] = json.loads(path.read_text())
    deltas = []
    if "ppo" in results and "world_model" in results:
        a, b = results["ppo"]["summary"], results["world_model"]["summary"]
        for original, candidate in zip(a, b):
            deltas.append({"speed_m_s": original["speed_m_s"],
                           "goal_rate_difference": candidate["goal_rate"]-original["goal_rate"],
                           "fall_rate_difference": candidate["fall_rate"]-original["fall_rate"]})
    curves = {}
    for name in ("ppo", "world_model"):
        curves[name] = [json.loads(p.read_text()) for p in sorted((output / ("eval_"+name)).glob("model_*/result.json"))]
    matched_samples = []
    if curves["ppo"] and curves["world_model"]:
        by_samples = {p["checkpoint_training"]["physical_transitions"]: p for p in curves["ppo"]}
        for point in curves["world_model"]:
            samples = point["checkpoint_training"]["physical_transitions"]
            if samples in by_samples:
                matched_samples.append({"physical_transitions": samples,
                                        "ppo": by_samples[samples], "world_model": point})
    stage_times_path = output / "stage_times.json"
    stage_times = json.loads(stage_times_path.read_text()) if stage_times_path.exists() else {}
    result = {"evaluations": results, "training": timing, "differences": deltas, "learning_checkpoints": curves,
              "matched_sample_budgets": matched_samples, "process_elapsed_seconds": stage_times,
              "author_reference": reference,
              "author_comparison": "reference_only: local evaluator differs in documented conditions",
              "efficiency_conclusion": "not_established: inspect learning checkpoints at matched time/sample budgets; one seed is exploratory"}
    write_json(output / "comparison.json", result)
    lines = ["# T1 小规模滚动球对照", "", "作者数据为外部参考；本地原版、PPO、世界模型组才是相同条件对照。", "",
             "| 策略 | 球速 m/s | 试验数 | 进球率（95%区间） | 踢球率 | 踢球时间 s | 跌倒率 |",
             "|---|---:|---:|---|---:|---:|---:|"]
    for name, evaluation in results.items():
        for row in evaluation["summary"]:
            lo, hi = row["goal_ci95"]
            kick_time = "—" if row["mean_kick_time_s"] is None else "{:.3f}".format(row["mean_kick_time_s"])
            lines.append("| {} | {} | {} | {:.1%} [{:.1%}, {:.1%}] | {:.1%} | {} | {:.1%} |".format(
                name, row["speed_m_s"], row["trials"], row["goal_rate"], lo, hi,
                row["kick_rate"], kick_time, row["fall_rate"]))
    lines += ["", "作者图7C外部参考（每档8192次；评估细节不完全相同，不能作为严格同条件差值）：", "",
              "| 球速 m/s | 进球率 | 踢球率 | 踢球时间 s |", "|---|---:|---:|---:|"]
    for row in reference["summary"]:
        if row["speed_m_s"] in first["speeds_m_s"]:
            lines.append("| {} | {:.2%} | {:.2%} | {:.3f} |".format(row["speed_m_s"], row["goal_rate"],
                         row["kick_rate"], row["mean_kick_time_s"]))
    lines += ["", "| 训练组 | 更新数 | 物理仿真采样 | 训练循环及初始化 s | 含进程启动总耗时 s | 模型梯度接受次数 |",
              "|---|---:|---:|---:|---:|---:|"]
    for name, row in timing.items():
        process_time = "—" if name not in stage_times else "{:.1f}".format(stage_times[name])
        lines.append("| {} | {} | {} | {:.1f} | {} | {} |".format(name, row["updates"], row["physical_transitions"],
                     row["elapsed_seconds"], process_time, row["auxiliary_updates"]))
        if name == "world_model" and row["auxiliary_updates"] == 0:
            lines += ["", "**世界模型组未通过辅助更新门槛，没有实际使用模型梯度；本轮不能用于评价模型梯度的收益。**", ""]
    lines += ["", "各检查点评估（训练时间包括世界模型；评估不计入训练曲线）：", "",
              "| 组别 | 更新 | 累计训练 s | 物理采样 | 球速 m/s | 进球率 |", "|---|---:|---:|---:|---:|---:|"]
    for name, points in curves.items():
        for point in points:
            metadata = point.get("checkpoint_training")
            if metadata is None:
                continue
            for row in point["summary"]:
                lines.append("| {} | {} | {:.1f} | {} | {} | {:.1%} |".format(name, metadata["iteration"],
                    metadata["elapsed_seconds"], metadata["physical_transitions"], row["speed_m_s"], row["goal_rate"]))
    lines += ["", "时间包括该组环境/网络初始化、世界模型预热和更新、PPO与检查点写入；评估单独执行。",
              "踢球时间只统计踢到球的试验，必须结合踢球率和进球率阅读。",
              "本轮采用作者预训练权重，衡量的是微调效果；单种子、少样本不能证明从零训练更快。",
              "完整曲线来自每组 train_log.jsonl 和 model_XXXXXX.pth 的固定评估；最终一个点不能替代等预算曲线。"]
    (output / "comparison.md").write_text("\n".join(lines) + "\n")
    return result

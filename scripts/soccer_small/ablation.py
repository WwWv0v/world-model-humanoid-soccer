"""Sequential, durable on/off auxiliary comparison from one immutable checkpoint."""
from __future__ import annotations

import argparse
import copy
import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

from .common import ROOT, load_config, sha256, write_json


def comparison(output):
    results = {arm: json.loads((output / arm / "continuation_result.json").read_text())
               for arm in ("aux_on", "aux_off")}
    warmups = {arm: json.loads((output / arm / "warmup.json").read_text()) for arm in results}
    on_result, off_result = results["aux_on"], results["aux_off"]
    for key in ("additional_updates", "source_iteration", "physical_training_transitions",
                "final_evaluation_seed", "final_trials_per_speed"):
        if on_result[key] != off_result[key]:
            raise RuntimeError("Unmatched comparison field: " + key)
    if off_result["auxiliary_updates_this_run"] != 0:
        raise RuntimeError("Disabled arm performed an auxiliary update")
    rows = []
    for on, off in zip(results["aux_on"]["final_summary"], results["aux_off"]["final_summary"]):
        if on["speed_m_s"] != off["speed_m_s"]:
            raise RuntimeError("Unmatched evaluation speeds")
        rows.append({"speed_m_s": on["speed_m_s"], "aux_on_goal_rate": on["goal_rate"],
                     "aux_off_goal_rate": off["goal_rate"],
                     "off_minus_on_percentage_points": 100*(off["goal_rate"]-on["goal_rate"]),
                     "aux_on_ci95": on["goal_ci95"], "aux_off_ci95": off["goal_ci95"]})
    report = {"status": "complete", "arms": results, "goal_rate_comparison": rows,
              "paired_warmup_equal": warmups["aux_off"].get("paired_warmup_equal"),
              "training_time_ratio_off_over_on": results["aux_off"]["training_seconds"] / results["aux_on"]["training_seconds"],
              "limitations": ["One paired construction seed, sequential arms on the same GPU.",
                              "Native simulator state and old AMP replay unavailable; common no-learning warmup used.",
                              "Independent final evaluation is separate from the fixed monitoring seed.",
                              "A short continuation comparison does not establish from-scratch speedup."]}
    write_json(output / "comparison.json", report)
    lines = ["# 第8800轮起点：世界模型辅助更新开关对照", "",
             "两组保留世界模型拟合，仅切换对actor/encoder的辅助更新。", "",
             "| 球速 m/s | 开启进球率 | 关闭进球率 | 关闭−开启（百分点） |",
             "|---|---:|---:|---:|"]
    for row in rows:
        lines.append("| {speed_m_s:g} | {on:.2f}% | {off:.2f}% | {delta:+.2f} |".format(
            **row, on=row["aux_on_goal_rate"]*100, off=row["aux_off_goal_rate"]*100,
            delta=row["off_minus_on_percentage_points"]))
    lines += ["", "| 组别 | 额外轮数 | 纯训练秒 | 包含启动/预热/评估的总秒 | 辅助更新次数 |", "|---|---:|---:|---:|---:|"]
    for arm, data in results.items():
        lines.append("| {} | {} | {:.2f} | {:.2f} | {} |".format(arm, data["additional_updates"], data["training_seconds"],
                     data.get("command_wall_seconds", data["wall_seconds_including_startup_and_evaluation"]), data["auxiliary_updates_this_run"]))
    lines += ["", "最终结果使用两组相同的独立评估种子，各档{}次；过程评估使用原固定种子，各档256次。".format(on_result["final_trials_per_speed"]),
              "一个训练种子的短对照，不能替代多训练种子的因果验证或从头训练效率结论。", ""]
    (output / "comparison.md").write_text("\n".join(lines))
    with (output / "goal_rate_comparison.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=600)
    parser.add_argument("--save-interval", type=int, default=200)
    parser.add_argument("--warmup-steps", type=int, default=256)
    parser.add_argument("--final-trials", type=int, default=1024)
    parser.add_argument("--prepared-warmup", type=Path)
    args = parser.parse_args()
    from .cli import guard_gpu
    from .benchmark import require_alignment
    guard_gpu()
    base = load_config(args.config.resolve())
    require_alignment(base)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    checkpoint = args.checkpoint.resolve()
    source_hash = sha256(checkpoint)
    settings = {"checkpoint": str(checkpoint), "checkpoint_sha256": source_hash,
                "source_iteration": 8800, "warmup_control_steps": args.warmup_steps,
                "final_trials_per_speed": args.final_trials,
                "shared_warmup_checkpoint": str(output / "common_warmup.pth")}
    configs = {}
    for arm in ("aux_on", "aux_off"):
        config = copy.deepcopy(base)
        config.pop("author_benchmark", None)
        config.update(updates=args.updates, save_interval=args.save_interval,
                      max_training_seconds=86400., purpose="matched_auxiliary_ablation",
                      continuation=copy.deepcopy(settings))
        config["world_model"]["auxiliary_enabled"] = arm == "aux_on"
        # Keep model fitting draws independent of the treatment's RNG use.
        config["world_model"]["isolate_auxiliary_sampling"] = True
        if arm == "aux_off":
            config["continuation"]["paired_warmup_reference"] = str(output / "aux_on/warmup.json")
        configs[arm] = config
        write_json(output / (arm + "_config.json"), config)
    normalized = []
    for config in configs.values():
        shared = copy.deepcopy(config)
        shared["world_model"].pop("auxiliary_enabled")
        shared["continuation"].pop("paired_warmup_reference", None)
        normalized.append(shared)
    if normalized[0] != normalized[1]:
        raise RuntimeError("Ablation arms differ beyond the declared treatment")
    code_hashes = {}
    for name in ("ablation.py", "continuation.py", "runtime.py", "world_model.py", "hooks.py", "monitor.py"):
        source = ROOT / "scripts/soccer_small" / name
        code_hashes[name] = sha256(source)
        destination = output / "implementation" / name
        destination.parent.mkdir(exist_ok=True)
        shutil.copyfile(str(source), str(destination))
    write_json(output / "pair_manifest.json", {
        "source_checkpoint": settings, "source_config": base, "order": ["aux_on", "aux_off"],
        "only_treatment": "world_model.auxiliary_enabled; both groups collect and fit the world model",
        "arm_configuration_equality_verified": True, "implementation_sha256": code_hashes,
        "restored": ["policy_and_critics", "discriminator", "Adam", "RMSprop", "AMP_normalizer",
                     "world_model_and_optimizer", "world_model_replay_holdout_starts_rng", "torch_cpu_cuda_rng"],
        "fresh_common": ["native_simulator", "AMP_policy_replay", "python_numpy_rng"],
        "training_updates_per_arm": args.updates, "num_envs": base["num_envs"],
        "physical_training_transitions_per_arm": args.updates * base["num_envs"] * 24,
        "warmup_control_steps": args.warmup_steps, "final_trials_per_speed": args.final_trials,
        "monitoring_evaluation_seed": base["evaluation_seed"],
        "independent_evaluation_seed": base["evaluation_seed"] + 1000000})
    started = time.perf_counter()
    try:
        if args.prepared_warmup:
            shutil.copyfile(str(args.prepared_warmup.resolve()), str(output / "common_warmup.pth"))
            write_json(output / "reused_preparation.json", {"source": str(args.prepared_warmup.resolve()),
                                                          "sha256": sha256(args.prepared_warmup)})
        else:
            preparation = copy.deepcopy(configs["aux_on"])
            preparation["continuation"]["prepare_only"] = True
            write_json(output / "preparation_config.json", preparation)
            write_json(output / "pair_status.json", {"status": "preparing_common_warmup"})
            with (output / "preparation.log").open("w") as log:
                code = subprocess.call([str(ROOT / "soccer-4070"), "train", "--group", "world_model", "--device", "cuda:0",
                                        "--config", str(output / "preparation_config.json"),
                                        "--output", str(output / "preparation")], cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT)
            if code:
                raise RuntimeError("Common warmup preparation failed; see preparation.log")
        cache_hash = sha256(output / "common_warmup.pth")
        for arm in configs:
            configs[arm]["continuation"]["shared_warmup_sha256"] = cache_hash
            write_json(output / (arm + "_config.json"), configs[arm])
        for arm in ("aux_on", "aux_off"):
            write_json(output / "pair_status.json", {"status": "running", "arm": arm, "requested_updates": args.updates})
            command = [str(ROOT / "soccer-4070"), "train", "--group", "world_model", "--device", "cuda:0",
                       "--config", str(output / (arm + "_config.json")), "--output", str(output / arm)]
            command_started = time.perf_counter()
            with (output / (arm + ".log")).open("w") as stream:
                worker = subprocess.Popen(command, cwd=str(ROOT), stdout=stream, stderr=subprocess.STDOUT)
                write_json(output / (arm + "_pid.json"), {"pid": worker.pid})
                monitor = None
                while worker.poll() is None:
                    if monitor is None and (output / arm / "training_diagnostics.json").exists():
                        monitor_log = (output / (arm + "_monitor.log")).open("w")
                        monitor = subprocess.Popen([sys.executable, "-m", "scripts.soccer_small.monitor",
                                                    "--run", str(output / arm)], cwd=str(ROOT),
                                                   stdout=monitor_log, stderr=subprocess.STDOUT)
                        monitor_log.close()
                    time.sleep(1.)
                code = worker.wait()
            if code:
                raise RuntimeError("{} failed with exit {}; see {}.log".format(arm, code, arm))
            path = output / arm / "continuation_result.json"
            continuation_result = json.loads(path.read_text())
            continuation_result["command_wall_seconds"] = time.perf_counter() - command_started
            write_json(path, continuation_result)
            result = json.loads((output / arm / "result.json").read_text())
            if result["updates"] != args.updates:
                raise RuntimeError("Arm ended before the declared update count")
            if sha256(checkpoint) != source_hash:
                raise RuntimeError("Source checkpoint changed during comparison")
        report = comparison(output)
        write_json(output / "pair_status.json", {"status": "complete", "wall_seconds": time.perf_counter()-started,
                                                "comparison": str(output / "comparison.json")})
        print(json.dumps(report, indent=2), flush=True)
    except BaseException as error:
        write_json(output / "pair_status.json", {"status": "failed", "error": str(error)})
        raise


if __name__ == "__main__":
    main()

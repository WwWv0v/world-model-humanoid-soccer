"""Fresh, sequential, matched-seed evaluation of the requested three models."""
from __future__ import annotations

import argparse
import csv
import fcntl
import itertools
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from .common import ROOT, sha256, write_json


def paired_statistics(a, b, evaluation_envs, seed=20261029):
    """Bootstrap persistent environment slots, retaining paired outcomes.

    Each slot shares physical randomization across the 32 batches and speeds.
    Resampling individual trials would miss that clustering.
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] % evaluation_envs:
        raise ValueError("Paired outcomes must share a complete batched trial layout")
    delta = a-b
    blocks = delta.reshape(len(a), -1, evaluation_envs).mean(axis=1)
    rng = np.random.default_rng(seed)
    samples = rng.integers(0, evaluation_envs, size=(10000, evaluation_envs))
    overall = blocks.mean(axis=0)[samples].mean(axis=1)
    return {"mean_goal_difference": float(delta.mean()),
            "ci95": np.quantile(overall, [.025,.975]).tolist(),
            "per_speed_difference": delta.mean(axis=1).tolist(),
            "per_speed_ci95": [np.quantile(v[samples].mean(axis=1), [.025,.975]).tolist() for v in blocks],
            "a_only_goals": int(((a == 1) & (b == 0)).sum()),
            "b_only_goals": int(((a == 0) & (b == 1)).sum()),
            "method": "paired bootstrap over persistent environment slots; 10000 resamples",
            "clusters": evaluation_envs}


def gpu_identity():
    return subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,name,driver_version",
        "--format=csv,noheader"], check=True, capture_output=True, text=True).stdout.strip()


def build_report(plan, output):
    config = plan["evaluation_config"]
    trials_per_speed = config["trials_per_speed"]
    speeds = config["speeds_m_s"]
    scores, outcomes = {}, {}
    for model in plan["models"]:
        key = model["id"]
        base = output / "evaluations" / key
        result = json.loads((base / "result.json").read_text())
        if result["checkpoint_sha256"] != model["sha256"]:
            raise RuntimeError("Evaluated checkpoint hash mismatch for " + key)
        rows = {v["speed_m_s"]: v for v in result["summary"]}
        arrays = []
        for index, speed in enumerate(speeds):
            trials = json.loads((base / ("speed_"+str(speed)) / "trials.json").read_text())
            by_id = {x["trial_id"]: x for x in trials}
            expected = ["{}:{}".format(index, i) for i in range(trials_per_speed)]
            if set(by_id) != set(expected) or len(trials) != trials_per_speed:
                raise RuntimeError("Mismatched or duplicated trial IDs: " + key)
            goals = [bool(by_id[i]["goal"]) for i in expected]
            if sum(goals) != rows[speed]["goal_count"]:
                raise RuntimeError("Summary and raw outcomes disagree: " + key)
            arrays.append(goals)
        outcomes[key] = np.asarray(arrays, dtype=float)
        summary = [rows[s] for s in speeds]
        scores[key] = {"label": model["label"], "checkpoint": model["checkpoint"], "sha256": model["sha256"],
            "global_update": model.get("global_update"), "summary": summary,
            "mean_goal_rate": float(outcomes[key].mean()),
            "mean_fall_rate": float(np.mean([v["fall_rate"] for v in summary])),
            "mean_kick_time_s": float(np.mean([v["mean_kick_time_s"] for v in summary]))}
    rank = sorted(scores, key=lambda k: (-scores[k]["mean_goal_rate"], scores[k]["mean_fall_rate"], scores[k]["mean_kick_time_s"]))
    best_ours = next(k for k in rank if k.startswith("ours_"))
    comparisons = []
    for a,b in itertools.combinations(rank,2):
        comparisons.append({"a":a,"b":b, **paired_statistics(outcomes[a],outcomes[b],config["evaluation_envs"])})
    return {"status":"complete", "scope":"same-GPU, same-script, matched-seed direct checkpoint comparison",
        "selection_rule":plan["selection_rule"], "configuration":config, "gpu":plan["gpu"],
        "protocol_sha256":plan["protocol_sha256"], "code_sha256":plan["code_sha256"],
        "fresh_evaluation_all_models":True, "cached_final_results_reused":False,
        "trials_per_model":trials_per_speed*len(speeds), "total_trials":trials_per_speed*len(speeds)*len(scores),
        "scores":scores,"ranking":rank,"best_point_estimate":rank[0],"best_ours":best_ours,
        "paired_comparisons":comparisons,
        "interpretation":"Ranks describe the declared rolling-ball protocol. An interval containing zero does not establish a clear difference. They do not prove general soccer or multi-agent superiority."}


def run(plan, output):
    from .benchmark import evaluate_checkpoint, protocol_identity
    from .cli import guard_gpu
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "plan.json", plan)
    status = {"output":str(output),"selection_rule":plan["selection_rule"],"completed_models":[]}
    def state(phase, **kwargs):
        status.update(status=phase,**kwargs)
        write_json(output/"status.json",status)
        print(json.dumps(status),flush=True)
    try:
        state("waiting_for_authorized_extension_and_its_final_evaluation")
        while True:
            queue = json.loads(Path(plan["wait_for_queue"]).read_text())
            if queue["status"] in ("complete","not_needed_author_targets_already_confirmed"):
                break
            if queue["status"] == "failed":
                raise RuntimeError("The existing training extension failed; no overlapping evaluation launched")
            time.sleep(5)
        state("waiting_for_exclusive_gpu")
        while True:
            apps = subprocess.run(["nvidia-smi","--query-compute-apps=pid","--format=csv,noheader"],
                                  capture_output=True,text=True,check=True).stdout.strip()
            if not apps:
                break
            time.sleep(5)
        def verify():
            if gpu_identity() != plan["gpu"]:
                raise RuntimeError("GPU or driver identity changed")
            if protocol_identity(plan["evaluation_config"]) != plan["protocol_sha256"]:
                raise RuntimeError("Evaluation protocol changed")
            for relative,digest in plan["code_sha256"].items():
                if sha256(ROOT/relative) != digest:
                    raise RuntimeError("Frozen evaluation code changed: " + relative)
        verify()
        for model in plan["models"]:
            verify()
            guard_gpu()
            checkpoint = Path(model["checkpoint"])
            if sha256(checkpoint) != model["sha256"]:
                raise RuntimeError("Source checkpoint changed: " + model["id"])
            state("evaluating",active_model=model["id"])
            started=time.perf_counter()
            evaluate_checkpoint(plan["evaluation_config"],checkpoint,output/"evaluations"/model["id"],"cuda:0")
            status["completed_models"].append({"id":model["id"],"wall_seconds":time.perf_counter()-started})
        report=build_report(plan,output)
        write_json(output/"comparison.json",report)
        with (output/"comparison.csv").open("w",newline="") as stream:
            writer=csv.writer(stream);writer.writerow(["model","speed_m_s","trials","goal_rate","fall_rate","kick_rate","mean_kick_time_s"])
            for key,score in report["scores"].items():
                for row in score["summary"]:
                    writer.writerow([key]+[row[k] for k in ["speed_m_s","trials","goal_rate","fall_rate","kick_rate","mean_kick_time_s"]])
        text=["# 同GPU配对评估","","三档各8192次；按三档平均进球率排序。","",
              "| 模型 | 0 m/s | 0.3 m/s | 0.5 m/s | 三档平均 |","|---|---:|---:|---:|---:|"]
        for key in report["ranking"]:
            s=report["scores"][key];text.append("| {} | {} | {:.2f}% |".format(s["label"]," | ".join("{:.2f}%".format(v["goal_rate"]*100) for v in s["summary"]),s["mean_goal_rate"]*100))
        text += ["","用于可视化的自训候选："+report["best_ours"],"","配对置信区间（百分点，按256个持久物理环境分组bootstrap）："]
        for pair in report["paired_comparisons"]:
            text.append("- {} − {}：{:+.2f}，95%区间[{:+.2f}, {:+.2f}]。".format(pair["a"],pair["b"],pair["mean_goal_difference"]*100,*[v*100 for v in pair["ci95"]]))
        text += ["","区间包含0时，不认定已有明确胜负。此结果限于当前滚动球协议，不代表完整足球对抗能力。"]
        (output/"comparison.md").write_text("\n".join(text)+"\n")
        best=next(m for m in plan["models"] if m["id"]==report["best_ours"])
        author=next(m for m in plan["models"] if m["id"]=="author")
        state("recording_gpu_visualization",best_ours=best["id"])
        visual=output/"visualization";visual.mkdir()
        for who,model in [("author",author),("ours",best)]:
            for speed,tag in [(0.,"0"),(.3,"03"),(.5,"05")]:
                destination=visual/(who+"_v"+tag)
                command=[sys.executable,"-m","scripts.soccer_small.cli","record","--config",str(output/"plan_evaluation_config.json"),
                    "--checkpoint",model["checkpoint"],"--output",str(destination),"--device","cuda:0","--speed",str(speed),
                    "--seconds","12","--num-envs","256","--record-trials","4"]
                write_json(output/"plan_evaluation_config.json",plan["evaluation_config"])
                with (visual/(who+"_v"+tag+".log")).open("w") as log:
                    completed=subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
                if completed.returncode:
                    raise RuntimeError("GPU visualization recording failed: "+str(destination))
        pairs=[]
        for speed,tag in [(0.,"0"),(.3,"03"),(.5,"05")]:
            a,b=[json.loads((visual/(who+"_v"+tag)/"result.json").read_text()) for who in ("author","ours")]
            matched={"speed_m_s":speed,"same_initial_state_and_observations":a["initial_state_observation_sha256"]==b["initial_state_observation_sha256"],
                     "same_physical_parameters":a["physics_tensors_sha256"]==b["physics_tensors_sha256"]}
            if not all(matched[k] for k in ["same_initial_state_and_observations","same_physical_parameters"]):
                raise RuntimeError("GPU visualizations have different initial conditions")
            pairs.append(matched)
        write_json(visual/"paired_conditions.json",{"passed":True,"pairs":pairs})
        write_json(visual/"best_selection.json",{"source_comparison":str(output/"comparison.json"),"best_ours":best,
            "selection_rule":plan["selection_rule"],"scores":report["scores"]})
        state("complete",best_ours=best["id"],comparison=str(output/"comparison.json"),visualization=str(visual))
    except BaseException as error:
        state("failed",error=str(error))
        raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    with args.output.with_suffix(".lock").open("w") as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(json.loads(args.plan.read_text()),args.output.resolve())


if __name__=="__main__":
    main()

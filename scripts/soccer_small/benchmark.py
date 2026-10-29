"""Author-reference validation and elapsed-time monitoring for scratch runs."""
from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .common import ROOT, UPSTREAM, sha256, write_json
from .memory import evaluation_memory

RECONSTRUCTION = "published_conditions_reconstruction"
RECONSTRUCTION_ASSUMPTIONS = [
    "Default joint/head pose, zero initial robot velocity and no separate settling period.",
    "Published training physical-parameter ranges retained; exact evaluation distribution is unknown.",
    "Frictionless rolling sphere initialized with matching spin approximates constant pre-contact speed.",
    "Kick proxy: horizontal impulse >=0.005 Ns and foot distance <=0.3 m; author detector is unavailable.",
    "Local evaluation seeds and 256-environment batches; final evaluation uses 8192 trials per speed.",
]


def public_condition_checks(config):
    return {"robot_at_field_center": config.get("robot_xy") == [0., 0.],
            "ball_three_m_forward_one_point_five_right": config.get("ball_xy") == [3., -1.5],
            "lateral_ball_direction": config.get("rolling_direction_xy") == [0., 1.],
            "selected_published_speeds": config.get("speeds_m_s") == [0., .3, .5],
            "precontact_free_rolling": config.get("rolling_velocity_control") == "free_motion",
            "physical_parameter_assumption_recorded": config.get("evaluation_physics") == "published_randomization"}


def freeze_public_protocol(config, empirical_path):
    """Record an explicit reconstruction, preserving the failed replication audit."""
    from .assets import verify_assets
    empirical_path = Path(empirical_path).resolve()
    empirical = json.loads(empirical_path.read_text())
    identity = protocol_identity(config)
    if empirical.get("protocol_sha256") != identity:
        raise RuntimeError("Evaluation protocol changed since the author-checkpoint measurement")
    checks = public_condition_checks(config)
    if not all(checks.values()):
        raise ValueError("Public-condition configuration is incomplete")
    return {"comparison_scope": RECONSTRUCTION, "status": "public_conditions_frozen",
            "passed": empirical["passed"], "empirical_author_reference_reproduced": empirical["passed"],
            "full_author_evaluator_available": False, "protocol_sha256": identity,
            "public_condition_checks": checks, "assumptions": RECONSTRUCTION_ASSUMPTIONS,
            "assets": verify_assets(), "configuration": config,
            "empirical_report": str(empirical_path), "empirical_report_sha256": sha256(empirical_path),
            "author_checkpoint_measurements": empirical["rows"],
            "interpretation": "Author numbers are external targets; reaching them does not prove strict reproduction or hardware-normalized speedup."}


def comparison_context(config):
    settings = config.get("author_benchmark", {})
    if not settings:
        return {"comparison_scope": config.get("purpose", "local_experiment")}
    scope = settings.get("comparison_scope", "strict_empirical_replication")
    result = {"comparison_scope": scope}
    if scope == RECONSTRUCTION:
        path = Path(settings["alignment_report"])
        report = json.loads((path if path.is_absolute() else ROOT / path).read_text())
        result.update(empirical_author_reference_reproduced=report["empirical_author_reference_reproduced"],
                      author_metrics_are_external_targets=True)
    return result


def protocol_identity(config):
    import hashlib
    keys = ("evaluation_seed", "evaluation_envs", "trials_per_speed", "speeds_m_s",
            "robot_xy", "robot_yaw_rad", "ball_xy", "rolling_direction_xy", "episode_seconds",
            "kick_horizontal_impulse_ns", "kick_foot_distance_m", "rolling_velocity_control", "evaluation_physics")
    tree = ast.parse((ROOT / "scripts/soccer_small/runtime.py").read_text())
    evaluator = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "evaluate")
    payload = {"configuration": {key: config.get(key) for key in keys},
               "evaluator": ast.dump(evaluator),
               "environment_sha256": sha256(ROOT / "scripts/soccer_small/environment.py"),
               "upstream_config_sha256": sha256(UPSTREAM / "envs/T1.yaml"),
               "reference_sha256": sha256(ROOT / "configs/soccer_author_reference.json"),
               "upstream_t1_sha256": sha256(UPSTREAM / "envs/t1.py")}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def author_rows(config):
    reference = json.loads((ROOT / "configs/soccer_author_reference.json").read_text())
    rows = [row for row in reference["summary"] if row["speed_m_s"] in config["speeds_m_s"]]
    if len(rows) != len(config["speeds_m_s"]):
        raise ValueError("No author reference for at least one requested speed")
    return rows


def alignment_report(config, evaluations):
    """Predeclared replication margins, symmetric for better/worse results."""
    observed = {row["speed_m_s"]: row for evaluation in evaluations for row in evaluation["summary"]}
    rows = []
    for author in author_rows(config):
        speed = author["speed_m_s"]
        local = observed[speed]
        time_ratio = local["mean_kick_time_s"] / author["mean_kick_time_s"] if local["mean_kick_time_s"] is not None else None
        checks = {"goal_within_5_percentage_points": abs(local["goal_rate"] - author["goal_rate"]) <= .05,
                  "kick_within_2_percentage_points": abs(local["kick_rate"] - author["kick_rate"]) <= .02,
                  "kick_time_within_15_percent": time_ratio is not None and abs(time_ratio - 1) <= .15}
        rows.append({"speed_m_s": speed, "author": author, "local": local, "checks": checks,
                     "passed": all(checks.values())})
    return {"passed": all(row["passed"] for row in rows), "protocol_sha256": protocol_identity(config),
            "status": "empirical_replication_passed" if all(row["passed"] for row in rows) else "not_reproduced",
            "full_author_evaluator_available": False,
            "margins": {"goal_absolute": .05, "kick_absolute": .02, "kick_time_relative": .15},
            "rows": rows, "configuration": config,
            "remaining_unknowns": ["exact evaluation physical-parameter distribution and initial joint/head pose",
                                   "author implementation of constant ball speed and kick-event detection",
                                   "evaluation random seeds and initialization/settling procedure"]}


def require_alignment(config):
    settings = config.get("author_benchmark")
    if not settings:
        return
    path = Path(settings["alignment_report"])
    if not path.is_absolute():
        path = ROOT / path
    report = json.loads(path.read_text())
    scope = settings.get("comparison_scope", "strict_empirical_replication")
    if scope == RECONSTRUCTION:
        checks = public_condition_checks(config)
        if (report.get("comparison_scope") != scope or report.get("public_condition_checks") != checks
                or not all(checks.values()) or report.get("assumptions") != RECONSTRUCTION_ASSUMPTIONS):
            raise RuntimeError("Reconstruction requires frozen public conditions and explicit assumptions")
        empirical = Path(report["empirical_report"])
        if sha256(empirical) != report["empirical_report_sha256"]:
            raise RuntimeError("Author-checkpoint empirical report changed after protocol freezing")
    elif scope == "strict_empirical_replication":
        if not report.get("passed"):
            raise RuntimeError("Author-reference evaluation has not been reproduced; scratch benchmark is gated: " + str(path))
    else:
        raise ValueError("Unknown comparison_scope: " + scope)
    if report["protocol_sha256"] != protocol_identity(config):
        raise RuntimeError("Evaluation protocol changed after reference validation; rerun reference-audit")


def evaluate_checkpoint(config, checkpoint, output, device, parent_training_pid=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    config_path = output / "evaluation_config.json"
    write_json(config_path, config)
    evaluations = []
    for speed in config["speeds_m_s"]:
        destination = output / ("speed_" + str(speed))
        command = [sys.executable, "-m", "scripts.soccer_small.cli", "eval", "--config", str(config_path),
                   "--device", device, "--checkpoint", str(checkpoint), "--speed", str(speed), "--output", str(destination)]
        if parent_training_pid is not None:
            command += ["--parent-training-pid", str(parent_training_pid)]
        with (output / ("speed_"+str(speed)+".log")).open("w") as stream:
            completed = subprocess.run(command, cwd=str(ROOT), stdout=stream, stderr=subprocess.STDOUT)
        if completed.returncode:
            raise RuntimeError("Evaluation worker failed: " + str(destination))
        evaluations.append(json.loads((destination / "result.json").read_text()))
    merged = dict(evaluations[0])
    merged["summary"] = [row for evaluation in evaluations for row in evaluation["summary"]]
    merged["evaluated_speeds_m_s"] = config["speeds_m_s"]
    merged["isolated_process_per_speed"] = True
    write_json(output / "result.json", merged)
    return merged


def run_reference_audit(config, output, device):
    result = evaluate_checkpoint(config, UPSTREAM / "logs/model.pth", output, device)
    report = alignment_report(config, [result])
    write_json(Path(output) / "report.json", report)
    return report


def target_status(config, evaluation):
    observed = {row["speed_m_s"]: row for row in evaluation["summary"]}
    checks = []
    for author in author_rows(config):
        local = observed[author["speed_m_s"]]
        checks.append({"speed_m_s": author["speed_m_s"],
                       "goal": local["goal_rate"] >= author["goal_rate"],
                       "kick": local["kick_rate"] >= author["kick_rate"],
                       "kick_time": local["mean_kick_time_s"] is not None and local["mean_kick_time_s"] <= author["mean_kick_time_s"]})
    return {"all_metrics_reached": all(all(row[k] for k in ("goal", "kick", "kick_time")) for row in checks),
            "goal_rates_reached": all(row["goal"] for row in checks), "checks": checks}


class AuthorMonitor:
    def __init__(self, experiment):
        self.experiment = experiment
        self.points = []
        self.consecutive = 0
        self.confirmed = False
        self.settings = experiment.config["author_benchmark"]

    def after_checkpoint(self, path, iteration):
        e = self.experiment
        training_seconds = e.training_elapsed()
        started = time.perf_counter()
        try:
            with evaluation_memory(e.runner, self.settings.get("release_training_buffers_for_evaluation", False),
                                   self.settings.get("verify_memory_roundtrip", False),
                                   offload_amp_replay=self.settings.get("offload_amp_replay", True)) as memory:
                evaluation = evaluate_checkpoint(e.config, path, e.output / "evaluations" / path.stem,
                                                 str(e.runner.device), os.getpid())
        finally:
            e.evaluation_seconds += time.perf_counter() - started
            if "memory" in locals():
                with (e.output / "evaluation_memory.jsonl").open("a") as stream:
                    stream.write(json.dumps({"update": iteration, **memory}) + "\n")
        status = target_status(e.config, evaluation)
        self.consecutive = self.consecutive + 1 if status["all_metrics_reached"] else 0
        self.confirmed = self.consecutive >= self.settings["required_confirmations"]
        point = {"update": iteration, "training_seconds": training_seconds,
                 "wall_seconds": time.perf_counter()-e.started, "physical_transitions": e.steps,
                 "summary": evaluation["summary"], **status, "confirmed": self.confirmed}
        if e.config.get("continuation", {}).get("report_global_steps"):
            point.update(update=e.source_iteration + iteration, additional_update=iteration,
                         cumulative_training_seconds=e.source_training_seconds + training_seconds,
                         cumulative_physical_transitions=e.source_physical_transitions + e.steps)
            from .continuation import write_evaluation_scalars
            write_evaluation_scalars(e.output, evaluation["summary"], point["update"])
        self.points.append(point)
        write_json(e.output / "author_progress.json", {**comparison_context(e.config), "points": self.points, "confirmed": self.confirmed,
                   "first_observed_goal_target": next((p for p in self.points if p["goal_rates_reached"]), None),
                   "first_observed_all_metric_target": next((p for p in self.points if p["all_metrics_reached"]), None),
                   "resolution_updates": e.config["save_interval"], "evaluation_seconds": e.evaluation_seconds})

    def final_evaluation(self, checkpoint):
        e = self.experiment
        config = dict(e.config)
        config["trials_per_speed"] = self.settings["final_trials_per_speed"]
        config["evaluation_seed"] += 1000000
        started = time.perf_counter()
        try:
            with evaluation_memory(e.runner, self.settings.get("release_training_buffers_for_evaluation", False),
                                   self.settings.get("verify_memory_roundtrip", False),
                                   offload_amp_replay=self.settings.get("offload_amp_replay", True)):
                evaluation = evaluate_checkpoint(config, checkpoint, e.output / "final_evaluation", str(e.runner.device), os.getpid())
        finally:
            e.evaluation_seconds += time.perf_counter()-started
        result = {**comparison_context(e.config), "status": "complete", "final_target_status": target_status(config, evaluation),
                  "final_summary": evaluation["summary"], "training_seconds": e.training_elapsed(),
                  "evaluation_seconds": e.evaluation_seconds, "wall_seconds": time.perf_counter()-e.started,
                  "stop_reason": "author_targets_confirmed" if self.confirmed else "budget_exhausted",
                  "initialization": "checkpoint_continuation" if e.config.get("continuation") else "scratch",
                  "author_hardware_time_is_external_reference_only": True}
        if e.config.get("continuation", {}).get("report_global_steps"):
            result.update(global_update=e.source_iteration + e.completed,
                          cumulative_training_seconds=e.source_training_seconds + e.training_elapsed(),
                          cumulative_physical_transitions=e.source_physical_transitions + e.steps,
                          native_simulator_state_restored=False)
            from .continuation import write_evaluation_scalars
            write_evaluation_scalars(e.output, evaluation["summary"], result["global_update"], "independent_final")
        write_json(e.output / "author_benchmark_result.json", result)

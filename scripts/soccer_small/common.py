from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/soccer_small"
UPSTREAM = ROOT / "third_party/soccer_small/code"
SOURCE_COMMIT = "1923d9f4475ab3eea67eb2e00556016df47c5cbf"
ARCHIVE_SHA256 = "1bf05d6df207a1024448e04add19c1714bff93787900a8e73254721dfd96e9d7"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    os.replace(str(temporary), str(path))


def load_config(path=None):
    cfg = json.loads(Path(path or ROOT / "configs/soccer_small.json").read_text())
    if cfg.get("initialization", "published") not in ("published", "scratch"):
        raise ValueError("initialization must be published or scratch")
    if cfg.get("training_scenario", "rolling") not in ("rolling", "author_full"):
        raise ValueError("unknown training_scenario")
    if cfg.get("training_scenario") == "author_full" and cfg.get("initialization") != "scratch":
        raise ValueError("author_full training requires explicit scratch initialization")
    if cfg.get("rolling_velocity_control", "legacy_clamp") not in ("legacy_clamp", "free_motion"):
        raise ValueError("unknown rolling_velocity_control")
    if cfg.get("evaluation_physics", "legacy_nominal") not in ("legacy_nominal", "published_randomization"):
        raise ValueError("unknown evaluation_physics")
    benchmark = cfg.get("author_benchmark")
    if benchmark:
        if benchmark.get("comparison_scope", "strict_empirical_replication") not in (
                "strict_empirical_replication", "published_conditions_reconstruction"):
            raise ValueError("unknown author_benchmark.comparison_scope")
        if cfg.get("initialization") != "scratch" or cfg.get("training_scenario") != "author_full":
            raise ValueError("author_benchmark requires scratch author_full training")
        if benchmark["required_confirmations"] < 2 or benchmark["final_trials_per_speed"] < 8192:
            raise ValueError("author_benchmark requires repeated targets and >=8192 final trials per speed")
    for key in ("num_envs", "updates", "save_interval", "evaluation_envs", "trials_per_speed"):
        if not isinstance(cfg[key], int) or cfg[key] < 1:
            raise ValueError("{} must be a positive integer".format(key))
    if cfg["num_envs"] < 4 or cfg["num_envs"] % 4:
        raise ValueError("num_envs must be a multiple of four for upstream PPO minibatches")
    if not cfg["speeds_m_s"] or any(not math.isfinite(v) or v < 0 for v in cfg["speeds_m_s"]):
        raise ValueError("speeds_m_s must contain finite nonnegative speeds")
    if len(set(cfg["speeds_m_s"])) != len(cfg["speeds_m_s"]):
        raise ValueError("duplicate speeds")
    if 0.0 not in cfg["speeds_m_s"]:
        raise ValueError("include stationary ball (0 m/s) for the baseline check")
    for key in ("baseline_min_static_goal_rate", "baseline_max_fall_rate"):
        if not math.isfinite(cfg[key]) or not 0 <= cfg[key] <= 1:
            raise ValueError("invalid " + key)
    direction = cfg["rolling_direction_xy"]
    if len(direction) != 2 or abs(sum(v * v for v in direction) - 1) > 1e-6:
        raise ValueError("rolling_direction_xy must be a unit vector")
    if cfg["episode_seconds"] <= 0 or cfg["max_training_seconds"] <= 0:
        raise ValueError("time limits must be positive")
    wm = cfg["world_model"]
    for key in ("hidden", "replay_capacity", "start_capacity", "starts_per_step", "batch_size",
                "updates_per_iteration", "minimum_holdout", "horizon", "policy_batch"):
        if not isinstance(wm[key], int) or wm[key] < 1:
            raise ValueError("world_model.{} must be a positive integer".format(key))
    if wm["warmup_iterations"] < 0 or wm["replay_capacity"] < wm["batch_size"]:
        raise ValueError("invalid world-model warmup/capacity")
    for key in ("learning_rate", "policy_learning_rate", "max_auxiliary_kl"):
        if not math.isfinite(wm[key]) or wm[key] <= 0:
            raise ValueError("invalid world_model.{}".format(key))
    return cfg


def wilson(successes, trials):
    if trials <= 0:
        return None
    p, z = successes / trials, 1.959963984540054
    denominator = 1 + z * z / trials
    center = (p + z * z / (2 * trials)) / denominator
    half = z * math.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials)) / denominator
    return [max(0., center - half), min(1., center + half)]


def summarize_trials(trials):
    result = []
    for speed in sorted(set(t["speed_m_s"] for t in trials)):
        rows = [t for t in trials if t["speed_m_s"] == speed]
        n = len(rows)
        kicks = sum(t["kick"] for t in rows)
        goals = sum(t["goal"] for t in rows)
        falls = sum(t["fall"] for t in rows)
        times = [t["kick_time_s"] for t in rows if t["kick"]]
        if any(t is None or not math.isfinite(t) for t in times):
            raise ValueError("every recorded kick must have a finite time")
        result.append({"speed_m_s": speed, "trials": n, "kick_count": kicks,
                       "kick_rate": kicks / n, "goal_count": goals, "goal_rate": goals / n,
                       "goal_ci95": wilson(goals, n), "kick_ci95": wilson(kicks, n),
                       "fall_rate": falls / n, "timeout_rate": sum(t["timeout"] for t in rows) / n,
                       "mean_kick_time_s": sum(times) / len(times) if times else None,
                       "kick_time_count": len(times),
                       "goal_cross_rate": sum(t["goal_crossed"] for t in rows) / n})
    return result

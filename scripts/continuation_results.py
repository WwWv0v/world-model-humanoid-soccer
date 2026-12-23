"""Recompute the two paired 600-update comparisons and the historical cross-check."""
import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "results/paired_continuation"
SPEEDS = [0.0, 0.3, 0.5]
SLOTS = 256


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def outcomes(start, arm, count, source):
    name = f"{arm}_{start + 600}"
    meta = read(DATA / (name + ".json"))
    require((meta["source"], meta["end"], meta["arm"]) == (start, start + 600, arm), name)
    require(meta["source_sha256"] == source and meta["transitions"] == 58982400
            and meta["updates"] == 600 and meta["max_kl"] <= 0.002, name + " training")
    config = read(REPO / "configs/evaluate_8192.json")
    config["trials_per_speed"] = count
    require(all(config[k] == v for k, v in meta["eval_config"].items()), name + " evaluation")
    with gzip.open(DATA / (name + "_trace.csv.gz"), "rt") as stream:
        log = list(csv.DictReader(stream))
    require([int(r["global_update"]) for r in log] == list(range(start + 1, start + 601))
            and sum(float(r["wm/auxiliary_accepted"]) for r in log) == meta["accepted"],
            name + " trace")

    # Raw files may be ordered by termination time. Match by speed and index.
    x = np.full((3, count, 4), np.nan)
    with gzip.open(DATA / (name + ".csv.gz"), "rt") as stream:
        for row in csv.DictReader(stream):
            i, j = SPEEDS.index(float(row["speed"])), int(row["trial"])
            require(0 <= j < count and int(row["slot"]) == j % SLOTS and np.isnan(x[i, j, 0]),
                    name + " duplicate or invalid trial")
            x[i, j] = [int(row[k]) for k in ("goal", "fall", "kick")] + [float(row["kick_time_s"] or "nan")]
    require(np.isin(x[:, :, :3], [0, 1]).all()
            and np.array_equal(np.isfinite(x[:, :, 3]), x[:, :, 2].astype(bool)), name + " missing rows")
    for i, speed in enumerate(SPEEDS):
        r = meta["rates"][i]
        require(r["speed_m_s"] == speed and r["trials"] == count
                and x[i, :, 0].sum() == r["goal_count"]
                and x[i, :, 1].mean() == r["fall_rate"], name + " totals")
    return meta, x


def compare(goals, draws, alpha=0.05):
    # The same slot is sampled jointly across all batches and speeds.
    slots = goals.reshape(-1, SLOTS).mean(axis=0) * 100
    bounds = np.quantile(slots[draws].mean(axis=1), [alpha / 2, 1 - alpha / 2])
    return dict(extra_goals=int(goals.sum()), delta_pp=round(float(slots.mean()), 6),
                confidence=1 - alpha, interval_pp=bounds.round(6).tolist())


def historical():
    root = REPO / "results/paired_8192/evaluations/ours_19886"
    goals = np.empty((3, 8192))
    for i, speed in enumerate(SPEEDS):
        rows = read(root / f"speed_{speed}/trials.json")
        by_id = {r["trial_id"]: r["goal"] for r in rows}
        require(len(rows) == len(by_id) == 8192, "historical trial count")
        goals[i] = [by_id[f"{i}:{j}"] for j in range(8192)]
    return goals


def summary():
    plan = read(DATA / "plan.json")
    draws = np.random.default_rng(20261222).integers(0, SLOTS, (10000, SLOTS))
    sources = {m["global_update"]: m["sha256"] for m in read(REPO / "artifacts/checkpoints.json")["models"]}
    result = {}
    for start, count in [(17400, 2048), (19886, 8192)]:
        require(sources[start] == plan["source_sha256"][str(start)], "source mismatch")
        base, a = outcomes(start, "on", count, sources[start])
        variant, b = outcomes(start, "D", 8192, sources[start])
        for field in ("learner_sha256", "warmup_sha256"):
            require(base[field] == variant[field], "unmatched " + field)
        b = b[:, :count]  # Prespecified trial IDs, including the shortened first comparison.
        pair = {"paired_trials_per_speed": count}
        for arm, x in [("on", a), ("D", b)]:
            g = x[:, :, 0]
            pair[arm] = dict(goals=g.sum(axis=1).astype(int).tolist(), goal_rate=float(g.mean()),
                             moving_goal_rate=float(g[1:].mean()), fall_rate=float(x[:, :, 1].mean()),
                             kick_rate=float(x[:, :, 2].mean()),
                             mean_kick_seconds=round(float(np.nanmean(x[:, :, 3], axis=1).mean()), 6))
        delta = b[:, :, 0] - a[:, :, 0]
        pair["D_minus_on"] = {"overall": compare(delta, draws, 0.025), "moving": compare(delta[1:], draws)}
        for i, speed in enumerate(SPEEDS):
            pair["D_minus_on"][str(speed)] = compare(delta[i], draws)
        result[str(start)] = pair
        if start == 19886:
            model = read(REPO / "artifacts/checkpoint_20486.json")["models"][0]
            require(model["source_checkpoint_sha256"] == variant["final_sha256"], "release mismatch")
            result["D_20486_minus_historical_19886"] = compare(b[:, :, 0] - historical(), draws)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare with the committed summary")
    args = parser.parse_args()
    data = summary()
    if args.check:
        require(data == read(DATA / "summary.json"), "summary differs from trials")
        print("Verified both starts, 30,720 paired trials and the historical comparison.")
    else:
        print(json.dumps(data, indent=2, allow_nan=False))

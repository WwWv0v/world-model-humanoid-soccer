"""Audit anonymized evaluation rows and recompute matched goal-rate intervals."""

import argparse
import csv
import gzip
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "results/contact_gradient"
ARMS = {
    "switch": {n: ("off", "on") for n in (4000, 8800, 13000, 17400)},
    "contact": {8800: "AD", 13000: "ABCDE"},
    "recheck": {8800: "ADH", 13000: "ADH"},
}
SEEDS = {"switch": 20261029, "contact": 20261216, "recheck": 812041}


def trials():
    # Columns: goal, fall, kick. Pair by episode ID, never by file order.
    data = {
        (study, stage, arm): np.full((3, 1024, 3), -1, dtype=np.int8)
        for study, stages in ARMS.items()
        for stage, arms in stages.items()
        for arm in arms
    }
    with gzip.open(ROOT / "trials.csv.gz", "rt", encoding="ascii") as stream:
        for r in csv.DictReader(stream):
            key = r["experiment"], int(r["stage"]), r["arm"]
            speed = ("0.0", "0.3", "0.5").index(r["speed_m_s"])
            i = int(r["episode"])
            if i not in range(1024) or int(r["slot"]) != i % 256 or (key[0] == "recheck" and speed == 0):
                raise ValueError("Invalid episode, slot or speed")
            values = [int(r[k]) for k in ("goal", "fall", "kick")]
            if data[key][speed, i, 0] != -1 or any(v not in (0, 1) for v in values):
                raise ValueError("Duplicate episode or invalid event")
            data[key][speed, i] = values
    for (study, stage, arm), x in data.items():
        if np.any(x[int(study == "recheck") :] == -1):
            raise ValueError(f"Incomplete {study}/{stage}/{arm}")
    return data


def audit_training(data):
    seen = set()
    common = {}
    for r in json.loads((ROOT / "training.json").read_text()):
        key = "contact", r["stage"], r["variant"]
        if key in seen or r["updates"] != 600 or r["transitions"] != 600 * 4096 * 24:
            raise ValueError("Duplicate arm or incomplete training budget")
        seen.add(key)
        identity = tuple(r[k + "_sha256"] for k in ("source", "warmup", "learner"))
        if common.setdefault(r["stage"], identity) != identity:
            raise ValueError("Unmatched starts")
        if (
            not 0 <= r["max_accepted_kl"] <= 0.002
            or sum(r[k] for k in ("h4", "h8", "h16")) != 32 * r["accepted"]
        ):
            raise ValueError("KL or imagination count mismatch")
        if data[key][:, :, 0].mean(axis=1).tolist() != r["rates"]:
            raise ValueError("Goal counts differ from training records")
    if seen != {k for k in data if k[0] == "contact"}:
        raise ValueError("Missing training record")


def summarize():
    data = trials()
    audit_training(data)
    summary = {"rates": [], "comparisons": []}
    for study, stages in ARMS.items():
        draws = np.random.default_rng(SEEDS[study]).integers(0, 256, (10000, 256))
        for stage, arms in stages.items():
            for arm in arms:
                x = data[study, stage, arm]
                goal = x[:, :, 0]
                summary["rates"].append(
                    dict(
                        study=study,
                        stage=stage,
                        arm=arm,
                        static=None if study == "recheck" else goal[0].mean(),
                        v03=goal[1].mean(),
                        v05=goal[2].mean(),
                        moving=goal[1:].mean(),
                        moving_goals=int(goal[1:].sum()),
                        moving_fall=x[1:, :, 1].mean(),
                        moving_kick=x[1:, :, 2].mean(),
                    )
                )
            pairs = [(arm, arms[0]) for arm in arms[1:]]
            if study == "recheck":
                pairs.append(("D", "H"))
            for arm, ref in pairs:
                diff = data[study, stage, arm][1:, :, 0] - data[study, stage, ref][1:, :, 0]
                # Keep both speeds and all four batches of the same slot together.
                slots = diff.reshape(8, 256).mean(axis=0) * 100
                boot = slots[draws].mean(axis=1)
                row = dict(
                    study=study,
                    stage=stage,
                    contrast=arm + "-" + ref,
                    diff_pp=slots.mean(),
                    ci95_pp=np.quantile(boot, [0.025, 0.975]).tolist(),
                )
                if study == "contact" and stage == 13000:
                    row["bonferroni_pp"] = np.quantile(boot, [0.025 / 4, 1 - 0.025 / 4]).tolist()
                summary["comparisons"].append(row)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    report = summarize()
    if not args.check:
        print(json.dumps(report, indent=2, allow_nan=False))
        return
    expected = json.loads((ROOT / "summary.json").read_text())
    for name, rows in report.items():
        if len(expected[name]) != len(rows):
            raise ValueError("Wrong number of rows")
        for row, ref in zip(rows, expected[name]):
            if row.keys() != ref.keys():
                raise ValueError("Unexpected fields")
            for k, v in row.items():
                if isinstance(v, str) or v is None:
                    if v != ref[k]:
                        raise ValueError(f"Mismatch in {k}")
                else:
                    np.testing.assert_allclose(v, ref[k], rtol=0, atol=1e-10)
    print("Verified 58,368 episodes, seven training records and all paired comparisons.")


if __name__ == "__main__":
    main()

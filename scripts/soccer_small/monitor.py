"""Observe an existing run without importing Torch or changing its training process.

Reward observations are the last control-step batch mean, NOT episode returns.
Older reward history cannot be reconstructed from overwritten diagnostics.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

from tensorboard.compat.proto.event_pb2 import Event
from tensorboard.compat.proto.summary_pb2 import Summary
from tensorboard.summary.writer.event_file_writer import EventFileWriter

from .common import write_json


def observe(run):
    run = Path(run).resolve()
    # Diagnostics are written before the first PPO update finishes; the
    # training log can therefore appear several seconds after this observer.
    while not (run / "train_log.jsonl").exists():
        status_path = run / "status.json"
        if status_path.exists() and json.loads(status_path.read_text()).get("status") in (
                "complete", "failed", "stopped_by_user"):
            return
        time.sleep(.1)
    output = run / "monitor"
    output.mkdir(exist_ok=True)
    reward_path = output / "reward_observations.jsonl"
    last_reward = 0
    if reward_path.exists():
        rows = [json.loads(line) for line in reward_path.read_text().splitlines() if line.strip()]
        last_reward = max((row["update"] for row in rows), default=0)
    writer = EventFileWriter(str(output / "tensorboard"), flush_secs=5)
    write_json(output / "metadata.json", {
        "reward_statistic": "mean across environments at the last control step of each update",
        "episode_return": False, "historical_reward_available": False,
        "episode_metrics_in_train_log": "train/episode_return when the run uses the updated recorder",
        "sampling": "observe changing diagnostic snapshots every 0.1 seconds; missed updates are not fabricated",
        "run": str(run)})

    def scalar(tag, value, update, wall_time):
        writer.add_event(Event(wall_time=wall_time, step=update,
                               summary=Summary(value=[Summary.Value(tag=tag, simple_value=value)])))

    with (run / "train_log.jsonl").open() as training, reward_path.open("a", buffering=1) as rewards:
        pending = ""
        try:
            while True:
                pending += training.read()
                lines = pending.split("\n")
                pending = lines.pop()
                for line in lines:
                    if not line.strip():
                        continue
                    record = json.loads(line)
                    plot_step = record.get("global_update", record["update"])
                    for key in ("value_loss", "actor_loss", "wm/train_loss", "wm/holdout_loss",
                                "wm/persistence_loss", "wm/accepted_updates"):
                        if key in record:
                            scalar(key, record[key], plot_step, time.time())
                    for key, value in record.items():
                        if key.startswith("train/"):
                            scalar(key, value, plot_step, time.time())
                diagnostic = json.loads((run / "training_diagnostics.json").read_text())
                if diagnostic["iteration"] > last_reward:
                    last_reward = diagnostic["iteration"]
                    record = {"update": last_reward, "observed_unix_seconds": time.time(),
                              "last_control_step_batch_means": diagnostic["instantaneous_batch_means"]}
                    rewards.write(json.dumps(record, allow_nan=False) + "\n")
                    for key, value in record["last_control_step_batch_means"].items():
                        scalar("step_batch_mean/" + key, value, diagnostic.get("plot_iteration", last_reward), record["observed_unix_seconds"])
                status = json.loads((run / "status.json").read_text())
                if status["status"] in ("complete", "failed", "stopped_by_user"):
                    break
                time.sleep(.1)
        finally:
            writer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    observe(parser.parse_args().run)

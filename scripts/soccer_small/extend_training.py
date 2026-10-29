"""Queue one authorized budget extension after the current run and final eval.

The native training process does not reread its config. Never pretend that
editing the JSON changes its in-memory budget, or overlap GPU workers.
"""
from __future__ import annotations

import argparse
import copy
import datetime
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

from .common import ROOT, sha256, write_json


def extension_config(config, source, checkpoint, checkpoint_sha256, total_budget):
    cfg = copy.deepcopy(config)
    iteration = source.get("cumulative_iteration", source["iteration"])
    elapsed = source.get("cumulative_training_seconds", source["elapsed_seconds"])
    transitions = source.get("cumulative_physical_transitions", source["physical_transitions"])
    remaining = total_budget - elapsed
    if remaining <= 0:
        raise ValueError("Extended cumulative budget is already exhausted")
    cfg.update(purpose="authorized_one_hour_extension_after_24h",
               max_training_seconds=remaining, updates=1000000 - iteration)
    cfg["continuation"].update(checkpoint=str(checkpoint), checkpoint_sha256=checkpoint_sha256,
        source_iteration=iteration, source_training_seconds=elapsed,
        source_physical_transitions=transitions, extended_total_training_budget_seconds=total_budget)
    return cfg


def supervise(source_run, output, total_budget, state_path, source_pid):
    record = {"source_run": str(source_run), "output": str(output), "source_pid": source_pid,
              "requested_extra_training_seconds": 3600, "total_training_budget_seconds": total_budget,
              "supervisor_pid": os.getpid(), "requested_at": datetime.datetime.now(datetime.timezone.utc).isoformat()}

    def state(phase, **kwargs):
        record.update(status=phase, **kwargs)
        write_json(state_path, record)

    state("waiting_for_24h_training_and_final_evaluation")
    try:
        while True:
            status = json.loads((source_run / "status.json").read_text())
            if status["status"] == "complete":
                break
            if status["status"] in ("failed", "stopped_by_user"):
                raise RuntimeError("Source run stopped: " + str(status))
            if not (Path("/proc") / str(source_pid)).exists():
                raise RuntimeError("Source process exited without a complete result")
            time.sleep(5)
        result = json.loads((source_run / "result.json").read_text())
        if result.get("author_targets_confirmed"):
            state("not_needed_author_targets_already_confirmed")
            return
        if not result.get("stopped_by_time_budget"):
            raise RuntimeError("Source did not stop at its training time budget")
        state("waiting_for_gpu_release")
        while True:
            apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                                  capture_output=True, text=True, check=True)
            if not apps.stdout.strip():
                break
            time.sleep(5)
        latest = json.loads((source_run / "latest.json").read_text())
        checkpoint = Path(latest["checkpoint"])
        digest = sha256(checkpoint)
        if digest != latest["sha256"]:
            raise RuntimeError("Final source checkpoint SHA256 mismatch")
        import torch
        payload = torch.load(str(checkpoint), map_location="cpu", weights_only=True)
        metadata = payload["experiment"]
        cfg = extension_config(metadata["configuration"], metadata, checkpoint, digest, total_budget)
        del payload
        config_path = ROOT / "configs/soccer_author_extension_25h_4096.json"
        write_json(config_path, cfg)
        if output.exists():
            raise RuntimeError("Extension output already exists; refusing to overwrite")
        log_path = output.with_suffix(".log")
        with log_path.open("w") as log:
            child = subprocess.Popen([str(ROOT / "soccer-4070"), "train", "--group", "world_model",
                "--config", str(config_path), "--output", str(output), "--device", "cuda:0"],
                cwd=ROOT, env=dict(os.environ, SOCCER_DEBUG_TRACEBACK="1"), stdout=log,
                stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
        output.with_suffix(".pid").write_text(str(child.pid) + "\n")
        state("starting_extension", training_pid=child.pid, source_checkpoint=str(checkpoint),
              source_checkpoint_sha256=digest, source_global_update=cfg["continuation"]["source_iteration"],
              additional_training_budget_seconds=cfg["max_training_seconds"], config=str(config_path))
        while not output.exists():
            if child.poll() is not None:
                raise RuntimeError("Extension failed before initialization; inspect " + str(log_path))
            time.sleep(.2)
        implementation = output / "implementation"
        implementation.mkdir()
        hashes = {}
        for file in sorted((ROOT / "scripts/soccer_small").glob("*.py")):
            shutil.copy2(file, implementation / file.name)
            hashes[file.name] = sha256(file)
        write_json(output / "implementation_sha256.json", hashes)
        # Join the display across this continuation while retaining separate
        # training logs, checkpoints, manifests and scientific evaluation files.
        monitor = output / "monitor"
        monitor.mkdir(exist_ok=True)
        (monitor / "tensorboard").symlink_to(source_run / "monitor/tensorboard", target_is_directory=True)
        baseline = source_run / "evaluations" / checkpoint.stem / "result.json"
        if baseline.exists():
            shutil.copy2(baseline, output / "baseline_evaluation.json")
        with output.with_suffix(".monitor.log").open("w") as log:
            observer = subprocess.Popen([os.sys.executable, "-u", "-m", "scripts.soccer_small.monitor",
                "--run", str(output)], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL, start_new_session=True)
        output.with_suffix(".monitor.pid").write_text(str(observer.pid) + "\n")
        state("extension_running", observer_pid=observer.pid,
              tensorboard_display="resume_13200_world_model_4096 (continued global steps)")
        code = child.wait()
        if code:
            if observer.poll() is None:
                observer.terminate()
            raise RuntimeError("Extension training exited with code " + str(code))
        state("complete", result=str(output / "result.json"))
    except BaseException as error:
        state("failed", error=str(error))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--source-pid", type=int, required=True)
    parser.add_argument("--total-budget", type=float, required=True)
    args = parser.parse_args()
    # Prevent accidentally scheduling the same extension twice.
    with args.state.with_suffix(".lock").open("w") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.state.exists():
            raise RuntimeError("Extension request already exists")
        supervise(args.source_run.resolve(), args.output.resolve(), args.total_budget,
                  args.state.resolve(), args.source_pid)


if __name__ == "__main__":
    main()

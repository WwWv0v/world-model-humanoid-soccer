from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import shutil
import sys
import time

from .common import OUT, ROOT, UPSTREAM, load_config, write_json


def require_runtime(device):
    # Keep preflight's CUDA allocations out of the PhysX worker. The original
    # task creates the simulator before allocating CUDA environment tensors.
    result = subprocess.run([sys.executable, "-m", "scripts.soccer_small.cli", "doctor", "--device", device], cwd=str(ROOT))
    if result.returncode:
        raise RuntimeError("Original Isaac Gym runtime is not ready; no simulation/training was started")


def guard_gpu(parent_training_pid=None):
    if parent_training_pid is not None and parent_training_pid != os.getppid():
        raise RuntimeError("Only the evaluator's direct training parent may be permitted")
    try:
        result = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
                                capture_output=True, text=True, timeout=10)
        if result.returncode == 0 and result.stdout.strip():
            other = [line for line in result.stdout.splitlines()
                     if parent_training_pid is None or line.split(",", 1)[0].strip() != str(parent_training_pid)]
            if other:
                raise RuntimeError("Another GPU compute task is running; wait for it to finish:\n" + "\n".join(other))
    except FileNotFoundError:
        pass


def workflow(config, output, device):
    from .assets import verify_assets
    if output.exists():
        raise RuntimeError("Output already exists; choose a fresh --output")
    assets = verify_assets()
    output.mkdir(parents=True)
    config_path = output / "experiment.json"
    write_json(config_path, config)
    times = {}
    write_json(output / "workflow_manifest.json", {"configuration": config, "assets": assets,
                                                   "order": ["eval_original", "ppo", "eval_ppo_checkpoints",
                                                             "world_model", "eval_world_model_checkpoints"]})

    def stage(name, command, destination):
        start = time.perf_counter()
        write_json(output / "status.json", {"status": "running", "stage": name, "completed": list(times)})
        log_path = output / (name + ".log")
        print("soccer-small stage: {} (log: {})".format(name, log_path), flush=True)
        with log_path.open("w") as log:
            result = subprocess.run([sys.executable, "-m", "scripts.soccer_small.cli", *command,
                                     "--config", str(config_path), "--device", device,
                                     "--output", str(destination)], cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT)
        times[name] = time.perf_counter() - start
        write_json(output / "stage_times.json", times)
        if result.returncode:
            raise RuntimeError("Stage {} failed; see {}".format(name, log_path))

    try:
        stage("eval_original", ["eval", "--checkpoint", str(UPSTREAM / "logs/model.pth")], output / "eval_original")
        baseline = json.loads((output / "eval_original/result.json").read_text())
        stationary = next(row for row in baseline["summary"] if row["speed_m_s"] == 0.)
        if (stationary["goal_rate"] < config["baseline_min_static_goal_rate"]
                or any(row["fall_rate"] > config["baseline_max_fall_rate"] for row in baseline["summary"])):
            raise RuntimeError("Published policy failed the declared local baseline check; stopped before either training group")
        for group in ("ppo", "world_model"):
            stage(group, ["train", "--group", group], output / group)
            checkpoints = sorted((output / group).glob("model_*.pth"))
            if not checkpoints:
                raise RuntimeError("No saved checkpoints for " + group)
            for checkpoint in checkpoints:
                destination = output / ("eval_"+group) / checkpoint.stem
                stage("eval_{}_{}".format(group, checkpoint.stem), ["eval", "--checkpoint", str(checkpoint)], destination)
            for name in ("result.json", "trials.json"):
                shutil.copyfile(destination / name, output / ("eval_"+group) / name)
        from .report import compare
        compare(output)
        write_json(output / "status.json", {"status": "complete", "completed": list(times)})
    except BaseException as error:
        write_json(output / "status.json", {"status": "failed", "error": str(error), "completed": list(times)})
        raise


def main():
    parser = argparse.ArgumentParser(description="T1 rolling-ball PPO/world-model comparison; simulation only")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare", help="restore pinned author code and pretrained weights")
    p.add_argument("--archive", type=Path)
    p = sub.add_parser("doctor", help="asset/runtime preflight; compiles Gym's tensor bridge on first use")
    p.add_argument("--device", default="cuda:0")
    sub.add_parser("self-test", help="CPU logic/gradient tests; does not claim physics verification")
    p = sub.add_parser("record", help="record actual policy motion for qualitative overlay replay")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--speed", type=float, default=0.)
    p.add_argument("--seconds", type=float, default=12.)
    p.add_argument("--num-envs", type=int, default=4)
    p.add_argument("--record-trials", type=int, default=4)
    p = sub.add_parser("native-smoke", help="SDK gravity/contact test; not a policy benchmark")
    p.add_argument("--device", default="cpu")
    p.add_argument("--output", type=Path, default=OUT.parent / "soccer_native_smoke.json")
    p = sub.add_parser("report")
    p.add_argument("--output", type=Path, default=OUT)
    p = sub.add_parser("reference-audit", help="isolated author-checkpoint evaluation with predeclared replication margins")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p = sub.add_parser("freeze-public-protocol", help="freeze a public-condition reconstruction and retain the empirical audit")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--empirical-report", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    for command in ("run", "train", "eval"):
        p = sub.add_parser(command)
        p.add_argument("--config", type=Path)
        p.add_argument("--output", type=Path, default=OUT)
        p.add_argument("--device", default="cuda:0")
        if command == "train":
            p.add_argument("--group", choices=("ppo", "world_model"), required=True)
        if command == "eval":
            p.add_argument("--parent-training-pid", type=int, help=argparse.SUPPRESS)
            p.add_argument("--speed", type=float, help="evaluate one configured speed in an isolated worker")
            checkpoints = p.add_mutually_exclusive_group(required=True)
            checkpoints.add_argument("--checkpoint", type=Path)
            checkpoints.add_argument("--checkpoint-latest", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "prepare":
            from .assets import prepare
            print(json.dumps(prepare(args.archive), indent=2, ensure_ascii=False))
        elif args.command == "doctor":
            from .assets import doctor
            result = doctor(args.device)
            print(json.dumps(result, indent=2, ensure_ascii=False))
            return 0 if result["ready"] else 2
        elif args.command == "self-test":
            import unittest
            from . import test_experiment
            suite = unittest.defaultTestLoader.loadTestsFromModule(test_experiment)
            result = unittest.TextTestRunner(verbosity=2).run(suite)
            return 0 if result.wasSuccessful() else 1
        elif args.command == "record":
            if args.device.startswith("cuda"):
                guard_gpu()
            require_runtime(args.device)
            from .record import record
            record(load_config(args.config.resolve()), args.checkpoint, args.output,
                   args.device, args.speed, args.seconds, args.num_envs, args.record_trials)
        elif args.command == "native-smoke":
            if args.device.startswith("cuda"):
                guard_gpu()
            from .native_smoke import run
            print(json.dumps(run(args.device, args.output.resolve()), indent=2))
        elif args.command == "report":
            from .report import compare
            compare(args.output)
            print(str(args.output.resolve() / "comparison.md"))
        elif args.command == "freeze-public-protocol":
            from .benchmark import freeze_public_protocol
            if args.output.exists():
                raise RuntimeError("Protocol report already exists; use a fresh --output")
            result = freeze_public_protocol(load_config(args.config.resolve()), args.empirical_report)
            write_json(args.output.resolve(), result)
            print(json.dumps(result, indent=2))
        elif args.command == "reference-audit":
            if args.device.startswith("cuda"):
                guard_gpu()
            from .benchmark import run_reference_audit
            result = run_reference_audit(load_config(args.config.resolve()), args.output.resolve(), args.device)
            print(json.dumps(result, indent=2))
            return 0 if result["passed"] else 2
        else:
            cfg = load_config(args.config.resolve() if args.config else None)
            output = args.output.resolve()
            # Run children have imported no CUDA context when this guard runs.
            if args.device.startswith("cuda"):
                guard_gpu(args.parent_training_pid if args.command == "eval" else None)
            if args.command == "run":
                if cfg.get("author_benchmark"):
                    raise ValueError("Use train --group world_model for the gated scratch author benchmark")
                # Keep the orchestrator free of CUDA contexts; otherwise each
                # child would correctly see its parent as a competing GPU job.
                preflight = subprocess.run([sys.executable, "-m", "scripts.soccer_small.cli", "doctor", "--device", args.device], cwd=str(ROOT))
                if preflight.returncode:
                    raise RuntimeError("Original Isaac Gym runtime is not ready; no training was started")
                workflow(cfg, output, args.device)
            elif args.command == "train":
                from .benchmark import require_alignment
                require_alignment(cfg)
                require_runtime(args.device)
                from .runtime import train
                print(json.dumps(train(cfg, args.group, output, args.device), indent=2))
            else:
                require_runtime(args.device)
                checkpoint = args.checkpoint.resolve() if args.checkpoint else Path(json.loads(
                    (args.checkpoint_latest.resolve()/"latest.json").read_text())["checkpoint"])
                from .runtime import evaluate
                print(json.dumps(evaluate(cfg, checkpoint, output, args.device, args.speed), indent=2))
    except (OSError, RuntimeError, ValueError, ImportError) as error:
        if os.environ.get("SOCCER_DEBUG_TRACEBACK") == "1":
            import traceback
            traceback.print_exc()
        print("soccer-small: " + str(error), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

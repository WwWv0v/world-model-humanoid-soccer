"""Run matched, independent soccer continuations from a pre-contact checkpoint."""

import argparse
import copy
import json
from pathlib import Path
import subprocess
import sys

from .soccer_small.common import ROOT, load_config, sha256, write_json
from .soccer_small.cli import guard_gpu
from .soccer_small.contact import validate

ARMS = ("off", "on", "A", "B", "C", "D", "E")


def configure(base, settings, arm, reference=None, smoke=False):
    if arm not in (*ARMS, "prepare"):
        raise ValueError("Unknown comparison arm")
    config = copy.deepcopy(base)
    config.pop("author_benchmark", None)
    config.update(
        updates=6 if smoke else 600,
        save_interval=6 if smoke else 200,
        purpose="contact_smoke" if smoke else "matched_contact_ablation",
        continuation=dict(settings),
    )
    wm = config["world_model"]
    wm.update(auxiliary_enabled=arm != "off", isolate_auxiliary_sampling=True)
    if arm == "prepare":
        config["continuation"]["prepare_only"] = True
    elif arm in ("A", "B", "C", "D", "E"):
        wm["contact_variant"] = arm
        validate(config, "world_model", "cuda:0")
    if reference is not None:
        config["continuation"]["paired_warmup_reference"] = str(reference)
    return config


def run(output, arm, cfg):
    path = output / (arm + ".json")
    write_json(path, cfg)
    command = [
        sys.executable,
        "-m",
        "scripts.soccer_small.cli",
        "train",
        "--group",
        "world_model",
        "--device",
        "cuda:0",
        "--config",
        str(path),
        "--output",
        str(output / arm),
    ]
    log = output / (arm + ".log")
    print(f"Running {arm}, see {log}", flush=True)
    with log.open("x") as stream:
        result = subprocess.run(command, cwd=str(ROOT), stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"{arm} failed, see {log}")
    if arm != "prepare":
        r = json.loads((output / arm / "continuation_result.json").read_text())
        if (
            r["additional_updates"] != cfg["updates"]
            or r["physical_training_transitions"] != cfg["updates"] * 4096 * 24
        ):
            raise RuntimeError("Incomplete training budget")
        print(arm, r["auxiliary_updates_this_run"], "auxiliary updates", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--source-iteration", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arms", choices=ARMS, nargs="+", default=["A", "D"])
    parser.add_argument(
        "--prepared-warmup", type=Path, help="Reuse a trusted shared cache for the same checkpoint"
    )
    parser.add_argument(
        "--smoke", action="store_true", help="Six updates per arm for integration testing only"
    )
    parser.add_argument('--final-trials', type=int, help='independent trials per speed (default 1024, smoke 256)')
    args = parser.parse_args()
    if args.final_trials is not None and args.final_trials < 1:
        parser.error('--final-trials must be positive')
    if len(set(args.arms)) != len(args.arms) or args.source_iteration <= 0:
        parser.error("Use unique arms and a positive source iteration")
    base = load_config(ROOT / "configs/train_4070.json")
    output = args.output.resolve()
    cache = args.prepared_warmup.resolve() if args.prepared_warmup else output / "common_warmup.pth"
    settings = dict(
        checkpoint=str(args.checkpoint.resolve()),
        checkpoint_sha256=sha256(args.checkpoint),
        source_iteration=args.source_iteration,
        warmup_control_steps=256,
        final_trials_per_speed=args.final_trials or (256 if args.smoke else 1024),
        report_global_steps=True,
        shared_warmup_checkpoint=str(cache),
    )
    guard_gpu()
    output.mkdir(parents=True, exist_ok=False)
    if not args.prepared_warmup:
        run(output, "prepare", configure(base, settings, "prepare", smoke=args.smoke))
    settings["shared_warmup_sha256"] = sha256(cache)
    reference = None
    for arm in args.arms:
        run(output, arm, configure(base, settings, arm, reference, args.smoke))
        if reference is None:
            reference = output / arm / "warmup.json"


if __name__ == "__main__":
    main()

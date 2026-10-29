"""Sequential capacity probes of the full scratch world-model training path.

Each probe has a fresh process and output directory. These runs measure runtime
capacity, not policy quality, and never resume the formal experiment.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import resource
import shutil
import signal
import subprocess
import sys
import time

from .common import ROOT, load_config, write_json


def gpu_sample():
    result = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu", "--format=csv,noheader,nounits"],
                            capture_output=True, text=True, timeout=10, check=True)
    used, total, util = [int(x.strip()) for x in result.stdout.strip().splitlines()[0].split(",")]
    return {"used_mib": used, "total_mib": total, "utilization_percent": util}


def probe(base, count, updates, destination, warmup=None):
    destination.mkdir(parents=True, exist_ok=False)
    config = copy.deepcopy(base)
    config.pop("author_benchmark", None)
    config.update(num_envs=count, updates=updates, save_interval=updates, max_training_seconds=1800.,
                  purpose="capacity_probe")
    if warmup is not None:
        config["world_model"]["warmup_iterations"] = warmup
    write_json(destination / "config.json", config)
    command = [str(ROOT / "soccer-4070"), "train", "--group", "world_model", "--device", "cuda:0",
               "--config", str(destination / "config.json"), "--output", str(destination / "training")]
    samples = [gpu_sample()]
    start = time.monotonic()
    timed_out = False
    with (destination / "worker.log").open("w") as log:
        worker = subprocess.Popen(command, cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT,
                                  start_new_session=True, env={**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONFAULTHANDLER": "1"})
        try:
            while worker.poll() is None:
                samples.append(gpu_sample())
                if time.monotonic()-start > 600:
                    timed_out = True
                    os.killpg(worker.pid, signal.SIGTERM)
                    try:
                        worker.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        os.killpg(worker.pid, signal.SIGKILL)
                    break
                time.sleep(.5)
            code = worker.wait()
        except BaseException:
            if worker.poll() is None:
                os.killpg(worker.pid, signal.SIGTERM)
                worker.wait(timeout=20)
            raise
    result_path = destination / "training/result.json"
    result = json.loads(result_path.read_text()) if result_path.exists() else None
    text = (destination / "worker.log").read_text(errors="replace")
    rows = [json.loads(line) for line in (destination / "training/train_log.jsonl").read_text().splitlines()] if (destination / "training/train_log.jsonl").exists() else []
    throughput = None
    if len(rows) > 2:
        throughput = (rows[-1]["physical_transitions"]-rows[1]["physical_transitions"])/(rows[-1]["elapsed_seconds"]-rows[1]["elapsed_seconds"])
    passed = code == 0 and result is not None and result["updates"] == updates
    status = {"num_envs": count, "requested_updates": updates, "passed": passed,
              "exit_code": code, "timed_out": timed_out, "wall_seconds": time.monotonic()-start,
              "sampled_peak_gpu_used_mib_including_desktop": max(s["used_mib"] for s in samples),
              "gpu_total_mib": samples[0]["total_mib"], "baseline_gpu_used_mib": samples[0]["used_mib"],
              "steady_physical_transitions_per_second": throughput,
              "result": result, "world_model_warmup_iterations": config["world_model"]["warmup_iterations"],
              "failure_class": None if passed else ("timeout" if timed_out else "cuda_out_of_memory" if "out of memory" in text.lower()
                  else "cuda_index_out_of_bounds" if "index out of bounds" in text
                  else "native_heap_error" if any(x in text for x in ("corrupted", "invalid pointer", "double free", "malloc():"))
                  else "native_signal" if code < 0 else "worker_error"),
              "log_tail": text.splitlines()[-15:] if not passed else []}
    write_json(destination / "probe.json", status)
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--counts", type=int, nargs="+", default=[256,512,768,1024,1536,2048,3072,4096,6144,8192])
    parser.add_argument("--updates", type=int, default=12)
    parser.add_argument("--warmup", type=int)
    args = parser.parse_args()
    from .cli import guard_gpu
    guard_gpu()
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    hardware = {"lscpu": subprocess.run(["lscpu", "-J"],capture_output=True,text=True,check=True).stdout,
                "gpu": subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version,power.limit,compute_cap", "--format=csv,noheader"],capture_output=True,text=True,check=True).stdout,
                "meminfo": Path("/proc/meminfo").read_text(), "os_release": Path("/etc/os-release").read_text(),
                "disk_free_bytes": shutil.disk_usage(str(ROOT)).free}
    write_json(output / "hardware.json", hardware)
    base = load_config(args.config.resolve())
    rows = []
    write_json(output / "status.json", {"status":"running", "counts":args.counts})
    for count in args.counts:
        write_json(output / "status.json", {"status":"running", "current_num_envs":count, "completed":rows})
        row = probe(base, count, args.updates, output / ("env_{:05d}".format(count)), args.warmup)
        rows.append(row)
        print(json.dumps({k:row[k] for k in ("num_envs","passed","failure_class","sampled_peak_gpu_used_mib_including_desktop","steady_physical_transitions_per_second")}),flush=True)
        write_json(output / "results.json", {"diagnostic_only":True, "probes":rows})
        # After a genuine allocation limit, larger counts cannot fit this same profile.
        if row["failure_class"] == "cuda_out_of_memory":
            break
    write_json(output / "status.json", {"status":"complete", "max_tested_passing_num_envs": max((r["num_envs"] for r in rows if r["passed"]),default=None), "completed":rows})


if __name__ == "__main__":
    main()

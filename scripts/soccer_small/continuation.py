"""Matched checkpoint continuations; native simulator state is not resumed."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import torch

from .common import sha256, write_json


def digest_tree(value):
    digest = hashlib.sha256()

    def visit(item):
        if isinstance(item, torch.Tensor):
            tensor = item.detach().cpu().contiguous()
            digest.update(str((tensor.dtype, tuple(tensor.shape))).encode())
            digest.update(tensor.numpy().tobytes())
        elif isinstance(item, dict):
            for key in sorted(item, key=repr):
                digest.update(repr(key).encode())
                visit(item[key])
        elif isinstance(item, (list, tuple)):
            for entry in item:
                visit(entry)
        else:
            digest.update(repr(item).encode())

    visit(value)
    return digest.hexdigest()


def restore_runner(runner, settings):
    checkpoint = Path(settings["checkpoint"])
    if sha256(checkpoint) != settings["checkpoint_sha256"]:
        raise RuntimeError("Continuation checkpoint hash mismatch")
    data = torch.load(str(checkpoint), map_location="cpu", weights_only=True)
    if data["experiment"].get("cumulative_iteration", data["experiment"]["iteration"]) != settings["source_iteration"]:
        raise ValueError("Continuation iteration mismatch")
    source_cfg = data["experiment"]["configuration"]
    if source_cfg["num_envs"] != runner.env.num_envs:
        raise ValueError("Matched continuation requires the same environment count")
    for key, target in (("model", runner.model), ("discriminator", runner.discriminator)):
        target.load_state_dict(data[key], strict=True)
    runner.optimizer.load_state_dict(data["optimizer"])
    runner.discriminator_optimizer.load_state_dict(data["discriminator_optimizer"])
    runner.learning_rate = runner.optimizer.param_groups[0]["lr"]
    for key in ("mean", "var"):
        getattr(runner.amp_normalizer, key).copy_(data["amp_normalizer"][key])
    runner.amp_normalizer.count = data["amp_normalizer"]["count"]
    runner.continuation_payload = data


def initialize_experiment(experiment, data):
    e = experiment
    if e.assistant is None:
        raise ValueError("Both arms must retain world-model collection and fitting")
    e.assistant.load_state_dict(data["world_model"])
    e.initial_auxiliary_updates = e.assistant.accepted_updates
    source = data["experiment"]
    e.source_iteration = source.get("cumulative_iteration", source["iteration"])
    e.source_training_seconds = source.get("cumulative_training_seconds", source["elapsed_seconds"])
    e.source_physical_transitions = source.get("cumulative_physical_transitions", source["physical_transitions"])
    e.launch_started = e.started
    restored = {"model": e.runner.model.state_dict(),
                "discriminator": e.runner.discriminator.state_dict(),
                "optimizer": e.runner.optimizer.state_dict(),
                "discriminator_optimizer": e.runner.discriminator_optimizer.state_dict(),
                "amp_normalizer": {"mean": e.runner.amp_normalizer.mean,
                                   "var": e.runner.amp_normalizer.var,
                                   "count": e.runner.amp_normalizer.count},
                "world_model": e.assistant.state_dict()}
    if digest_tree(restored) != digest_tree({key: data[key] for key in restored}):
        raise RuntimeError("Restored learner state differs from source checkpoint")
    torch.set_rng_state(data["torch_rng"].cpu())
    if str(e.runner.device).startswith("cuda"):
        torch.cuda.set_rng_state(data["cuda_rng"].cpu(), e.runner.device)
    write_json(e.output / "continuation_restore.json", {
        "source_checkpoint": e.config["continuation"],
        "restored_learner_sha256": digest_tree(restored),
        "restored_exactly": True,
        "native_simulator_state_restored": False,
        "amp_policy_replay_restored": False,
        "python_numpy_rng": "fresh common construction seed; not present in source checkpoint",
        "torch_rng_restored": True, "world_model_rng_restored": True})


@torch.no_grad()
def in_process_warmup(experiment, obs, infos):
    """Repopulate missing AMP replay without changing any learner weights."""
    e, r = experiment, experiment.runner
    started = time.perf_counter()
    def weights():
        return digest_tree({"policy": r.model.state_dict(), "discriminator": r.discriminator.state_dict(),
                            "world_model": e.assistant.model.state_dict()})
    before = weights()
    for _ in range(e.config["continuation"]["warmup_control_steps"]):
        distribution, _ = r.model.act(obs, infos["stacked_obs"])
        action = distribution.sample()
        e.before_step(obs, infos["stacked_obs"])
        last_amp = infos["amp_obs"]
        obs, _, done, infos = r.env.step(action)
        r.amp_storage.insert(last_amp, infos["last_amp_obs"])
        e.after_step(action, done)
    if weights() != before:
        raise RuntimeError("No-learning continuation warmup changed weights")
    if str(r.device).startswith("cuda"):
        torch.cuda.synchronize(r.device)
    write_json(e.output / "warmup.json", {
        "mode": "in_process_no_learning", "weights_unchanged": True,
        "warmup_physical_transitions": e.steps, "amp_samples": r.amp_storage.num_samples,
        "native_simulator_state_restored": False, "amp_policy_replay_restored": False,
        "warmup_seconds": time.perf_counter() - started,
        "startup_and_warmup_seconds": time.perf_counter() - e.launch_started})
    e.steps = 0
    e.started = time.perf_counter()
    return obs, infos


@torch.no_grad()
def warmup(experiment, obs, infos):
    if experiment.config["continuation"].get("in_process_warmup"):
        return in_process_warmup(experiment, obs, infos)
    e, r = experiment, experiment.runner
    started = time.perf_counter()
    before = digest_tree({"model": r.model.state_dict(), "discriminator": r.discriminator.state_dict(),
                          "world_model": e.assistant.model.state_dict()})
    settings = e.config["continuation"]
    cache_path = Path(settings["shared_warmup_checkpoint"])
    if settings.get("prepare_only"):
        if cache_path.exists():
            raise RuntimeError("Common warmup cache already exists")
        for _ in range(settings["warmup_control_steps"]):
            distribution, _ = r.model.act(obs, infos["stacked_obs"])
            action = distribution.sample()
            e.before_step(obs, infos["stacked_obs"])
            last_amp = infos["amp_obs"]
            obs, _, done, infos = r.env.step(action)
            r.amp_storage.insert(last_amp, infos["last_amp_obs"])
            e.after_step(action, done)
        numpy_rng = np.random.get_state()
        cached = {"source_checkpoint_sha256": settings["checkpoint_sha256"],
                  "warmup_physical_transitions": e.steps,
                  "world_model": e.assistant.state_dict(),
                  "amp_states": r.amp_storage.states.cpu(),
                  "amp_next_states": r.amp_storage.next_states.cpu(),
                  "amp_step": r.amp_storage.step, "amp_samples": r.amp_storage.num_samples,
                  "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(r.device),
                  "python_rng": random.getstate(),
                  "numpy_rng": [numpy_rng[0], numpy_rng[1].tolist(), *numpy_rng[2:]]}
        native = r.env.env
        cached["environment_tensors"] = {key: value.detach().cpu().clone()
                                         for key, value in vars(native).items()
                                         if isinstance(value, torch.Tensor) and not key.startswith("_")}
        cached["common_step_counter"] = native.common_step_counter
        cached["stacked_observations"] = r.env.stacked_obs.cpu().clone()
        cached["initial_observations"] = obs.cpu().clone()
        cached["initial_infos"] = {key: infos[key].cpu().clone()
                                    for key in ("critic_obs", "privileged_obs", "amp_obs")}
        temporary = cache_path.with_suffix(".tmp")
        torch.save(cached, str(temporary))
        temporary.replace(cache_path)
        del cached
        r.cfg["basic"]["max_iterations"] = 0
    else:
        if sha256(cache_path) != settings["shared_warmup_sha256"]:
            raise RuntimeError("Common warmup cache hash mismatch")
        cached = torch.load(str(cache_path), map_location="cpu", weights_only=True)
        if cached["source_checkpoint_sha256"] != settings["checkpoint_sha256"]:
            raise RuntimeError("Common warmup uses a different source policy")
        r.amp_storage.states.copy_(cached["amp_states"])
        r.amp_storage.next_states.copy_(cached["amp_next_states"])
        r.amp_storage.step, r.amp_storage.num_samples = cached["amp_step"], cached["amp_samples"]
        e.assistant.load_state_dict(cached["world_model"])
        native = r.env.env
        for key, value in cached["environment_tensors"].items():
            if key.startswith("_"):
                continue  # Temporary indexed-setter ownership, not physical state.
            target = getattr(native, key)
            if target.shape != value.shape or target.dtype != value.dtype:
                raise RuntimeError("Common environment tensor mismatch: " + key)
            target.copy_(value)
        native.common_step_counter = cached["common_step_counter"]
        from isaacgym import gymtorch
        native.gym.set_actor_root_state_tensor(native.sim, gymtorch.unwrap_tensor(native.root_states))
        native.gym.set_dof_state_tensor(native.sim, gymtorch.unwrap_tensor(native.dof_state))
        r.env.stacked_obs.copy_(cached["stacked_observations"])
        obs = cached["initial_observations"].to(r.device)
        infos = {key: value.to(r.device) for key, value in cached["initial_infos"].items()}
        infos["stacked_obs"] = r.env.stacked_obs
        torch.set_rng_state(cached["torch_rng"])
        torch.cuda.set_rng_state(cached["cuda_rng"], r.device)
        random.setstate(cached["python_rng"])
        n = cached["numpy_rng"]
        np.random.set_state((n[0], np.asarray(n[1], dtype=np.uint32), *n[2:]))
        del cached
        # Visible physics tensors and sensor history match; hidden native
        # contact/solver caches are fresh in both arms, not serialized.
    after = digest_tree({"model": r.model.state_dict(), "discriminator": r.discriminator.state_dict(),
                         "world_model": e.assistant.model.state_dict()})
    if before != after:
        raise RuntimeError("No-learning warmup changed model weights")
    from .dynamics import snapshot
    evidence = {"weights_unchanged": True, "warmup_physical_transitions_this_process": e.steps,
                "shared_warmup_checkpoint": str(cache_path), "shared_warmup_sha256": sha256(cache_path),
                "native_solver_cache_restored": False,
                "amp_samples": r.amp_storage.num_samples,
                "amp_replay_sha256": digest_tree([r.amp_storage.states, r.amp_storage.next_states]),
                "state_sha256": digest_tree(snapshot(r.env)),
                "observation_history_sha256": digest_tree([obs, infos["stacked_obs"]]),
                "world_model_state_sha256": digest_tree(e.assistant.state_dict()),
                "torch_rng_sha256": digest_tree(torch.get_rng_state()),
                "cuda_rng_sha256": digest_tree(torch.cuda.get_rng_state(r.device))
                    if str(r.device).startswith("cuda") else None}
    reference = e.config["continuation"].get("paired_warmup_reference")
    if reference:
        previous = json.loads(Path(reference).read_text())
        checked = [k for k in evidence if k.endswith("sha256") or k in ("weights_unchanged", "amp_samples")]
        mismatches = [k for k in checked if evidence[k] != previous[k]]
        evidence["paired_warmup_equal"] = not mismatches
        evidence["paired_warmup_mismatches"] = mismatches
        if mismatches:
            write_json(e.output / "warmup.json", evidence)
            raise RuntimeError("Matched warmup mismatch: " + str(mismatches))
    e.steps = 0
    if str(r.device).startswith("cuda"):
        torch.cuda.synchronize(r.device)
    evidence["warmup_and_verification_seconds"] = time.perf_counter() - started
    evidence["startup_and_warmup_seconds"] = time.perf_counter() - e.launch_started
    write_json(e.output / "warmup.json", evidence)
    e.started = time.perf_counter()
    return obs, infos


def write_evaluation_scalars(output, summary, iteration, prefix="eval"):
    from tensorboard.compat.proto.event_pb2 import Event
    from tensorboard.compat.proto.summary_pb2 import Summary
    from tensorboard.summary.writer.event_file_writer import EventFileWriter
    writer = EventFileWriter(str(Path(output) / "monitor/tensorboard"), filename_suffix=".evaluation")
    try:
        for row in summary:
            writer.add_event(Event(wall_time=time.time(), step=iteration, summary=Summary(value=[
                Summary.Value(tag="{}/goal_rate_{}m_s".format(prefix, row["speed_m_s"]),
                              simple_value=row["goal_rate"])])))
        writer.flush()
    finally:
        writer.close()


class ContinuationMonitor:
    confirmed = False

    def __init__(self, experiment):
        self.experiment = experiment
        self.points = []

    def write_scalars(self, summary, iteration, prefix="eval"):
        write_evaluation_scalars(self.experiment.output, summary, iteration, prefix)

    def evaluate(self, checkpoint, output, config):
        from .benchmark import evaluate_checkpoint
        from .memory import evaluation_memory
        import os
        e = self.experiment
        started = time.perf_counter()
        try:
            with evaluation_memory(e.runner, True, True) as memory:
                result = evaluate_checkpoint(config, checkpoint, output, str(e.runner.device), os.getpid())
        finally:
            e.evaluation_seconds += time.perf_counter() - started
            if "memory" in locals():
                with (e.output / "evaluation_memory.jsonl").open("a") as stream:
                    stream.write(json.dumps(memory) + "\n")
        return result

    def after_checkpoint(self, checkpoint, iteration):
        e = self.experiment
        result = self.evaluate(checkpoint, e.output / "evaluations" / checkpoint.stem, e.config)
        self.write_scalars(result["summary"], iteration)
        self.points.append({"additional_update": iteration,
                            "source_plus_update": e.config["continuation"]["source_iteration"] + iteration,
                            "training_seconds": e.training_elapsed(), "summary": result["summary"]})
        write_json(e.output / "continuation_progress.json", {"points": self.points})

    def final_evaluation(self, checkpoint):
        e = self.experiment
        config = copy.deepcopy(e.config)
        config["evaluation_seed"] += 1000000
        config["trials_per_speed"] = e.config["continuation"]["final_trials_per_speed"]
        result = self.evaluate(checkpoint, e.output / "independent_final_evaluation", config)
        self.write_scalars(result["summary"], e.completed, "independent_final")
        write_json(e.output / "continuation_result.json", {
            "status": "complete", "additional_updates": e.completed,
            "source_iteration": e.config["continuation"]["source_iteration"],
            "auxiliary_enabled": e.config["world_model"]["auxiliary_enabled"],
            "auxiliary_updates_this_run": e.assistant.accepted_updates - e.initial_auxiliary_updates,
            "physical_training_transitions": e.steps, "training_seconds": e.training_elapsed(),
            "wall_seconds_including_startup_and_evaluation": time.perf_counter() - e.launch_started,
            "evaluation_seconds": e.evaluation_seconds, "final_summary": result["summary"],
            "final_evaluation_seed": config["evaluation_seed"],
            "final_trials_per_speed": config["trials_per_speed"],
            "native_simulator_state_restored": False})

"""Isaac Gym entry points. This module is imported only after preflight."""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import random
import sys
import time

# Required import order for Isaac Gym's native bindings.
import isaacgym  # noqa: F401
import numpy as np
import torch
import yaml

from .assets import verify_assets
from .common import UPSTREAM, sha256, write_json, summarize_trials
from .dynamics import snapshot, context, Kinematics, Sensors
from .environment import (scenario_config, make_environment_class,
                          author_training_config, make_author_training_class)
from .hooks import instrument_runner
from .world_model import ModelAssistant
from .metrics import EpisodeStatistics


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def synchronize(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize(device)


def import_upstream():
    verify_assets()
    sys.path.insert(0, str(UPSTREAM))
    os.chdir(UPSTREAM)
    import utils.runner as runner_module
    import envs.t1 as environment_module
    import utils.model as model_module
    from utils.wrapper import StackObservationWrapper
    from utils.task_registry import task_registry
    with (UPSTREAM / "envs/T1.yaml").open() as stream:
        cfg = yaml.safe_load(stream)
    return runner_module, environment_module, model_module, StackObservationWrapper, task_registry, cfg


def validate_checkpoint(model_module, cfg, checkpoint, device):
    model = model_module.ActorCritic(cfg).to(device)
    data = torch.load(str(checkpoint), map_location=device, weights_only=True)
    # Never silently ignore a mismatched morphology or network shape.
    model.load_state_dict(data["model"], strict=True)
    for name, value in model.state_dict().items():
        if not torch.isfinite(value).all():
            raise FloatingPointError("Checkpoint contains non-finite " + name)
    return model, data


class Experiment:
    def __init__(self, runner, config, group, output, started):
        self.runner, self.config, self.group, self.output = runner, config, group, output
        self.started, self.completed, self.steps = started, 0, 0
        self.evaluation_seconds = 0.
        self.rows, self.before = [], None
        self.assistant = None
        if group == "world_model":
            kin = Kinematics(UPSTREAM / "resources/T1.urdf", runner.env.dof_names)
            assistant_type = ModelAssistant
            if "contact_variant" in config["world_model"]:
                from .contact.assistant import SequenceAssistant
                assistant_type = SequenceAssistant
            self.assistant = assistant_type(config["world_model"], runner.cfg,
                                            Sensors(runner.cfg, kin), runner.device, config["seed"])
        self.last_stats = {}
        self.monitor = None
        if config.get("author_benchmark"):
            from .benchmark import AuthorMonitor
            self.monitor = AuthorMonitor(self)
        if config.get("continuation"):
            from .continuation import initialize_experiment, ContinuationMonitor
            initialize_experiment(self, runner.continuation_payload)
            del runner.continuation_payload
            if not config.get("author_benchmark"):
                self.monitor = ContinuationMonitor(self)

    def prepare_training(self, obs, infos):
        if self.config.get("continuation"):
            from .continuation import warmup
            obs, infos = warmup(self, obs, infos)
            if "contact_variant" in self.config["world_model"]:
                self.assistant.activate()
        return obs, infos

    def training_elapsed(self):
        return time.perf_counter() - self.started - self.evaluation_seconds

    def begin_iteration(self, iteration):
        self.iteration = iteration

    @torch.no_grad()
    def before_step(self, obs, history):
        if self.assistant is None:
            return
        e = self.runner.env
        self.before = {"state": snapshot(e), "context": context(e), "obs": obs.clone(),
                       "history": history.clone(), "queue": e.ball_obs_buffer.clone(),
                       "phase": e.episode_length_buf.clone(), "base_mass": e.base_mass_scaled.clone()}

    @torch.no_grad()
    def after_step(self, action, done):
        self.steps += self.runner.env.num_envs
        if self.assistant is not None:
            clip = self.runner.cfg["normalization"]["clip_actions"]
            if hasattr(self.runner.env, "model_transition_valid"):
                done = done | ~self.runner.env.model_transition_valid
            if "contact_variant" in self.config["world_model"]:
                self.assistant.collect_step(self.before, action.clamp(-1, 1), snapshot(self.runner.env),
                                            done.bool(), self.runner.env.hit_now)
            else:
                self.assistant.collect(self.before, action.clamp(-clip, clip), snapshot(self.runner.env), done)
            self.before = None

    def end_iteration(self, iteration, statistics):
        statistics.update(self.runner.recorder.last_reward_stats)
        if self.assistant is not None:
            offset = getattr(self, "source_iteration", 0)
            statistics.update(self.assistant.update(iteration + offset, self.runner.model))
        synchronize(self.runner.device)
        self.completed = iteration + 1
        self.last_stats = {k: float(v) for k, v in statistics.items()}
        if any(not np.isfinite(v) for v in self.last_stats.values()):
            raise FloatingPointError("Non-finite training statistic")
        elapsed = self.training_elapsed()
        row = {"update": self.completed, "elapsed_seconds": elapsed, "physical_transitions": self.steps,
               **self.last_stats}
        if self.config.get("continuation", {}).get("report_global_steps"):
            row.update(global_update=self.source_iteration + self.completed,
                       cumulative_training_seconds=self.source_training_seconds + elapsed,
                       cumulative_physical_transitions=self.source_physical_transitions + self.steps)
        with (self.output / "train_log.jsonl").open("a") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
        write_json(self.output / "status.json", {"status": "training", "group": self.group, **row})

    def should_stop(self):
        return ((self.monitor is not None and self.monitor.confirmed)
                or self.training_elapsed() >= self.config["max_training_seconds"])

    def checkpoint(self, supplied, iteration):
        r = self.runner
        value = {**supplied, "optimizer": r.optimizer.state_dict(),
                 "discriminator_optimizer": r.discriminator_optimizer.state_dict(),
                 "amp_normalizer": {"mean": r.amp_normalizer.mean, "var": r.amp_normalizer.var,
                                    "count": r.amp_normalizer.count},
                 "experiment": {"group": self.group, "iteration": iteration,
                                "physical_transitions": self.steps,
                                "elapsed_seconds": self.training_elapsed(),
                                "configuration": self.config},
                 "torch_rng": torch.get_rng_state()}
        if str(r.device).startswith("cuda"):
            value["cuda_rng"] = torch.cuda.get_rng_state(r.device)
        if self.assistant is not None:
            value["world_model"] = self.assistant.state_dict()
        if self.config.get("continuation", {}).get("report_global_steps"):
            value["experiment"].update(cumulative_iteration=self.source_iteration + iteration,
                cumulative_training_seconds=self.source_training_seconds + self.training_elapsed(),
                cumulative_physical_transitions=self.source_physical_transitions + self.steps)
        return value


class Recorder:
    """Same recorder interface; no network logging, never overwrite an old run."""
    active = None

    def __init__(self, cfg):
        self.experiment = Recorder.active
        self.episode_statistics = EpisodeStatistics()
        self.last_reward_stats = {}
        self.dt = cfg["sim"]["dt"] * cfg["control"]["decimation"]

    def record_episode_statistics(self, done, ep_info, it, write_record=False):
        metrics = self.episode_statistics.record(done, ep_info, write_record)
        if metrics is not None:
            if "train/episode_length_steps" in metrics:
                metrics["train/episode_length_seconds"] = metrics["train/episode_length_steps"] * self.dt
            self.last_reward_stats = metrics
        # Training episode statistics are diagnostics, not evaluation scores.
        if write_record:
            write_json(self.experiment.output / "training_diagnostics.json", {
                "iteration": it + 1, "instantaneous_batch_means": {k: float(v.mean()) for k, v in ep_info.items()},
                "plot_iteration": (getattr(self.experiment, "source_iteration", 0) + it + 1
                    if self.experiment.config.get("continuation", {}).get("report_global_steps") else it + 1),
                "not_an_evaluation": True})

    def record_statistics(self, statistics, it):
        pass

    def save(self, supplied, iteration):
        e = self.experiment
        path = e.output / ("model_{:06d}.pth".format(iteration))
        temporary = path.with_suffix(".tmp")
        torch.save(e.checkpoint(supplied, iteration), str(temporary))
        temporary.replace(path)
        write_json(e.output / "latest.json", {"checkpoint": str(path), "iteration": iteration,
                                               "sha256": sha256(path)})
        if e.monitor is not None:
            synchronize(e.runner.device)
            e.monitor.after_checkpoint(path, iteration)


def train(config, group, output, device):
    from .benchmark import comparison_context
    output = Path(output).resolve()
    if output.exists():
        raise RuntimeError("Training directory already exists; use a new --output: " + str(output))
    contact = "contact_variant" in config["world_model"]
    if contact:
        from .contact import validate
        validate(config, group, device)
    started = time.perf_counter()
    modules = import_upstream()
    upstream_runner, upstream_env, model_module, _, registry, original = modules
    if config.get("training_scenario", "rolling") == "author_full":
        cfg = author_training_config(original, config, device)
        env_class = make_author_training_class(upstream_env.T1)
        if contact:
            from .contact.environment import make_training
            env_class = make_training(env_class)
    else:
        cfg = scenario_config(original, config, config["seed"], config["num_envs"], device)
        env_class = make_environment_class(upstream_env.T1, config)
    registry.register("T1", env_class, "T1.yaml")
    namespace = dict(vars(upstream_runner))
    exec(compile(instrument_runner((UPSTREAM / "utils/runner.py").read_text()),
                 str(UPSTREAM / "utils/runner.py"), "exec"), namespace)
    namespace["Recorder"] = Recorder

    class SmallRunner(namespace["Runner"]):
        def _get_args(self):
            self.args = argparse.Namespace(task="T1")

        def _update_cfg_from_args(self):
            self.cfg = copy.deepcopy(cfg)

        def _configure_multi_gpu(self):
            if int(os.getenv("WORLD_SIZE", "1")) != 1:
                raise RuntimeError("This experiment requires exactly one training process")
            self.world_size, self.rank = 1, 0

        def _load_checkpoint(self):
            if config.get("continuation"):
                from .continuation import restore_runner
                restore_runner(self, config["continuation"])
                return
            if config.get("initialization", "published") == "scratch":
                return
            _, data = validate_checkpoint(model_module, self.cfg, UPSTREAM / "logs/model.pth", self.device)
            self.model.load_state_dict(data["model"], strict=True)
            self.discriminator.load_state_dict(data["discriminator"], strict=True)

    seed_all(config["seed"])
    runner = SmallRunner()
    output.mkdir(parents=True)
    if config.get("author_benchmark"):
        from .common import ROOT
        report_path = Path(config["author_benchmark"]["alignment_report"])
        if not report_path.is_absolute():
            report_path = ROOT / report_path
        write_json(output / "benchmark_protocol.json", json.loads(report_path.read_text()))
    if config.get("initialization", "published") == "scratch" and not config.get("continuation"):
        torch.save({"model": runner.model.state_dict(), "discriminator": runner.discriminator.state_dict(),
                    "initialization": "scratch", "seed": config["seed"]}, str(output / "initial_random.pth"))
    experiment = Experiment(runner, config, group, output, started)
    runner.experiment = experiment
    Recorder.active = experiment
    write_json(output / "manifest.json", {**comparison_context(config), "group": group, "configuration": config,
                                           "simulator_configuration": cfg, **verify_assets(),
                                           "initialization": ("checkpoint continuation with restored optimizers, AMP normalization and world-model state; fresh matched simulator/AMP replay"
                                               if config.get("continuation") else "random policy and discriminator; no pretrained parameters loaded"
                                               if config.get("initialization", "published") == "scratch" else
                                               "same published policy/discriminator; fresh optimizers/AMP statistics"),
                                           "clock_includes_world_model": True,
                                           "algorithm": "unchanged upstream PPO + optional short model-gradient auxiliary"})
    try:
        runner.train()
        if config.get("continuation", {}).get("prepare_only"):
            result = {"status": "prepared", "updates": 0,
                      "shared_warmup_checkpoint": config["continuation"]["shared_warmup_checkpoint"]}
            write_json(output / "result.json", result)
            write_json(output / "status.json", result)
            return result
        # Always save the actual last update, including time-budget truncation.
        if not (output / "model_{:06d}.pth".format(experiment.completed)).exists():
            runner.recorder.save({"model": runner.model.state_dict(),
                                  "discriminator": runner.discriminator.state_dict()}, experiment.completed)
        synchronize(device)
        if experiment.monitor is not None:
            latest = json.loads((output / "latest.json").read_text())["checkpoint"]
            experiment.monitor.final_evaluation(Path(latest))
        result = {**comparison_context(config), "status": "complete", "group": group, "updates": experiment.completed,
                  "initialization": "checkpoint_continuation" if config.get("continuation") else config.get("initialization", "published"),
                  "training_scenario": config.get("training_scenario", "rolling"),
                  "physical_transitions": experiment.steps, "elapsed_seconds": experiment.training_elapsed(),
                  "wall_elapsed_seconds": time.perf_counter()-started,
                  "evaluation_seconds": experiment.evaluation_seconds,
                  "stopped_by_time_budget": (experiment.training_elapsed() >= config["max_training_seconds"]
                                              and not (experiment.monitor and experiment.monitor.confirmed)),
                  "author_targets_confirmed": bool(experiment.monitor and experiment.monitor.confirmed),
                  "auxiliary_updates": (experiment.assistant.accepted_updates - getattr(experiment, "initial_auxiliary_updates", 0))
                      if experiment.assistant else 0,
                  "peak_torch_allocated_bytes": torch.cuda.max_memory_allocated(device) if str(device).startswith("cuda") else None}
        if config.get("continuation", {}).get("report_global_steps"):
            result.update(global_update=experiment.source_iteration + experiment.completed,
                          cumulative_training_seconds=experiment.source_training_seconds + experiment.training_elapsed(),
                          cumulative_physical_transitions=experiment.source_physical_transitions + experiment.steps)
        write_json(output / "result.json", result)
        write_json(output / "status.json", result)
        return result
    except BaseException as error:
        write_json(output / "status.json", {"status": "failed", "group": group,
                                            "error": str(error), "updates": experiment.completed})
        raise
    finally:
        # Each command runs in its own worker. Preview 4's explicit destroy_sim
        # can deadlock with live articulation tensor views on newer hosts.
        # Retain the simulation until process exit; the OS releases resources.
        Recorder.active = None


def evaluate(config, checkpoint, output, device, evaluation_speed=None):
    output = Path(output).resolve()
    if output.exists():
        raise RuntimeError("Evaluation output already exists: " + str(output))
    checkpoint = Path(checkpoint).resolve()
    _, upstream_env, model_module, wrapper_class, _, original = import_upstream()
    cfg = scenario_config(original, config, config["evaluation_seed"], config["evaluation_envs"], device)
    output.mkdir(parents=True)
    trials = []
    # One simulator per worker; reset trials between speeds. Physical parameters
    # are fixed, so this retains identical conditions and avoids SDK teardown
    # deadlocks with live tensor views between evaluation conditions.
    seed_all(config["evaluation_seed"])
    speeds = config["speeds_m_s"] if evaluation_speed is None else [evaluation_speed]
    if any(speed not in config["speeds_m_s"] for speed in speeds):
        raise ValueError("Requested evaluation speed is not in the configured protocol")
    env_class = make_environment_class(upstream_env.T1, config, evaluation_speed=speeds[0])
    env = wrapper_class(env_class(copy.deepcopy(cfg)), cfg["runner"]["num_stack"])
    # Match the published Runner's environment-before-policy initialization.
    model, checkpoint_data = validate_checkpoint(model_module, cfg, checkpoint, device)
    training = checkpoint_data.get("experiment")
    del checkpoint_data
    model.eval()
    for speed in speeds:
        speed_index = config["speeds_m_s"].index(speed)
        env.evaluation_speed = speed
        count = config["trials_per_speed"]
        for offset in range(0, count, env.num_envs):
            seed_all(config["evaluation_seed"] + speed_index*100000 + offset)
            env.scenario_rng.manual_seed(config["evaluation_seed"] + speed_index*100000 + offset)
            env.reset_buf[:] = True
            env.ball_out_buf[:] = False
            env.time_out_buf[:] = False
            obs, infos = env.reset()
            history = infos["stacked_obs"]
            active_count = min(env.num_envs, count-offset)
            finished = torch.arange(env.num_envs, device=device) >= active_count
            for _ in range(int(config["episode_seconds"]/env.dt) + 2):
                with torch.no_grad():
                    action = model(obs, history)
                    if not torch.isfinite(action).all():
                        raise FloatingPointError("Non-finite evaluation action")
                    obs, _, _, infos = env.step(action)
                    history = infos["stacked_obs"]
                event = env.latest_event
                newly_done = event["done"] & ~finished
                for index in newly_done.nonzero(as_tuple=False).flatten().tolist():
                    kick = bool(event["kick"][index])
                    trials.append({"trial_id": "{}:{}".format(speed_index, offset+index),
                                   "speed_m_s": speed, "kick": kick,
                                   "kick_time_s": float(event["kick_time"][index]) if kick else None,
                                   "goal": bool(event["goal"][index]),
                                   "goal_crossed": bool(event["goal_crossed"][index]),
                                   "fall": bool(event["fall"][index]), "timeout": bool(event["timeout"][index])})
                finished |= newly_done
                if finished.all():
                    break
            if not finished.all():
                raise RuntimeError("Evaluation exceeded its declared horizon without terminal results")
            write_json(output / "trials.json", trials)
    result = {"status": "complete", "checkpoint": str(checkpoint), "checkpoint_sha256": sha256(checkpoint),
              "checkpoint_training": training,
              "evaluated_speeds_m_s": speeds,
              "configuration": config, "summary": summarize_trials(trials),
              "protocol": "local rolling-v1; not an exact reproduction of the unpublished author evaluator",
              "kick_definition": "ball horizontal contact impulse >= configured threshold while foot is nearby; contact proxy",
              "goal_definition": "upstream success: goal region occupied for 50 control steps",
              "kick_time_definition": "mean over trials with a detected kick; failures are excluded and counted separately"}
    write_json(output / "result.json", result)
    return result

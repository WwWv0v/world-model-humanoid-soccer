"""Record actual policy rollouts for a transparent/solid visual comparison."""
from __future__ import annotations

import json
from pathlib import Path

from .runtime import (import_upstream, seed_all, validate_checkpoint,
                      scenario_config, make_environment_class)
import numpy as np
import torch

from .common import sha256, write_json
from .continuation import digest_tree


def pose(env, count=None):
    count = env.num_envs if count is None else count
    root = env.root_states[:count, 0, :7].clone()
    ball = env.root_states[:count, 1, :7].clone()
    root[:, :3] -= env.env_origins[:count]
    ball[:, :3] -= env.env_origins[:count]
    return {"root": root, "ball": ball, "joints": env.dof_pos[:count].clone()}


@torch.inference_mode()
def record(config, checkpoint, output, device="cpu", speed=0., seconds=12., num_envs=4, record_trials=4):
    output = Path(output).resolve()
    checkpoint = Path(checkpoint).resolve()
    if output.exists():
        raise RuntimeError("Recording output already exists: " + str(output))
    torch.set_num_threads(2)
    saved_trials = min(num_envs, record_trials)
    if saved_trials < 1:
        raise ValueError("At least one visual trial is required")
    _, upstream_env, model_module, wrapper, _, original = import_upstream()
    cfg = scenario_config(original, config, config["evaluation_seed"], num_envs, device)
    base = make_environment_class(upstream_env.T1, config, evaluation_speed=speed)

    class RecordingT1(base):
        def _check_termination(self):
            super()._check_termination()
            # Upstream resets terminated actors inside step(). Capture before
            # that reset so the viewer never conceals a fall or a missed shot.
            self.recorded_pre_reset_pose = pose(self, saved_trials)

    seed_all(config["evaluation_seed"])
    env = wrapper(RecordingT1(cfg), cfg["runner"]["num_stack"])
    model, payload = validate_checkpoint(model_module, cfg, checkpoint, device)
    source = payload.get("experiment", {})
    del payload
    model.eval()
    speed_index = config["speeds_m_s"].index(speed)
    seed = config["evaluation_seed"] + speed_index * 100000
    seed_all(seed)
    env.scenario_rng.manual_seed(seed)
    env.reset_buf[:] = True
    env.ball_out_buf[:] = False
    env.time_out_buf[:] = False
    obs, info = env.reset()
    history = info["stacked_obs"]
    current = pose(env, saved_trials)
    initial_digest = digest_tree({**current, "obs": obs, "history": history})
    # Include all small per-environment physical randomization tensors exposed
    # by the original task; policy weights deliberately do not enter this hash.
    physical = {k: v for k, v in vars(env.env).items() if isinstance(v, torch.Tensor)
                and any(s in k for s in ("stiffness", "damping", "mass", "friction", "offset", "restitution"))}
    physical_digest = digest_tree(physical)
    frames = {k: [v.cpu().numpy().copy()] for k, v in current.items()}
    finished = torch.zeros(saved_trials, dtype=torch.bool, device=device)
    events = [{"done": False, "goal": False, "fall": False, "kick_time_s": None,
               "terminal_seconds": None} for _ in range(saved_trials)]
    for tick in range(round(seconds / env.dt)):
        action = model(obs, history)
        if not torch.isfinite(action).all():
            raise FloatingPointError("Non-finite recorded policy action")
        obs, _, _, info = env.step(action)
        history = info["stacked_obs"]
        before_reset = env.recorded_pre_reset_pose
        for key in current:
            current[key][~finished] = before_reset[key][~finished]
            frames[key].append(current[key].cpu().numpy().copy())
        event = env.latest_event
        for i in (~finished).nonzero(as_tuple=False).flatten().tolist():
            kick = bool(event["kick"][i])
            events[i]["kick_time_s"] = float(event["kick_time"][i]) if kick else None
        new = event["done"][:saved_trials] & ~finished
        for i in new.nonzero(as_tuple=False).flatten().tolist():
            events[i].update(done=True, goal=bool(event["goal"][i]), fall=bool(event["fall"][i]),
                             terminal_seconds=(tick + 1) * env.dt)
        finished |= new
        if finished.all():
            break
    output.mkdir(parents=True)
    arrays = {k: np.stack(v) for k, v in frames.items()}
    np.savez_compressed(str(output / "trajectory.npz"), **arrays)
    result = {"status": "complete", "checkpoint": str(checkpoint), "checkpoint_sha256": sha256(checkpoint),
        "source_global_update": source.get("cumulative_iteration", source.get("iteration")),
        "speed_m_s": speed, "seed": seed, "dt": env.dt, "frames": len(frames["root"]),
        "num_trials": saved_trials, "simulation_envs": num_envs,
        "recorded_env_indices": list(range(saved_trials)),
        "joint_names": list(env.dof_names), "events": events,
        "initial_state_observation_sha256": initial_digest, "physics_tensors_sha256": physical_digest,
        "backend": "Isaac Gym Preview 4 / CPU PhysX" if device == "cpu" else "Isaac Gym / GPU PhysX",
        "purpose": "qualitative motion replay; not the official GPU success-rate evaluation",
        "terminal_pose_frozen_before_auto_reset": True}
    write_json(output / "result.json", result)
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return result

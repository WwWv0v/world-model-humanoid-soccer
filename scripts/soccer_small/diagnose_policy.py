"""Read-only physics probe of balance, action scale and termination causes.

This is a diagnostic, not a replacement for the frozen benchmark evaluator.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

from .runtime import (import_upstream, seed_all, validate_checkpoint)
import torch

from .common import load_config, write_json
from .environment import scenario_config, make_environment_class


def probe(config, checkpoint, output, seconds=6.):
    if Path(output).exists():
        raise RuntimeError("Refusing an existing diagnostic output")
    _, upstream_env, model_module, wrapper_class, _, original = import_upstream()
    cfg = scenario_config(original, config, config["evaluation_seed"], 4, "cpu")
    base = make_environment_class(upstream_env.T1, config, evaluation_speed=0.)

    class Instrumented(base):
        def _check_termination(self):
            super()._check_termination()
            height = self.base_pos[:, 2] - self.terrain.terrain_heights(self.base_pos[:, :2] + self.env_origins[:, :2])
            velocity = self.root_states[:, 0, 7:13].square().sum(-1)
            bounds = ((self.root_states[:, 0, 0] < -.9*self.terrain.border_size)
                      | (self.root_states[:, 0, 0] > self.terrain.env_width+.9*self.terrain.border_size)
                      | (self.root_states[:, 0, 1] < -.9*self.terrain.border_size)
                      | (self.root_states[:, 0, 1] > self.terrain.env_length+.9*self.terrain.border_size))
            self.diagnostic = {"done": self.reset_buf.clone(), "height": height.clone(),
                               "velocity_squared": velocity.clone(), "outside_terrain": bounds.clone(),
                               "height_trigger": height < cfg["rewards"]["terminate_height"],
                               "velocity_trigger": velocity > cfg["rewards"]["terminate_vel"],
                               "episode_steps": self.episode_length_buf.clone()}

    seed_all(config["evaluation_seed"])
    env = wrapper_class(Instrumented(copy.deepcopy(cfg)), cfg["runner"]["num_stack"])
    model = None
    if checkpoint != "zero_action":
        model, _ = validate_checkpoint(model_module, cfg, Path(checkpoint).resolve(), "cpu")
        model.eval()
    seed_all(config["evaluation_seed"])
    obs, infos = env.reset()
    history = infos["stacked_obs"]
    active = torch.ones(4, dtype=torch.bool)
    events, frames = [], []
    initial_obs = obs.tolist()
    for step in range(int(seconds/env.dt)):
        with torch.no_grad():
            action = model(obs, history) if model is not None else torch.zeros(4, cfg["env"]["num_actions"])
            active_actions = action[active]
            if step < 5 or step % 25 == 0:
                frames.append({"control_step": step, "active_environments": int(active.sum()),
                               "mean_abs_action": float(active_actions.abs().mean()),
                               "max_abs_action": float(active_actions.abs().max()),
                               "clipped_fraction": float((active_actions.abs() > 1).float().mean())})
            obs, _, _, infos = env.step(action)
            history = infos["stacked_obs"]
        event = env.diagnostic
        done = event["done"] & active
        for i in done.nonzero(as_tuple=False).flatten().tolist():
            events.append({"environment": i, "terminal_time_s": float(event["episode_steps"][i]*env.dt),
                           "fall": bool(env.latest_event["fall"][i]),
                           **{k: (bool(event[k][i]) if event[k].dtype == torch.bool else float(event[k][i]))
                              for k in ("height", "velocity_squared", "outside_terrain", "height_trigger", "velocity_trigger")}})
        active &= ~done
        if not active.any():
            break
    for i in active.nonzero(as_tuple=False).flatten().tolist():
        events.append({"environment": i, "survived_probe_seconds": seconds, "fall": False})
    result = {"checkpoint": str(checkpoint), "diagnostic_only": True, "device": "cpu", "environments": 4,
              "max_seconds": seconds, "events": events, "frames": frames, "initial_observations": initial_obs}
    write_json(output, result)
    print(json.dumps({k: result[k] for k in ("checkpoint", "events", "frames")}, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=6.)
    args = parser.parse_args()
    probe(load_config(args.config), args.checkpoint, args.output, args.seconds)

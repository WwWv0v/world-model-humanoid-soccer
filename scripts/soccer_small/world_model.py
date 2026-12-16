"""Short differentiable physical rollouts as a conservative PPO auxiliary."""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from .dynamics import (STATE_DIM, CONTEXT_DIM, state_scale, context_scale,
                       auxiliary_reward)


class Ring:
    def __init__(self, capacity, device):
        self.capacity, self.device = capacity, device
        self.data, self.size, self.cursor = {}, 0, 0

    def add(self, batch):
        n = len(next(iter(batch.values())))
        if n == 0:
            return
        if any(len(v) != n for v in batch.values()):
            raise ValueError("inconsistent replay batch")
        if n > self.capacity:
            batch = {k: v[-self.capacity:] for k, v in batch.items()}
            n = self.capacity
        if not self.data:
            self.data = {k: torch.empty((self.capacity,) + tuple(v.shape[1:]), device=self.device, dtype=v.dtype)
                         for k, v in batch.items()}
        if set(batch) != set(self.data):
            raise ValueError("replay fields changed")
        indices = (torch.arange(n, device=self.device) + self.cursor) % self.capacity
        for key, value in batch.items():
            self.data[key][indices] = value.detach()
        self.cursor = (self.cursor + n) % self.capacity
        self.size = min(self.size + n, self.capacity)

    def sample(self, n, generator):
        if not self.size:
            raise RuntimeError("empty replay")
        indices = torch.randint(self.size, (n,), device=self.device, generator=generator)
        return {k: v[indices] for k, v in self.data.items()}

    def state_dict(self):
        return {"capacity": self.capacity, "size": self.size, "cursor": self.cursor,
                "data": {k: v[:self.size].cpu() for k, v in self.data.items()}}

    def load_state_dict(self, saved):
        if saved["capacity"] != self.capacity or not 0 <= saved["size"] <= self.capacity:
            raise ValueError("Replay capacity/size mismatch")
        self.size, self.cursor = saved["size"], saved["cursor"]
        self.data = {}
        for key, value in saved["data"].items():
            if len(value) != self.size:
                raise ValueError("Replay field length mismatch")
            self.data[key] = torch.empty((self.capacity,) + tuple(value.shape[1:]),
                                         dtype=value.dtype, device=self.device)
            self.data[key][:self.size].copy_(value)


class WorldModel(nn.Module):
    def __init__(self, hidden=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(STATE_DIM + CONTEXT_DIM + 15, hidden), nn.SiLU(),
                                 nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, STATE_DIM))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.register_buffer("state_scale", state_scale("cpu"))
        self.register_buffer("context_scale", context_scale("cpu"))

    def delta(self, state, action, ctx):
        return self.net(torch.cat((state/self.state_scale, action, ctx/self.context_scale), -1))

    def step(self, state, action, ctx, action_scale=1.):
        predicted = state + self.delta(state, action, ctx) * self.state_scale
        # Quaternion constraints and known controller state are analytic.
        return torch.cat((predicted[:, :3], F.normalize(predicted[:, 3:7], dim=-1),
                          predicted[:, 7:46], F.normalize(predicted[:, 46:50], dim=-1),
                          predicted[:, 50:56], ctx[:, :15] + action_scale*action,
                          state[:, 71:72], predicted[:, 72:73].clamp(0, 1)), -1)


class ModelAssistant:
    def __init__(self, cfg, simulator_cfg, sensors, device, seed):
        self.cfg, self.simulator_cfg, self.sensors, self.device = cfg, simulator_cfg, sensors, device
        self.seed = seed
        self.generator = torch.Generator(device=device).manual_seed(seed + 9001)
        cuda_devices = [torch.device(device).index or 0] if str(device).startswith("cuda") else []
        # A candidate-only model must not advance the simulator/PPO RNG stream.
        with torch.random.fork_rng(devices=cuda_devices):
            torch.manual_seed(seed + 9001)
            self.model = WorldModel(cfg["hidden"]).to(device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=cfg["learning_rate"])
        self.replay = Ring(cfg["replay_capacity"], device)
        self.holdout = Ring(max(1024, cfg["minimum_holdout"]), device)
        self.starts = Ring(cfg["start_capacity"], device)
        self.transition_count = 0
        self.accepted_updates = 0

    @torch.no_grad()
    def collect(self, before, action, after, done):
        valid = ~done & torch.isfinite(before["state"]).all(-1) & torch.isfinite(after).all(-1)
        ids = valid.nonzero(as_tuple=False).flatten()
        if not len(ids):
            return
        rows = {"state": before["state"][ids], "action": action[ids],
                "next_state": after[ids], "context": before["context"][ids]}
        split = (torch.arange(len(ids), device=self.device) + self.transition_count) % 10 == 0
        self.transition_count += len(ids)
        self.replay.add({k: v[~split] for k, v in rows.items()})
        self.holdout.add({k: v[split] for k, v in rows.items()})
        # Use only training transitions as rollout starts. Held-out examples
        # cannot affect either world-model fitting or auxiliary policy updates.
        ids = ids[~split]
        if not len(ids):
            return
        permutation = torch.randperm(len(ids), device=self.device, generator=self.generator)
        ids = ids[permutation[:self.cfg["starts_per_step"]]]
        self.starts.add({key: value[ids] for key, value in before.items()})

    def update(self, iteration, policy):
        stats = {"wm/accepted_updates": self.accepted_updates}
        if self.replay.size < self.cfg["batch_size"]:
            return stats
        losses = []
        for _ in range(self.cfg["updates_per_iteration"]):
            b = self.replay.sample(self.cfg["batch_size"], self.generator)
            target = (b["next_state"] - b["state"]) / self.model.state_scale
            loss = F.mse_loss(self.model.delta(b["state"], b["action"], b["context"]), target)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite world-model loss")
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = nn.utils.clip_grad_norm_(self.model.parameters(), 1.)
            if not torch.isfinite(norm):
                raise FloatingPointError("Non-finite world-model gradient")
            self.optimizer.step()
            losses.append(loss.item())
        stats["wm/train_loss"] = sum(losses) / len(losses)
        if self.holdout.size < self.cfg["minimum_holdout"]:
            return stats
        b = self.holdout.sample(self.cfg["batch_size"], self.generator)
        with torch.no_grad():
            target = (b["next_state"] - b["state"]) / self.model.state_scale
            prediction = self.model.delta(b["state"], b["action"], b["context"])
            validation = F.mse_loss(prediction, target).item()
            persistence = target.square().mean().item()
            next_state = self.model.step(b["state"], b["action"], b["context"])
            ball_error = (next_state[:, 43:46] - b["next_state"][:, 43:46]).square().sum(-1).mean().sqrt().item()
            # Ball position/velocity must also beat persistence; aggregate
            # joint prediction alone is not enough to unlock ball control.
            ball_validation = (prediction[:, 43:56] - target[:, 43:56]).square().mean().item()
            ball_persistence = target[:, 43:56].square().mean().item()
        stats.update({"wm/holdout_loss": validation, "wm/persistence_loss": persistence,
                      "wm/ball_position_rmse_m": ball_error,
                      "wm/ball_holdout_loss": ball_validation, "wm/ball_persistence_loss": ball_persistence})
        eligible = (iteration + 1 >= self.cfg["warmup_iterations"]
                    and validation < persistence and ball_validation < ball_persistence
                    and self.starts.size >= self.cfg["policy_batch"])
        stats["wm/auxiliary_eligible"] = int(eligible)
        stats["wm/auxiliary_enabled"] = int(self.cfg.get("auxiliary_enabled", True))
        if eligible and self.cfg.get("auxiliary_enabled", True):
            if self.cfg.get("isolate_auxiliary_sampling", False):
                fitting_rng = self.generator.get_state()
                self.generator.manual_seed(self.seed + 19001 + iteration)
                try:
                    stats.update(self.assist(policy))
                finally:
                    self.generator.set_state(fitting_rng)
            else:
                stats.update(self.assist(policy))
        elif eligible:
            stats["wm/auxiliary_accepted"] = 0
        stats["wm/accepted_updates"] = self.accepted_updates
        return stats

    def imagination_starts(self):
        return self.starts.sample(self.cfg["policy_batch"], self.generator)

    def imagined_return(self, policy, b):
        state, ctx, hist, obs = b["state"], b["context"], b["history"], b["obs"]
        queue, phase = b["queue"], b["phase"]
        previous_action = obs[:, 43:58]
        objective = state.new_zeros(len(state))
        alive = torch.ones_like(objective)
        gamma = self.simulator_cfg["algorithm"]["gamma"]
        for step in range(self.cfg["horizon"]):
            distribution, _ = policy.act(obs, hist)
            raw_action = distribution.loc
            action = raw_action.clamp(-1., 1.)
            next_state = self.model.step(state, action, ctx, self.simulator_cfg["control"]["action_scale"])
            reward = auxiliary_reward(state, next_state, action, previous_action, self.simulator_cfg)
            objective = objective + (gamma**step) * alive * reward
            alive = alive * ((next_state[:, 2] > self.simulator_cfg["rewards"]["terminate_height"])
                              & (next_state[:, 7:13].square().sum(-1) < self.simulator_cfg["rewards"]["terminate_vel"])).float().detach()
            phase = phase + 1
            obs, critic_obs, queue = self.sensors.next(next_state, action, ctx, queue, phase, b["base_mass"], self.generator)
            hist = torch.cat((obs[:, None], hist[:, :-1]), 1)
            state, previous_action = next_state, action
        weights = state.new_tensor(self.simulator_cfg["algorithm"]["advantage_coef"])
        objective = objective + gamma**self.cfg["horizon"] * alive * (policy.est_values(critic_obs)*weights).sum(-1)
        return objective, {}

    def assist(self, policy):
        b = self.imagination_starts()
        verification = self.starts.sample(self.cfg["policy_batch"], self.generator)
        parameters = list(policy.actor.parameters()) + list(policy.encoder.parameters())
        saved = [p.detach().clone() for p in parameters]
        with torch.no_grad():
            anchor, _ = policy.act(verification["obs"], verification["history"])
            anchor_mean, anchor_std = anchor.loc.clone(), anchor.scale.clone()
        frozen = list(self.model.parameters()) + list(policy.critics.parameters())
        previous_flags = [p.requires_grad for p in frozen]
        for p in frozen:
            p.requires_grad_(False)
        try:
            objective, diagnostics = self.imagined_return(policy, b)
            check, _ = policy.act(verification["obs"], verification["history"])
            anchor_loss = ((check.loc - anchor_mean)/anchor_std).square().mean()
            loss = -objective.mean() + self.cfg["anchor_coefficient"]*anchor_loss
            gradients = torch.autograd.grad(loss, parameters, allow_unused=False)
            total_norm = torch.stack([g.square().sum() for g in gradients]).sum().sqrt()
            if not torch.isfinite(total_norm):
                raise FloatingPointError("Non-finite auxiliary policy gradient")
            clip = min(1., 1./max(total_norm.item(), 1e-12))
            accepted, measured_kl = False, 0.
            for backtrack in range(8):
                rate = self.cfg["policy_learning_rate"] * .5**backtrack
                with torch.no_grad():
                    for p, original, grad in zip(parameters, saved, gradients):
                        p.copy_(original - rate*clip*grad)
                    candidate, _ = policy.act(verification["obs"], verification["history"])
                    measured_kl = (.5*((candidate.loc-anchor_mean)/anchor_std).square().sum(-1)).mean().item()
                if torch.isfinite(torch.tensor(measured_kl)) and measured_kl <= self.cfg["max_auxiliary_kl"]:
                    accepted = True
                    self.accepted_updates += 1
                    break
            if not accepted:
                with torch.no_grad():
                    for p, original in zip(parameters, saved):
                        p.copy_(original)
            return {**diagnostics, "wm/auxiliary_loss": loss.item(), "wm/auxiliary_grad_norm": total_norm.item(),
                    "wm/auxiliary_kl": measured_kl, "wm/auxiliary_accepted": int(accepted)}
        finally:
            for p, flag in zip(frozen, previous_flags):
                p.requires_grad_(flag)

    def state_dict(self):
        return {"model": self.model.state_dict(), "optimizer": self.optimizer.state_dict(),
                "generator": self.generator.get_state(), "transition_count": self.transition_count,
                "accepted_updates": self.accepted_updates,
                "replay": self.replay.state_dict(), "holdout": self.holdout.state_dict(),
                "starts": self.starts.state_dict()}

    def load_state_dict(self, saved):
        self.model.load_state_dict(saved["model"], strict=True)
        self.optimizer.load_state_dict(saved["optimizer"])
        self.generator.set_state(saved["generator"].cpu())
        self.transition_count = saved["transition_count"]
        self.accepted_updates = saved["accepted_updates"]
        for key in ("replay", "holdout", "starts"):
            getattr(self, key).load_state_dict(saved[key])

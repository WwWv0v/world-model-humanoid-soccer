"""Contact-aware model fitting and differentiable rewards, using the base KL guard."""

import torch
from .. import world_model as wm
from .expert import ContactModel
from .sequence import fit_loss, sample_pairs, batch
from .shot import shot_quality, feet_gap, lengths, lookback, priority_batch


class SequenceAssistant(wm.ModelAssistant):
    def activate(self):
        self.kind = self.cfg["contact_variant"]
        self.priority = self.kind in ("B", "D", "E")
        self.shaping = self.kind in ("C", "D", "E")
        self.roll = []
        self.pick_rng = torch.Generator(device=self.device).manual_seed(88037)
        if self.kind not in ("A", "B", "C", "D", "E"):
            raise ValueError("Unknown contact variant")
        # Only the new head is initialized. Preserve optimizer moments for the backbone.
        with torch.random.fork_rng(devices=[0] if str(self.device).startswith("cuda") else []):
            torch.manual_seed(211)
            m = ContactModel(self.model).to(self.device)
        old = self.optimizer.state_dict()
        self.model = m
        self.optimizer = torch.optim.Adam(m.net.parameters(), lr=self.cfg["learning_rate"])
        self.optimizer.load_state_dict(old)
        self.optimizer.add_param_group({"params": list(m.impulse.parameters())})
        self.samples = []
        self.seqrng = torch.Generator(device=self.device).manual_seed(49223)
        self.valrng = torch.Generator(device=self.device).manual_seed(70673)
        # Hold out whole slots from the new fitting windows and imagined starts.
        self.slotmask = torch.arange(4096, device=self.device) % 10 != 0
        self.starts = wm.Ring(self.cfg["start_capacity"], self.device)
        self.long_steps = 0

    @torch.no_grad()
    def collect_step(self, before, action, after, invalid, hit):
        valid = (~invalid.bool()) & torch.isfinite(before["state"]).all(-1) & torch.isfinite(after).all(-1)
        if self.priority:
            self.roll.append(before)
        self.samples.append((before["state"], action.clone(), before["context"], valid, hit & valid, after))
        self.transition_count += int(valid.sum())
        ids = (valid & self.slotmask).nonzero().flatten()
        if len(ids):
            perm = torch.randperm(len(ids), generator=self.generator, device=self.device)
            sub = ids[perm[: self.cfg["starts_per_step"]]]
            self.starts.add({k: v[sub] for k, v in before.items()})

        if self.priority and len(self.samples) == 24:
            # Select only 16 rows before PPO allocates its backward pass.
            x, _, _, v, h, y = map(lambda col: torch.stack(col, 1), zip(*self.samples))
            v[:, :-1] &= (y[:, :-1] == x[:, 1:]).all(-1)
            pools = lookback(v, h, self.slotmask)
            self.chosen = {k: w.new_empty((32,) + w.shape[1:]) for k, w in before.items()}
            self.pick_counts = priority_batch(self.chosen, self.roll, pools, self.pick_rng)
            self.roll.clear()

    def windows(self):
        if len(self.samples) != 24:
            raise RuntimeError("Expected a 24-step physical rollout")
        state, action, ctx, valid, hit, after = map(lambda col: torch.stack(col, 1), zip(*self.samples))
        self.samples.clear()
        # A discontinuity, invalid intervention or reset must never appear inside a sampled window.
        valid[:, :-1] &= (after[:, :-1] == state[:, 1:]).all(-1)
        state = torch.cat((state, after[:, -1:]), 1)
        eligible = valid.unfold(1, 8, 1).all(-1) & self.slotmask[:, None]
        pool = eligible.nonzero()
        strikes = (eligible & hit.unfold(1, 8, 1).any(-1)).nonzero()
        hold = (valid.unfold(1, 16, 1).all(-1) & ~self.slotmask[:, None]).nonzero()
        one = (valid & ~self.slotmask[:, None]).nonzero()

        return state, action, ctx, pool, strikes, hold, one

    def update(self, iteration, policy):
        x, a, c, idx, hits, held, one = self.windows()
        if len(idx) < 128 or len(one) < 256:
            return {
                "seq/no_fresh_window": 1,
                "seq/fit_windows": len(idx),
                "seq/impact_windows": len(hits),
                "wm/auxiliary_enabled": 1,
                "wm/auxiliary_eligible": 0,
                "wm/auxiliary_accepted": 0,
                "wm/accepted_updates": self.accepted_updates,
            }
        losses = []
        for j in range(self.cfg["updates_per_iteration"]):
            pairs = sample_pairs(idx, hits, self.seqrng)
            xx, aa, cc = batch(x, a, c, pairs)
            loss = fit_loss(self.model, xx, aa, cc)
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0, error_if_nonfinite=True)
            self.optimizer.step()
            losses.append(loss.detach())

        def choose(pairs):
            return pairs[torch.randint(len(pairs), (128,), device=self.device, generator=self.valrng)]

        with torch.no_grad():
            xx, aa, cc = batch(x, a, c, choose(one), 1)
            target = (xx[:, 1] - xx[:, 0]) / self.model.state_scale
            pred = self.model.delta(xx[:, 0], aa[:, 0], cc[:, 0])
            err = (pred - target).square()
            persist = target.square()
            stats = {
                "wm/train_loss": float(torch.stack(losses).mean()),
                "wm/holdout_loss": float(err.mean()),
                "wm/persistence_loss": float(persist.mean()),
                "wm/ball_holdout_loss": float(err[:, 43:56].mean()),
                "wm/ball_persistence_loss": float(persist[:, 43:56].mean()),
                "wm/ball_position_rmse_m": float((err[:, 43:46] * 49).sum(1).mean().sqrt()),
                "seq/fit_windows": len(idx),
                "seq/impact_windows": len(hits),
                "seq/valid16": len(held),
                "seq/impact_quota": 32 if len(hits) else 0,
            }
            ok = (
                stats["wm/holdout_loss"] < stats["wm/persistence_loss"]
                and stats["wm/ball_holdout_loss"] < stats["wm/ball_persistence_loss"]
                and self.starts.size >= 32
            )
            horizon = 4
            if len(held) >= 128:
                vx, va, vc = batch(x, a, c, choose(held), 16)
                y = vx[:, 0]
                for t in range(16):
                    y = self.model.step(y, va[:, t], vc[:, t])

                def rms(q):
                    return float((q - vx[:, 16, 43:45]).square().sum(-1).mean().sqrt())

                rm = rms(y[:, 43:45])
                base = rms(vx[:, 0, 43:45])
                stats.update({"seq/rmse16": rm, "seq/static16": base})

        stats.update(
            {
                "wm/auxiliary_eligible": int(ok),
                "wm/auxiliary_enabled": 1,
                "seq/h": horizon,
                "wm/auxiliary_accepted": 0,
            }
        )
        if ok:
            # Keep fit, validation and policy sampling independent of realized horizon.
            prev = self.generator.get_state()
            self.generator.manual_seed(self.seed + 19001 + iteration)
            try:
                stats.update(self.assist(policy))
            finally:
                self.generator.set_state(prev)
        self.long_steps += int(stats.get("shot/h16", 0) > 0 and stats["wm/auxiliary_accepted"])
        stats["wm/accepted_updates"] = self.accepted_updates
        return stats

    def imagination_starts(self):
        b = super().imagination_starts()
        if self.priority:
            counts = self.pick_counts
            for i, count in enumerate(counts):
                if not count:
                    continue
                dst = slice(16 + i * 8, 16 + i * 8 + count)
                for key in b:
                    b[key][dst] = self.chosen[key][dst]
        return b

    def imagined_return(self, policy, b):
        if self.kind == "A":
            return super().imagined_return(policy, b)
        counts = self.pick_counts if self.priority else [0, 0]
        state, ctx, hist, obs = b["state"], b["context"], b["history"], b["obs"]
        queue, phase = b["queue"], b["phase"]
        previous_action = obs[:, 43:58]
        objective = state.new_zeros(len(state))
        alive = torch.ones_like(objective)
        gamma = self.simulator_cfg["algorithm"]["gamma"]
        with torch.no_grad():
            gap = feet_gap(self.model, state)
            h = lengths(gap, self.kind == "E")
            near = (gap < 0.85).float()
            initial = shot_quality(state)
        potential = initial
        bonus = torch.zeros_like(objective)
        weights = state.new_tensor(self.simulator_cfg["algorithm"]["advantage_coef"])
        for step in range(int(h.max().item())):
            distribution, _ = policy.act(obs, hist)
            raw_action = distribution.loc
            action = raw_action.clamp(-1.0, 1.0)
            next_state = self.model.step(state, action, ctx, self.simulator_cfg["control"]["action_scale"])
            reward = wm.auxiliary_reward(state, next_state, action, previous_action, self.simulator_cfg)
            active = alive * (h > step).float()
            if self.shaping:
                score = shot_quality(next_state)
                signal = 4.0 * near * (score - potential)
                bonus = bonus + (gamma**step) * active * signal.detach()
                reward = reward + signal
                potential = score
            objective = objective + (gamma**step) * active * reward
            alive = (
                alive
                * (
                    (next_state[:, 2] > self.simulator_cfg["rewards"]["terminate_height"])
                    & (
                        next_state[:, 7:13].square().sum(-1)
                        < self.simulator_cfg["rewards"]["terminate_vel"]
                    )
                )
                .float()
                .detach()
            )
            phase = phase + 1
            obs, critic_obs, queue = self.sensors.next(
                next_state, action, ctx, queue, phase, b["base_mass"], self.generator
            )
            hist = torch.cat((obs[:, None], hist[:, :-1]), 1)
            state, previous_action = next_state, action
            if step + 1 in (4, 8, 16):
                objective = objective + gamma ** (step + 1) * alive * (h == step + 1).float() * (
                    policy.est_values(critic_obs) * weights
                ).sum(-1)
        return objective, {
            "shot/near": int(near.sum()),
            "shot/priority1": counts[0],
            "shot/priority2": counts[1],
            "shot/h4": int((h == 4).sum()),
            "shot/h8": int((h == 8).sum()),
            "shot/h16": int((h == 16).sum()),
            "shot/mean_abs_reward": float(bonus.abs().mean()),
            "shot/reward": float(bonus.mean()),
        }

    def state_dict(self):
        d = super().state_dict()
        if hasattr(self, "seqrng"):
            d["sequence"] = dict(
                variant=self.kind,
                fit_rng=self.seqrng.get_state(),
                pick_rng=self.pick_rng.get_state(),
                val_rng=self.valrng.get_state(),
                long_steps=self.long_steps,
            )
        return d

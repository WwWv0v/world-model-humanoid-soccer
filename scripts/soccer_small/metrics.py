"""Per-update step rewards and completed-episode statistics."""
import torch


class EpisodeStatistics:
    def __init__(self):
        self.returns = self.steps = None
        self.window = None

    @torch.no_grad()
    def record(self, done, info, finish_update):
        reward = info["reward"]
        if self.returns is None:
            self.returns = torch.zeros_like(reward)
            self.steps = torch.zeros_like(reward)
        if self.window is None:
            self.window = torch.zeros(7, device=reward.device)
            self.control_steps = 0
        self.returns += reward
        self.steps += 1
        self.window[0] += reward.mean()
        self.window[1] += self.returns[done].sum()
        self.window[2] += self.steps[done].sum()
        self.window[3] += done.sum()
        self.window[4] += info["fall_rate"].sum()
        self.window[5] += info["success_rate"].sum()
        self.window[6] += reward.numel()
        self.control_steps += 1
        self.returns[done] = 0
        self.steps[done] = 0
        if not finish_update:
            return None
        mean_sum, returns, steps, count, falls, successes, transitions = self.window.tolist()
        result = {"train/mean_step_reward": mean_sum/self.control_steps,
                  "train/completed_episodes": count, "train/falls_per_transition": falls/transitions,
                  "train/successes_per_transition": successes/transitions}
        if count:
            result.update({"train/episode_return": returns/count,
                           "train/episode_length_steps": steps/count,
                           "train/episode_fall_fraction": falls/count})
        self.window = None
        return result

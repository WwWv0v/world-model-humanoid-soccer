"""Eight-step autoregressive contact fitting on contiguous physical transitions."""

import torch


def fit_loss(model, x, a, c):
    # x: [B,9,D], a,c: [B,8,D]. No future ground truth is used as input for k>1.
    y = x[:, 0]
    losses = []
    for t in range(8):
        y = model.step(y, a[:, t], c[:, t])
        # Deterministic targets and quaternion normalization handled by step.
        losses.append(((y - x[:, t + 1]) / model.state_scale).square().mean() / (t + 1))
    return torch.stack(losses).mean()


def sample_pairs(idx, hit, rng, bs=128):
    def draw(table, size):
        return table[torch.randint(len(table), (size,), generator=rng, device=table.device)]

    n = bs // 4 if len(hit) > 0 else 0
    regular = draw(idx, bs)
    if n:
        regular[-n:] = draw(hit, n)
    return regular


def batch(x, a, c, pairs, k=8):
    i = pairs[:, 0, None]
    t = pairs[:, 1, None] + torch.arange(k + 1, device=x.device)
    return x[i, t], a[i, t[:, :-1]], c[i, t[:, :-1]]

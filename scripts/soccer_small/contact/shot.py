"""Training-only soccer objective and selection from completed, valid rollouts."""

import torch
from torch.nn import functional as F


def shot_quality(x):
    # Positive potential for a fast, on-target pass through the goal plane.
    p = x[:, 43:45]
    v = x[:, 50:52]
    ray = p.new_tensor([7.0, 0.0]) - p
    gap = ray[:, 0].clamp(0.0, 10.0)
    vx, vy = v.unbind(1)
    speed = (v.square().sum(1) + 0.25**2).sqrt()
    direction = (ray * v).sum(1) / (speed * (ray.square().sum(1) + 0.15**2).sqrt())
    forward = 0.15 + F.softplus(vx, beta=4)
    y = p[:, 1] + gap * vy / forward
    mouth = torch.sigmoid((1.3 - (y.square() + 0.03**2).sqrt()) / 0.25)
    # Speed factor saturates. No gradient singularity at vx=0.
    pace = torch.sigmoid((vx - 1.15) * 3)
    return pace * (0.4 * (1 + direction) / 2 + 0.6 * mouth)


def feet_gap(m, x):
    pos, _ = m.feet(x)
    return (pos - x[:, None, 43:46]).norm(dim=-1).amin(1)


def lengths(gap, phase):
    h = torch.full_like(gap, 4, dtype=torch.long)
    if phase:
        h[gap < 0.85] = 8
        h[gap < 0.35] = 16
    return h


def lookback(valid, hit, slotmask):
    # Offset is the number of complete transitions before the impact transition.
    # Do not condition actor inputs or horizon on future contact labels.
    good = valid & slotmask[:, None]
    pools = [[], []]
    for offset in range(1, 9):
        ok = good.unfold(1, offset + 1, 1).all(-1) & hit[:, offset:]
        ok &= ~hit.unfold(1, offset + 1, 1)[:, :, :offset].any(-1)
        # Exclude starts already in sustained contact.
        ij = ok.nonzero()
        pools[int(offset > 3)].append(ij)
    return [torch.cat(p, 0) for p in pools]


def priority_batch(base, history, pools, rng):
    counts = []
    # Sample windows without replacement inside each stratum.
    for i, p in enumerate(pools):
        n = min(8, len(p))
        counts.append(n)
        if not n:
            continue
        sel = p[torch.randperm(len(p), generator=rng, device=p.device)[:n]]
        env, t = sel.unbind(1)
        target = slice(16 + 8 * i, 16 + 8 * i + n)
        for key in base:
            base[key][target] = torch.stack([history[j][key][e] for e, j in zip(env.tolist(), t.tolist())])
    return counts

"""Interaction weights, exact mask budgets and contact geometry."""
import math
import torch
from .data import PARTS

GROUP = [next(k for k, group in enumerate(PARTS) if j in group) for j in range(22)]
PAIR = [a*5+b for a in GROUP for b in GROUP]


def aggregate(values, reduction):
    # Pool over joint pairs and 4-frame windows. [B,T,22,22] -> [B,L,5,5]
    b, t = values.shape[:2]
    idx = torch.tensor(PAIR, device=values.device).expand(b, t, -1)
    result = values.new_empty((b, t, 25))
    result.scatter_reduce_(2, idx, values.flatten(2), reduction, include_self=False)
    windows = result.view(b, t//4, 4, 5, 5)
    return windows.amin(2) if reduction == 'amin' else windows.amax(2)


def geometry(x, lengths, sigma=.2, eta=.5):
    p = x[..., :66].unflatten(-1, (22, 3))
    d = torch.cdist(p[:, 0], p[:, 1])
    valid = torch.arange(x.size(2), device=x.device)[None, :] < lengths[:, None]
    speed = (-30 * d.diff(dim=1, prepend=d[:, :1])).clamp(0, 1)
    s = torch.exp(-.5 * (d / sigma)**2) * (1 + eta * speed) / (1 + eta)
    pad = ~valid[..., None, None]
    scores = aggregate(s.masked_fill(pad, 0), 'amax')
    distances = aggregate(d.masked_fill(pad, 100), 'amin')
    return torch.stack([scores.amax(-1), scores.amax(-2)], 1), distances


def contact_error(distances, logits):
    prob = logits.sigmoid()
    missing = (prob > .5) * prob * ((distances - .12) / .3).clamp(0, 1)
    overlap = (1 - distances / .035).clamp(0, 1)
    e = (missing + overlap).clamp(max=1)
    return torch.stack([e.amax(-1), e.amax(-2)], 1)


def select(scores, eligible, counts):
    ranks = scores.masked_fill(~eligible, -torch.inf).flatten(1).argsort(
        descending=True).argsort().view_as(scores)
    return eligible & (ranks < counts[:, None, None, None])


def training_mask(valid, scores, reaction, strategy, rho=.8, beta=4.):
    eligible = valid.clone()
    eligible[:, 0] &= ~reaction[:, None, None]
    n = eligible.sum((1, 2, 3))
    tau = torch.rand(n.shape, device=n.device)
    m = (n * torch.cos(math.pi/2 * tau)).ceil().long().clamp_min(1)
    m = torch.where(torch.rand_like(tau) < .1, n, m)
    if strategy == 'uniform':
        scores = torch.zeros_like(scores)
    elif strategy == 'time':
        scores = scores.amax(-1, keepdim=True).expand_as(scores)
    elif strategy == 'shuffle':
        perm = torch.rand_like(scores[:, 0, :, 0]).masked_fill(~valid[:, 0, :, 0], 2).argsort(1)
        scores = scores.gather(2, perm[:, None, :, None].expand_as(scores))
    elif strategy != 'part':
        raise ValueError(strategy)
    weights = (scores * beta).masked_fill(~eligible, -torch.inf).flatten(1).softmax(1)
    weights = rho * weights + (1-rho) / n[:, None]
    # Gumbel top-k implements weighted sampling without replacement.
    key = weights.log() - torch.empty_like(weights).exponential_().log()
    return select(key.view_as(scores), eligible, m)

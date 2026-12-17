"""Motion-only tokenizer. One token per four frames and anatomical group."""
import torch
from torch import nn
from torch.nn import functional as F

from .data import PARTS, PARENTS, FEET


def part_channels(joints):
    channels = []
    for j in joints:
        for base in (0, 66):
            channels.extend(range(base + 3*j, base + 3*j + 3))
        if j:
            channels.extend(range(132 + 6*(j-1), 132 + 6*j))
        if j in FEET:
            channels.append(258 + FEET.index(j))
    return channels


class MotionVQ(nn.Module):
    def __init__(self, codes=1024, dim=64):
        super().__init__()
        self.codes = codes
        self.register_buffer('mean', torch.zeros(262))
        self.register_buffer('std', torch.ones(262))
        self.register_buffer('book', torch.zeros(codes, dim))
        self.register_buffer('sums', torch.zeros_like(self.book))
        self.register_buffer('counts', torch.zeros(codes))
        self.register_buffer('ready', torch.tensor(False))
        groups = [part_channels(joints) for joints in PARTS]
        order = torch.tensor(sum(groups, []))
        self.register_buffer('order', order)
        self.register_buffer('inverse', order.argsort())
        self.sizes = [len(g) for g in groups]
        self.enc = nn.ModuleList(nn.Sequential(
            nn.Linear(4*n, 256), nn.GELU(), nn.Linear(256, dim)
        ) for n in self.sizes)
        self.dec = nn.ModuleList(nn.Sequential(
            nn.Linear(dim, 256), nn.GELU(), nn.Linear(256, 4*n)
        ) for n in self.sizes)

    @torch.no_grad()
    def update(self, z, ids=None):
        # Persist EMA state in checkpoints, including initialization status.
        sample = z[torch.randint(len(z), (self.codes,), device=z.device)]
        sample = sample + .001 * torch.randn_like(sample)
        if ids is None:
            self.sums.copy_(sample)
            self.counts.fill_(1)
            self.ready.fill_(True)
        else:
            counts = torch.bincount(ids, minlength=self.codes)
            self.counts.lerp_(counts.float(), .01)
            self.sums.lerp_(torch.zeros_like(self.sums).index_add_(0, ids, z), .01)
            stale = self.counts < .25
            self.sums[stale] = sample[stale]
            self.counts[stale] = 1
        self.book.copy_(self.sums / self.counts[:, None])

    def encode(self, x, lengths, learn=False):
        # x [batch, persons, padded frames, 262], lengths in frames
        b, p, t, _ = x.shape
        norm = ((x - self.mean) / self.std)[..., self.order]
        z = torch.stack([layer(part.reshape(b, p, t//4, -1))
                         for layer, part in zip(self.enc, norm.split(self.sizes, -1))], 3)
        valid = torch.arange(t//4, device=x.device)[None, :] * 4 < lengths[:, None]
        valid = valid[:, None, :, None].expand(z.shape[:-1])
        flat = z.detach()[valid]
        if learn and not self.ready:
            self.update(flat)
        with torch.no_grad():
            indices = (self.book.square().sum(-1) - 2 * flat @ self.book.T).argmin(-1)
            ids = torch.zeros_like(valid, dtype=torch.long)
            ids[valid] = indices
        if not learn:
            return ids, valid
        q = self.book[ids]
        commitment = F.mse_loss(z[valid], q[valid])
        self.update(flat, indices)
        return self.reconstruct(z + (q - z).detach()), commitment, indices.unique().numel()

    def reconstruct(self, q):
        b, p, steps = q.shape[:3]
        parts = [layer(q[..., i, :]).reshape(b, p, steps*4, -1)
                 for i, layer in enumerate(self.dec)]
        return torch.cat(parts, -1)[..., self.inverse] * self.std + self.mean

    def decode(self, ids):
        return self.reconstruct(self.book[ids])

    def loss(self, x, lengths):
        y, commitment, active = self.encode(x, lengths, learn=True)
        valid = torch.arange(x.size(2), device=x.device)[None, None, :] < lengths[:, None, None]
        valid = valid.expand(x.shape[:3])
        rec = ((y - x) / self.std).abs()[valid].mean()
        a, b = [m[..., :66].unflatten(-1, (22, 3)) for m in (x, y)]
        bones = [(m - m[..., PARENTS, :]).norm(dim=-1) for m in (a, b)]
        bone = (bones[0] - bones[1]).abs()[valid].mean()
        delta = b.diff(dim=2)
        vel = (delta - a.diff(dim=2)).abs()[valid[..., 1:]].mean()
        foot = delta[..., FEET, :].norm(dim=-1) * x[:, :, :-1, -4:]
        loss = rec + .25*commitment + bone + vel + foot[valid[..., 1:]].mean()
        return loss, dict(reconstruction=rec.item(), active=active)

"""Training-only InterHuman supervision for the original three InterDist streams."""
import torch
from torch import nn
from torch.nn import functional as F


# Anatomical groups define the targets, not the spatial indices of the VQ encoder.
PARTS = ((0, 3, 6, 9, 12, 15), (13, 16, 18, 20), (14, 17, 19, 21),
         (1, 4, 7, 10), (2, 5, 8, 11))


class InteractionHead(nn.Module):
    def __init__(self, embed_dim):
        super().__init__()
        group = torch.empty(22, dtype=torch.long)
        for k, joints in enumerate(PARTS):
            group[list(joints)] = k
        self.register_buffer('pairs', (5 * group[:, None] + group).flatten(), persistent=False)
        # All five spatial slots of each motion contribute to every part-pair logit.
        # Do not change the seed consumed by the original shuffled data loader.
        with torch.random.fork_rng(devices=[]):
            self.projection = nn.Linear(2 * 5 * embed_dim, 25)

    @staticmethod
    def spatial_scores(joints):
        # Project [B,T,22] through the two stride-2 spatial pooling footprints
        # (kernel 4, padding 1) of the original InterHuman motion encoder.
        x = joints
        for _ in range(2):
            x = F.avg_pool1d(x, 4, 2, 1, count_include_pad=False)
        return x.transpose(1, 2).unflatten(-1, (-1, 4)).amax(-1)

    @torch.no_grad()
    def supervision(self, distances, valid):
        """Distances in metres, flattened in A-joint then B-joint order."""
        batch, steps = valid.shape
        d = distances[:, :4*steps].reshape(batch, 4*steps, 22, 22)
        speed = (-30 * d.diff(dim=1, prepend=d[:, :1])).clamp(0, 1)
        score = torch.exp(-0.5 * (d / 0.2).square()) * (1 + 0.5 * speed) / 1.5
        a = self.spatial_scores(score.amax(-1))
        b = self.spatial_scores(score.amax(-2))
        # Min over four frames, then over joint pairs within each body-part pair.
        nearest = d.reshape(batch, steps, 4, 484).amin(2)
        contact = d.new_zeros((batch, steps, 25))
        contact.scatter_reduce_(2, self.pairs.expand_as(nearest), nearest, 'amin',
                                include_self=False)
        return (a, b), (contact < 0.12).float()

    def forward(self, fused):
        b, _, sequence, dim = fused.shape
        motion = fused[:, :2].reshape(b, 2, sequence // 5, 5, dim)
        return self.projection(motion.transpose(1, 2).flatten(2))

    @staticmethod
    def loss(logits, targets, valid):
        return F.binary_cross_entropy_with_logits(
            logits[valid], targets[valid], pos_weight=logits.new_tensor(5.))


def interaction_mask(original, valid, scores):
    """Reallocate exactly the original valid-token budget, without replacement."""
    eligible = valid.flatten(1)
    count = original.flatten(1).sum(1, keepdim=True)
    weights = (4. * scores.flatten(1)).masked_fill(~eligible, -torch.inf).softmax(1)
    weights = 0.8 * weights + 0.2 / eligible.sum(1, keepdim=True)
    keys = weights.log() - torch.empty_like(weights).exponential_().log()
    ranks = keys.masked_fill(~eligible, -torch.inf).argsort(descending=True).argsort()
    return (ranks < count).view_as(original)

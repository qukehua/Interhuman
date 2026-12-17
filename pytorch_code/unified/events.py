"""Skeleton-based proxies. Do not interpret proximity as surface contact."""
import numpy as np
import torch

from .data import FEET


def intervals(mask, minimum=2):
    changes = np.flatnonzero(np.diff(np.pad(mask.astype('i'), 1)))
    return [(a, b) for a, b in changes.reshape(-1, 2) if b-a >= minimum]


class InteractionMetrics:
    def __init__(self):
        self.true_count = self.pred_count = self.false_events = self.negatives = 0
        self.offsets = []
        self.slip = self.stance = self.root = self.frames = 0.
        self.angle = 0.

    def add(self, x, y, lengths, truth, pred, reaction):
        for n, ref, estimate in zip(lengths.tolist(), truth.cpu().numpy(), pred.cpu().numpy()):
            end = (n+3)//4
            for i in range(5):
                for j in range(5):
                    gt = intervals(ref[:end, i, j] < .12)
                    candidates = intervals(estimate[:end, i, j] < .12)
                    self.true_count += len(gt)
                    self.pred_count += len(candidates)
                    if not gt:
                        self.negatives += 1
                        self.false_events += bool(candidates)
                    for start, stop in gt:
                        choices = [(abs(a-start), a, b) for a, b in candidates
                                   if a < stop and start < b and abs(a-start) <= 2]
                        if choices:
                            delay, a, b = min(choices)
                            self.offsets.append(delay)
                            candidates.remove((a, b))
        valid = torch.arange(y.size(2), device=y.device)[None] < lengths[:, None]
        p, q = [z[..., :66].unflatten(-1, (22, 3)) for z in (x, y)]
        rel = lambda z: z[:, 1, :, 0] - z[:, 0, :, 0]
        self.root += (rel(p)-rel(q))[valid].norm(dim=-1).sum().item()
        self.frames += valid.sum().item()
        def yaw(z):
            axis = z[..., 2, :] - z[..., 1, :]
            angle = torch.atan2(axis[..., 2], axis[..., 0])
            return angle[:, 1]-angle[:, 0]
        diff = (yaw(q)-yaw(p))[valid]
        self.angle += torch.atan2(diff.sin(), diff.cos()).abs().sum().item()
        feet = q[:, int(reaction):, :, FEET, :]
        low = feet[..., 1] < feet.new_tensor([.12, .05, .12, .05])
        mask = low[:, :, 1:] & low[:, :, :-1] & valid[:, None, 1:, None]
        self.slip += feet[..., [0, 2]].diff(dim=2).norm(dim=-1)[mask].sum().item()
        self.stance += mask.sum().item()

    def report(self):
        total = self.true_count+self.pred_count
        return dict(contact_event_f1=2*len(self.offsets)/total if total else None,
                    contact_recall=len(self.offsets)/self.true_count if self.true_count else None,
                    onset_mae_ms=float(np.mean(self.offsets)*4000/30) if self.offsets else None,
                    false_contact_rate=self.false_events/self.negatives if self.negatives else None,
                    relative_root_m=self.root/self.frames,
                    relative_yaw_deg=self.angle*180/np.pi/self.frames,
                    low_foot_speed_m_s=30*self.slip/self.stance if self.stance else None)

"""InterHuman, 30 Hz. Everything in a pair uses the first actor's frame."""
from pathlib import Path
import random
import re

import numpy as np
import torch
from torch.utils.data import Dataset

PARTS = ((0, 3, 6, 9, 12, 15), (13, 16, 18, 20), (14, 17, 19, 21),
         (1, 4, 7, 10), (2, 5, 8, 11))
PARENTS = (0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19)
FEET = (7, 10, 8, 11)


def read_motion(path):
    raw = np.load(path, allow_pickle=False)
    if raw.ndim != 2 or raw.shape[1] < 312 or len(raw) < 2:
        raise ValueError(f"{path}: expected InterHuman motions_processed [T>=2,D>=312]")
    pos = raw[:, :66].astype('f').reshape(-1, 22, 3)
    pos = pos[..., [0, 2, 1]]
    pos[..., 2] *= -1
    return pos, raw[:, 186:312].astype('f')


def reference(pos):
    origin = pos[0, 0].copy()
    origin[1] = pos[..., 1].min()
    x, _, z = pos[0, 2] - pos[0, 1]
    norm = np.hypot(x, z)
    if norm < 1e-6:
        raise ValueError("Degenerate hip axis in reference frame")
    x, z = -x / norm, -z / norm
    return origin, np.array([[x, 0, z], [0, 1, 0], [-z, 0, x]], dtype='f')


def features(motion, frame):
    pos, rot = motion
    origin, basis = frame
    p = (pos - origin) @ basis.T
    v = np.diff(p, axis=0)
    feet = ((v[:, FEET] ** 2).sum(-1) < .001) & (p[:-1, FEET, 1] < [.12, .05, .12, .05])
    return np.concatenate([p[:-1].reshape(-1, 66), v.reshape(-1, 66),
                           rot[:-1], feet], -1).astype('f')


def world_positions(x, frame):
    # Undo both the anchor transform and InterHuman's Z-up to Y-up conversion.
    origin, basis = frame
    p = x[..., :66].reshape(*x.shape[:-1], 22, 3) @ basis + origin
    return np.stack((p[..., 0], -p[..., 2], p[..., 1]), -1)


def words(text):
    return re.findall(r"[\w']+|[^\w\s]", text.lower())


class Pairs(Dataset):
    def __init__(self, root, split, frames=300, limit=None, train=False):
        self.train, self.frames = train, frames
        self.root = Path(root)
        splits = self.root / 'split'
        ignore = set((splits / 'ignore_list.txt').read_text().split())
        names = (splits / f'{split}.txt').read_text().split()
        self.items = []
        for name in names:
            if name in ignore:
                continue
            folder = self.root / 'motions_processed'
            paths = tuple(folder / p / (name + '.npy') for p in ('person1', 'person2'))
            captions = (self.root / 'annots' / (name + '.txt')).read_text(
                encoding='utf-8-sig', errors='replace').splitlines()
            self.items.append((name, paths, captions))
            if limit and len(self.items) == limit:
                break
        if not self.items:
            raise ValueError(f'Empty split {split}')

    def vocab(self):
        tokens = sorted({w for _, _, texts in self.items for s in texts for w in words(s)})
        return {w: i + 3 for i, w in enumerate(tokens)}  # pad, null, unknown

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        name, paths, captions = self.items[index]
        motions = [read_motion(p) for p in paths]
        if self.train and random.random() < .5:
            motions.reverse()
        n = min(len(m[0]) for m in motions) - 1
        length = min(self.frames, n)
        start = random.randint(0, n - length) if self.train else 0
        motions = [(p[start:start+length+1], r[start:start+length+1]) for p, r in motions]
        frame = reference(motions[0][0])
        pair = np.stack([features(m, frame) for m in motions])
        return name, torch.from_numpy(pair), random.choice(captions) if self.train else captions[0]


def collate(samples):
    names, xs, texts = zip(*samples)
    lengths = torch.tensor([x.size(1) for x in xs])
    size = (int(lengths.max()) + 3) // 4 * 4
    data = torch.zeros(len(xs), 2, size, 262)
    for i, x in enumerate(xs):
        data[i, :, :x.size(1)] = x
        data[i, :, x.size(1):] = x[:, -1:]
    return names, data, texts, lengths


def statistics(dataset):
    # Streaming train statistics, including both reference choices.
    total = square = count = 0
    for _, paths, _ in dataset.items:
        pair = [read_motion(p) for p in paths]
        for anchor, _ in pair:
            frame = reference(anchor)
            for m in pair:
                x = features(m, frame).astype('d')
                total += x.sum(0)
                square += (x*x).sum(0)
                count += len(x)
    mean = total / count
    std = np.sqrt(np.maximum(square / count - mean**2, 1e-6))
    return torch.tensor(mean, dtype=torch.float), torch.tensor(std, dtype=torch.float)

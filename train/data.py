"""Loads the prepared hand landmarks and makes training batches."""
import json
import string

import numpy as np
import torch

from features import FPS, features

# Class 0 is the CTC "nothing new" symbol.
VOCAB = ["", *string.ascii_lowercase, " ", *"-./"]
INDEX = {c: i for i, c in enumerate(VOCAB) if c}


def encode(phrase):
    return [INDEX[c] for c in phrase.lower() if c in INDEX]


def bridge(p, longest=FPS // 2):
    """Blend over short gaps where the tracker lost the hand and trim the ends, as web/lib/reader.js does."""
    seen = np.flatnonzero(np.isfinite(p[:, 0, 0]))
    if len(seen) == 0:
        return p[:0]
    p = p[seen[0]:seen[-1] + 1].copy()
    seen = seen - seen[0]
    for a, b in zip(seen, seen[1:]):
        if 1 < b - a <= longest:
            part = (np.arange(1, b - a) / (b - a))[:, None, None]
            p[a + 1:b] = p[a] * (1 - part) + p[b] * part
    return p


class Clips:
    def __init__(self, folder, split):
        about = {c["clipFilename"][:-4]: c for c in json.loads((folder / f"{split}.json").read_text())}
        files = sorted((folder / split).glob("*.npy"))
        self.hands = [bridge(np.load(f)) for f in files]
        self.phrases = [about[f.stem]["phrase"].lower() for f in files]
        self.signers = [about[f.stem]["signerId"] for f in files]
        self.sensitive = [about[f.stem]["sensitiveContent"] for f in files]
        self.labels = [encode(p) for p in self.phrases]
        self.sizes = np.array([len(h) for h in self.hands])

    def __len__(self):
        return len(self.hands)

    def hand(self, i):
        return self.hands[i].astype(np.float32)

    def usable(self):
        """Clips with enough visible frames to spell their label."""
        return np.array([i for i, (hand, label) in enumerate(zip(self.hands, self.labels))
                         if long_enough(hand, label) and np.isfinite(hand[:, 0, 0]).mean() > 0.5])


def long_enough(hand, label):
    return len(hand) >= len(label) + sum(a == b for a, b in zip(label, label[1:])) + 4


def augment(p, rng):
    """Vary speed, viewing angle, hand shape and tracking errors."""
    n = len(p)
    speed = np.exp(rng.uniform(-0.25, 0.25))
    at = np.arange(0, n - 1, speed)
    low = at.astype(int)
    part = (at - low)[:, None, None].astype(np.float32)
    p = p[low] * (1 - part) + p[low + 1] * part

    a, b, c = rng.normal(0, [0.17, 0.2, 0.2])  # in-plane, then two out-of-plane turns
    roll = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    yaw = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    pitch = np.array([[1, 0, 0], [0, np.cos(c), -np.sin(c)], [0, np.sin(c), np.cos(c)]])
    stretch = np.diag([rng.uniform(0.9, 1.1), 1, rng.uniform(0.6, 1.4)])
    p = p @ (roll @ yaw @ pitch @ stretch).astype(np.float32).T
    if rng.random() < 0.05:
        p[..., 0] *= -1
    p = p + rng.normal(0, 0.002, p.shape).astype(np.float32)
    for _ in range(rng.integers(0, 3)):  # the tracker loses the hand for a moment
        t = rng.integers(0, len(p))
        p[t:t + rng.integers(1, 4)] = np.nan
    return bridge(p)


class Batches(torch.utils.data.Dataset):
    """Groups clips of similar length. Each item is one batch:
    features, frame counts, labels, label counts, clip numbers."""

    def __init__(self, clips, index, seed=None, frames=4000):
        self.clips, self.seed = clips, seed  # a seed turns on shuffling and augmentation
        rng = np.random.default_rng(seed)
        size = clips.sizes[index] * (rng.uniform(0.9, 1.1, len(index)) if seed is not None else 1)
        self.groups, longest = [[]], 0
        for i in index[np.argsort(size)]:
            longest = max(longest, clips.sizes[i])
            if self.groups[-1] and longest * (len(self.groups[-1]) + 1) > frames:
                self.groups.append([])
                longest = clips.sizes[i]
            self.groups[-1].append(i)
        if seed is not None:
            self.groups = [self.groups[i] for i in rng.permutation(len(self.groups))]

    def __len__(self):
        return len(self.groups)

    def __getitem__(self, number):
        items, labels = [], [self.clips.labels[i] for i in self.groups[number]]
        rng = np.random.default_rng([self.seed or 0, number])
        for i, label in zip(self.groups[number], labels):
            p = self.clips.hand(i)
            if self.seed is not None:
                varied = augment(p, rng)
                if long_enough(varied, label):
                    p = varied
            items.append(torch.from_numpy(features(p)))
        return (torch.nn.utils.rnn.pad_sequence(items, batch_first=True), torch.tensor([len(x) for x in items]),
                torch.tensor(sum(labels, [])), torch.tensor([len(l) for l in labels]), self.groups[number])


def batches(clips, index, seed=None):
    data = Batches(clips, index, seed)
    return torch.utils.data.DataLoader(data, batch_size=None, num_workers=3, prefetch_factor=4)

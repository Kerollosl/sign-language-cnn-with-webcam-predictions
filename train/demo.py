"""Make web/model/demo.json: the drawn alphabet and the samples the page can play.

    python train/demo.py data model.pt
"""
import json
import string
import sys
from pathlib import Path

import numpy as np
import torch

from data import VOCAB, Clips
from features import PALM, features
from model import Speller
from train import edits, greedy

ROOT = Path(__file__).resolve().parent.parent


def tidy(frames, digits=3):
    return [None if not np.isfinite(f).all() else np.round(f.astype(float), digits).tolist() for f in frames]


def spikes(scores):
    best = scores.argmax(-1).tolist()
    return [(t, c) for t, c in enumerate(best) if c and (t == 0 or c != best[t - 1])]


def shape(points):
    """Position- and size-free version of a hand, for comparing shapes."""
    centre = points[PALM].mean(0)
    return (points - centre) / np.sqrt(((points[PALM] - centre) ** 2).sum(-1).mean())


def alphabet(model, clips, index, back=9):
    """For each letter, the real hand closest to the middle of all hands read as that letter.

    The model answers a moment after the letter was shown, so look `back` a few frames and use
    the delay at which hands for this letter agree most.
    """
    found = {c: [] for c in string.ascii_lowercase}
    for i in index:
        hand = clips.hand(i)
        scores = model(torch.from_numpy(features(hand))[None])[0]
        if edits(greedy(scores), clips.labels[i]) > 1:
            continue  # only trust clips the model reads almost perfectly
        for end, c in spikes(scores):
            if VOCAB[c] in found and end >= back and np.isfinite(hand[end - back:end + 1]).all():
                found[VOCAB[c]].append((i, end, np.stack([shape(p) for p in hand[end - back:end + 1]])))
    out = []
    for letter, seen in found.items():
        shapes = np.stack([s for *_, s in seen])  # (examples, back + 1, 21, 3)
        middle = np.median(shapes, axis=0)
        apart = np.abs(shapes - middle)[..., :2].mean((2, 3))
        when = int(np.median(apart, axis=0).argmin())
        i, end, _ = seen[int(apart[:, when].argmin())]
        start = end - back + when
        frames = clips.hand(i)[start:end + 1 if letter in "jz" else start + 1]
        out.append({"letter": letter, "seen": len(seen), "frames": tidy(frames)})
        print(f"{letter} {len(seen)} -{back - when}", end="  ", flush=True)
    print()
    return out


def samples(model, clips, index, want=8):
    """Short names from the test signers, one per signer, taken in order rather than hand-picked."""
    out, used = [], set()
    for i in index:
        phrase, signer, hand = clips.phrases[i], clips.signers[i], clips.hand(i)
        if signer in used or not (6 <= len(phrase) <= 14 and phrase.replace(" ", "").isalpha() and len(hand) < 110 and not clips.sensitive[i]):
            continue
        used.add(signer)
        read = "".join(VOCAB[c] for c in greedy(model(torch.from_numpy(features(hand))[None])[0]))
        print(repr(phrase), "->", repr(read))
        out.append({"phrase": phrase, "frames": tidy(hand)})
        if len(out) == want:
            return out
    return out


if __name__ == "__main__":
    folder, ckpt = Path(sys.argv[1]), torch.load(sys.argv[2], map_location="cpu", weights_only=True)
    c = ckpt["config"]
    net = Speller(len(VOCAB), c["width"], c["kernel"], c["dilations"]).eval()
    net.load_state_dict(ckpt["state"])
    rng = np.random.default_rng(0)
    with torch.no_grad():
        train, test = Clips(folder, "train"), Clips(folder, "test")
        demo = {"letters": alphabet(net, train, rng.permutation(train.usable())),
                "samples": samples(net, test, test.usable())}
    (ROOT / "web/model/demo.json").write_text(json.dumps(demo, separators=(",", ":")))

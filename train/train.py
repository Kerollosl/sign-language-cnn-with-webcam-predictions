"""Train the fingerspelling model and export it for the page.

    python train/train.py data model.pt [epochs]
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from data import VOCAB, Batches, Clips, batches
from export import export
from model import Speller


def edits(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        last, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            last, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, last + (x != y))
    return row[-1]


def greedy(scores):
    best = scores.argmax(-1).tolist()
    return [c for t, c in enumerate(best) if c and (t == 0 or c != best[t - 1])]


def running_average(average, new, count):
    """Smooth the weights over recent steps, forgetting the poor early ones quickly."""
    if not average.is_floating_point():
        return new
    return average + (new - average) * max(0.005, 10 / (count + 10))


@torch.no_grad()
def evaluate(model, clips, index):
    """Letter error rate: wrong, missing and extra characters as a share of the true ones."""
    model.eval()
    wrong = total = 0
    for x, sizes, _, _, group in batches(clips, index):
        with torch.autocast("cpu", torch.bfloat16):
            out = model(x)
        for scores, n, i in zip(out, sizes, group):
            label = clips.labels[i]
            wrong, total = wrong + edits(greedy(scores[:n]), label), total + len(label)
    return wrong / total


def main(folder, save, epochs):
    torch.manual_seed(0)
    train, val = Clips(folder, "train"), Clips(folder, "validation")
    keep, val_keep = train.usable(), val.usable()
    print(f"{len(keep)} training clips, {len(val_keep)} validation clips", flush=True)
    model = Speller(len(VOCAB))
    ema = torch.optim.swa_utils.AveragedModel(model, avg_fn=running_average, use_buffers=True)
    optimizer = torch.optim.AdamW(model.parameters(), weight_decay=0.02)
    steps = sum(len(Batches(train, keep, epoch)) for epoch in range(epochs))
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 4e-3, total_steps=steps + 1, pct_start=0.15)
    for epoch in range(epochs):
        model.train()
        start, losses = time.time(), []
        for x, sizes, labels, counts, _ in batches(train, keep, seed=epoch):
            with torch.autocast("cpu", torch.bfloat16):
                out = model(x)
            loss = F.ctc_loss(out.float().log_softmax(-1).transpose(0, 1), labels, sizes, counts,
                              zero_infinity=True)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            ema.update_parameters(model)
            losses.append(loss.item())
        error = evaluate(ema.module, val, val_keep)
        print(f"epoch {epoch + 1}: loss {np.mean(losses):.3f}, letter error {error:.3f}, "
              f"{time.time() - start:.0f}s", flush=True)
        torch.save({"config": model.config, "vocab": VOCAB, "state": ema.module.state_dict()}, save)

    export(ema.module, VOCAB, {"train": {"clips": len(keep), "signers": len(set(train.signers))}})


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 60)

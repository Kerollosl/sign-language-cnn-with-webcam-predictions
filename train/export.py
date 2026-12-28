"""Write a trained checkpoint as web/model/{model.json,weights.bin} plus a parity fixture for the tests."""
import json
from pathlib import Path

import numpy as np
import torch

from features import DIM

ROOT = Path(__file__).resolve().parent.parent


def fold_norm(conv, norm):
    """Merge batch norm into the convolution before it: returns weight and bias."""
    scale = norm.weight / torch.sqrt(norm.running_var + norm.eps)
    return conv.weight * scale[:, None, None], norm.bias - norm.running_mean * scale


def tensors(model):
    yield from fold_norm(model.stem, model.norm)
    for b in model.blocks:
        yield from fold_norm(b.depthwise, b.norm)
        yield from (b.expand.weight, b.expand.bias, b.project.weight, b.project.bias)
    yield from (model.head.weight, model.head.bias)


def export(model, vocab, meta, out=ROOT / "web/model", fixture=ROOT / "tests/fixture.json"):
    model = model.eval()
    out.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        flat = torch.cat([t.reshape(-1) for t in tensors(model)]).numpy()
    flat.astype("<f2").tofile(out / "weights.bin")  # half precision: 2 bytes per weight
    (out / "model.json").write_text(json.dumps({"vocab": vocab, **model.config, **meta}, indent=1))
    x = np.random.default_rng(0).normal(size=(40, DIM)).astype("float32").round(4)
    with torch.no_grad():
        y = model(torch.tensor(x)[None])[0].numpy()
    fixture.write_text(json.dumps({"input": x.tolist(), "logits": y.round(4).tolist()}))


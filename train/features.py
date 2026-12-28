"""Turn hand landmarks into model features. web/lib/features.js must stay identical."""
import numpy as np

FPS = 15
DIM = 66  # 21 points x (x, y, z), 2 for movement, 1 for "hand visible"
PALM = [0, 5, 9, 17]


def features(points):
    """points: (frames, 21, 3) at 15 fps, a right hand (mirror left ones first), x, y and z on one scale.

    Rows with NaN mean "no hand".
    """
    p = np.array(points, dtype=np.float32)
    seen = np.isfinite(p).all(axis=(1, 2))
    p[~seen] = 0
    centre = p[:, PALM].mean(axis=1)
    size = np.sqrt(((p[:, PALM] - centre[:, None]) ** 2).sum(-1).mean(-1)) + 1e-6

    out = np.zeros((len(p), DIM), dtype=np.float32)
    out[:, :63] = np.clip((p - centre[:, None]) / size[:, None, None], -6, 6).reshape(len(p), 63)
    both = seen[1:] & seen[:-1]
    out[1:, 63:65] = np.clip((centre[1:, :2] - centre[:-1, :2]) / size[1:, None], -2, 2) * both[:, None]
    out[:, 65] = 1
    out[~seen] = 0
    return out

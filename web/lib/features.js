// Turns one frame of hand landmarks into model features. Mirrors train/features.py.
export const FPS = 15;
export const DIM = 66;
const PALM = [0, 5, 9, 17];
const clip = (v, m) => Math.max(-m, Math.min(m, v));

export class FeatureStream {
  constructor() { this.last = null; }

  // points: a right hand (mirror left ones first) as 21 [x, y, z] in units where all axes share one scale, or null for "no hand".
  next(points) {
    const out = new Float32Array(DIM);
    if (!points) { this.last = null; return out; }
    const c = [0, 0, 0];
    for (const i of PALM) {
      c[0] += points[i][0] / 4;
      c[1] += points[i][1] / 4;
      c[2] += points[i][2] / 4;
    }
    let sum = 0;
    for (const i of PALM) {
      sum += (points[i][0] - c[0]) ** 2 + (points[i][1] - c[1]) ** 2 + (points[i][2] - c[2]) ** 2;
    }
    const size = Math.sqrt(sum / 4) + 1e-6;
    for (let i = 0; i < 21; i++) {
      out[i * 3] = clip((points[i][0] - c[0]) / size, 6);
      out[i * 3 + 1] = clip((points[i][1] - c[1]) / size, 6);
      out[i * 3 + 2] = clip((points[i][2] - c[2]) / size, 6);
    }
    if (this.last) {
      out[63] = clip((c[0] - this.last[0]) / size, 2);
      out[64] = clip((c[1] - this.last[1]) / size, 2);
    }
    out[65] = 1;
    this.last = c;
    return out;
  }
}

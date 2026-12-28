// Runs the trained network one frame at a time in plain JavaScript. Mirrors train/model.py.
import { loadBytes } from './bytes.js';

const silu = (v) => v / (1 + Math.exp(-v));

export function halfToFloat(h) {
  const sign = h & 0x8000 ? -1 : 1, exp = (h >> 10) & 31, frac = h & 1023;
  if (exp === 31) return frac ? NaN : sign * Infinity;
  if (exp === 0) return sign * frac * 2 ** -24;
  return sign * (1 + frac / 1024) * 2 ** (exp - 15);
}

export class Speller {
  static async load(base) {
    const [config, weights] = await Promise.all([
      fetch(new URL('model.json', base)).then((r) => r.json()),
      loadBytes(new URL('weights.bin', base).href),
    ]);
    return new Speller(config, weights.buffer);
  }

  constructor(config, buffer) {
    this.config = config;
    this.vocab = config.vocab;
    const { width: w, kernel: k, dilations } = config;
    const n = config.vocab.length;
    const all = Float32Array.from(new Uint16Array(buffer), halfToFloat);
    let at = 0;
    const take = (size) => all.subarray(at, (at += size));
    this.stem = { weight: take(w * 66 * 3), bias: take(w) };
    this.blocks = dilations.map((dilation) => ({
      dilation, conv: take(w * k), convBias: take(w),
      up: take(2 * w * w), upBias: take(2 * w), down: take(2 * w * w), downBias: take(w),
    }));
    this.head = { weight: take(n * w), bias: take(n) };
    if (at !== all.length) throw new Error('Model weights do not match model.json');
    this.reset();
  }

  reset() {
    const { width: w, kernel: k } = this.config;
    this.input = [new Float32Array(66), new Float32Array(66), new Float32Array(66)];
    this.steps = 0;
    for (const b of this.blocks) b.past = Array.from({ length: (k - 1) * b.dilation + 1 }, () => new Float32Array(w));
  }

  // Give one feature frame, get the class scores.
  push(frame) {
    this.input.push(frame);
    this.input.shift();
    const { width: w, kernel: k } = this.config;
    const x = new Float32Array(w);
    const { weight, bias } = this.stem;
    for (let o = 0, i = 0; o < w; o++) {
      let sum = bias[o];
      for (let c = 0; c < 66; c++) for (let t = 0; t < 3; t++) sum += weight[i++] * this.input[t][c];
      x[o] = silu(sum);
    }
    const y = new Float32Array(w), wide = new Float32Array(2 * w);
    for (const b of this.blocks) {
      const size = b.past.length, now = this.steps % size;
      b.past[now].set(x);
      for (let o = 0; o < w; o++) {
        let sum = b.convBias[o];
        for (let t = 0; t < k; t++) sum += b.conv[o * k + t] * b.past[(now + 1 + t * b.dilation) % size][o];
        y[o] = sum;
      }
      dense(b.up, b.upBias, y, wide);
      for (let o = 0; o < 2 * w; o++) wide[o] = silu(wide[o]);
      dense(b.down, b.downBias, wide, y);
      for (let o = 0; o < w; o++) x[o] += y[o];
    }
    this.steps++;
    const scores = new Float32Array(this.vocab.length);
    dense(this.head.weight, this.head.bias, x, scores);
    return scores;
  }
}

function dense(weight, bias, x, out) {
  const n = x.length;
  for (let o = 0, i = 0; o < out.length; o++) {
    let sum = bias[o];
    for (let c = 0; c < n; c++) sum += weight[i++] * x[c];
    out[o] = sum;
  }
}

import test from 'node:test';
import assert from 'node:assert/strict';
import { FeatureStream, DIM } from '../web/lib/features.js';
import { Decoder } from '../web/lib/decoder.js';
import { Reader } from '../web/lib/reader.js';

const hand = (dx = 0) => Array.from({ length: 21 }, (_, i) => [dx + 0.3 + 0.02 * (i % 5), 0.5 + 0.03 * Math.floor(i / 4), 0.01 * i]);
const fakeModel = (script = []) => ({
  vocab: ['', 'a', 'b', ' ', '-'], frames: [], resets: 0,
  reset() { this.resets++; },
  push(f) { this.frames.push(f); const s = new Float32Array(5); s[script[this.frames.length - 1] ?? 0] = 9; return s; },
});

test('features ignore where the hand is and how big it is', () => {
  const near = new FeatureStream().next(hand());
  const far = new FeatureStream().next(hand().map((p) => p.map((v) => v * 0.4 + 0.2)));
  assert.equal(near.length, DIM);
  near.forEach((v, i) => assert.ok(Math.abs(v - far[i]) < 1e-3));
});

test('decoder types once per held letter, twice after a gap, and skips symbols', () => {
  const d = new Decoder(['', 'a', 'b', ' ', '-']);
  const one = (i) => { const s = new Float32Array(5); s[i] = 9; return s; };
  assert.equal([1, 1, 1, 0, 1, 2, 2, 4].map((i) => d.push(one(i)).typed).join(''), 'aab');
});

test('any camera speed becomes 15 frames a second', () => {
  for (const fps of [10, 24, 30, 60]) {
    const model = fakeModel(), reader = new Reader(model);
    for (let i = 0; i <= fps * 2; i++) reader.see(hand(i / fps / 10), (i * 1000) / fps);
    assert.ok(Math.abs(model.frames.length - 31) <= 1, `${fps} fps gave ${model.frames.length}`);
  }
});

test('a left hand reads the same as its mirror image', () => {
  const a = fakeModel(), b = fakeModel();
  const right = new Reader(a), left = new Reader(b);
  for (let i = 0; i < 20; i++) {
    right.see(hand(i / 100), i * 33, 'Right');
    left.see(hand(i / 100).map(([x, y, z]) => [-x, y, z]), i * 33, 'Left');
  }
  assert.deepEqual(a.frames, b.frames);
});

test('lowering the hand ends the word once', () => {
  const reader = new Reader(fakeModel());
  let pauses = 0;
  reader.onPause = () => pauses++;
  reader.see(hand(), 0);
  reader.see(null, 200);
  assert.equal(pauses, 0);
  for (let t = 600; t < 2000; t += 100) reader.see(null, t);
  assert.equal(pauses, 1);
});

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { Speller } from '../web/lib/model.js';

const read = (p) => fs.readFileSync(new URL(p, import.meta.url));
const load = () => {
  const b = read('../web/model/weights.bin');
  return new Speller(JSON.parse(read('../web/model/model.json')), b.buffer.slice(b.byteOffset, b.byteOffset + b.length));
};

test('the browser model matches PyTorch', () => {
  const { input, logits } = JSON.parse(read('./fixture.json'));
  const out = load();
  const steps = input.map((f) => out.push(Float32Array.from(f)));
  assert.equal(steps.length, logits.length);
  let worst = 0;
  steps.forEach((s, i) => s.forEach((v, j) => { worst = Math.max(worst, Math.abs(v - logits[i][j])); }));
  assert.ok(worst < 0.1, `largest difference ${worst}`);
});

test('reset clears the past', () => {
  const m = load(), f = new Float32Array(66).fill(0.3);
  const first = [...m.push(f)];
  for (let i = 0; i < 25; i++) m.push(f);
  m.reset();
  assert.deepEqual([...m.push(f)], first);
});

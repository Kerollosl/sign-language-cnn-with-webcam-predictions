// Final test: runs the page's own code on the test signers' clips and saves the result for the page to show.
//     node train/score.mjs data
import fs from 'node:fs';
import path from 'node:path';
import { FPS } from '../web/lib/features.js';
import { Speller, halfToFloat } from '../web/lib/model.js';
import { Reader } from '../web/lib/reader.js';

const folder = path.join(process.argv[2], 'test');
const model = new URL('../web/model/', import.meta.url);
const config = JSON.parse(fs.readFileSync(new URL('model.json', model)));
const weights = fs.readFileSync(new URL('weights.bin', model));
const reader = new Reader(new Speller(config, weights.buffer.slice(weights.byteOffset, weights.byteOffset + weights.length)));

function readHand(file) { // a .npy file of half-precision numbers, (frames, 21, 3)
  const data = fs.readFileSync(file), start = 10 + data.readUInt16LE(8), frames = [];
  const value = (i) => halfToFloat(data.readUInt16LE(start + i * 2));
  for (let f = 0; f < (data.length - start) / 126; f++) {
    const points = Array.from({ length: 21 }, (_, p) => [0, 1, 2].map((k) => value(f * 63 + p * 3 + k)));
    frames.push(Number.isNaN(points[0][0]) ? null : points);
  }
  return frames;
}

function edits(a, b) {
  let row = Array.from({ length: b.length + 1 }, (_, i) => i);
  [...a].forEach((x, i) => {
    const next = [i + 1];
    [...b].forEach((y, j) => next.push(Math.min(next[j] + 1, row[j + 1] + 1, row[j] + (x !== y))));
    row = next;
  });
  return row.at(-1);
}

const about = new Map(JSON.parse(fs.readFileSync(`${folder}.json`)).map((c) => [c.clipFilename.replace('.mp4', '.npy'), c]));
let text = '', wrong = 0, total = 0, perfect = 0;
const signers = new Map(), clips = fs.readdirSync(folder).filter((f) => f.endsWith('.npy')).sort();
reader.onType = (c) => { if (c !== ' ' || (text && !text.endsWith(' '))) text += c; };
reader.onPause = () => reader.onType(' ');
for (const file of clips) {
  text = '';
  reader.restart();
  readHand(path.join(folder, file)).forEach((points, i) => reader.see(points, (i * 1000) / FPS));
  const { phrase, signerId } = about.get(file), truth = phrase.toLowerCase(), e = edits(text.trim(), truth);
  if (process.argv[3]) console.log(`${truth}  ->  ${text}`);
  wrong += e;
  total += truth.length;
  perfect += e === 0;
  const s = signers.get(signerId) ?? [0, 0];
  signers.set(signerId, [s[0] + e, s[1] + truth.length]);
}
const each = [...signers.values()].map(([e, n]) => e / n).sort((a, b) => a - b);
config.test = { clips: clips.length, signers: signers.size, letterError: +(wrong / total).toFixed(4),
  perfect: +(perfect / clips.length).toFixed(4), bestSigner: +each[0].toFixed(4), worstSigner: +each.at(-1).toFixed(4) };
console.log(config.test);
fs.writeFileSync(new URL('model.json', model), `${JSON.stringify(config, null, 1)}\n`);

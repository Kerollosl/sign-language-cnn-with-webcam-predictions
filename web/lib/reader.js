// Joins the pieces: hand landmarks at any frame rate in, typed characters out.
import { FeatureStream, FPS } from './features.js';
import { Decoder } from './decoder.js';

const STEP = 1000 / FPS;
const GAP = 500; // ms without a hand before the word counts as finished

export class Reader {
  constructor(model) {
    this.model = model;
    this.decoder = new Decoder(model.vocab);
    this.features = new FeatureStream();
    this.onType = () => {};
    this.onGuess = () => {};
    this.onPause = () => {};
    this.restart();
  }

  restart() {
    this.model.reset();
    this.decoder.reset();
    this.features.last = null;
    this.before = null; // last sighting: { time, points }
    this.clock = null;
    this.idle = true;
    this.lefts = 0;
  }

  // points: 21 [x, y, z] or null. time: milliseconds.
  see(points, time, label = 'Right') {
    if (!points) {
      if (!this.idle && time - this.before.time > GAP) {
        this.restart();
        this.onPause();
      }
      return;
    }
    // The tracker sometimes calls a sideways hand by the wrong side, so go by the majority so far.
    this.lefts += label === 'Left' ? 1 : -1;
    if (this.lefts > 0) points = points.map(([x, y, z]) => [-x, y, z]);
    if (this.idle) {
      this.idle = false;
      this.clock = time;
      this.before = { time, points };
    }
    // The model was trained at 15 frames a second, so blend frames to match.
    const { time: t0, points: p0 } = this.before;
    for (; this.clock <= time; this.clock += STEP) {
      const part = time > t0 ? (this.clock - t0) / (time - t0) : 1;
      this.feed(p0.map((p, i) => p.map((v, k) => v + (points[i][k] - v) * part)));
    }
    this.before = { time, points };
  }

  feed(points) {
    const scores = this.model.push(this.features.next(points));
    const { typed, guesses } = this.decoder.push(scores);
    this.onGuess(guesses);
    if (typed) this.onType(typed);
  }
}

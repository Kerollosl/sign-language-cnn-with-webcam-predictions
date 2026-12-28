// Turns the model's score stream into typed letters (greedy CTC decoding).
export class Decoder {
  constructor(vocab) {
    this.vocab = vocab;
    this.allowed = vocab.map((c) => /^[a-z ]?$/.test(c)); // the model also knows - . and /
    this.previous = 0;
  }

  reset() { this.previous = 0; }

  // Returns { typed, guesses }: the new character if one was just finished, and the live odds of each letter.
  push(scores) {
    const { allowed } = this;
    let top = 0, sum = 0;
    for (let i = 1; i < scores.length; i++) if (allowed[i] && scores[i] > scores[top]) top = i;
    const odds = Array.from(scores, (s, i) => (allowed[i] ? Math.exp(s - scores[top]) : 0));
    for (const o of odds.slice(1)) sum += o; // odds among letters, leaving out "nothing new"
    const typed = top && top !== this.previous ? this.vocab[top] : '';
    this.previous = top;
    const guesses = odds.map((o, i) => ({ char: this.vocab[i], p: sum && o / sum })).filter((g) => g.char);
    return { typed, guesses };
  }
}

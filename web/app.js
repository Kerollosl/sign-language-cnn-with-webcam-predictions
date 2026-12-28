import { Reader } from './lib/reader.js';
import { Speller } from './lib/model.js';
import { FPS } from './lib/features.js';
import { drawHand, fit, follow } from './lib/draw.js';

const $ = (id) => document.getElementById(id);
const base = new URL('./model/', import.meta.url);
const HAND = { skin: '#ffc42e', edge: '#17100a' };
const WORDS = ['cat', 'hello', 'bird', 'music', 'jazz', 'coffee', 'window', 'planet', 'quick', 'friend', 'oxygen', 'velvet'];
const still = matchMedia('(prefers-reduced-motion: reduce)').matches;

const state = { reader: null, tracker: null, samples: [], source: null, run: 0, sample: -1, practice: false, text: '', word: 0, done: 0 };
const canvas = $('canvas'), ctx = canvas.getContext('2d');
const say = (text) => { $('status').textContent = text; };

// ---------- what was typed ----------
function showText() {
  const out = $('typed');
  out.classList.toggle('cursor', !state.practice);
  if (!state.practice) { out.textContent = state.text; out.scrollTop = out.scrollHeight; return; }
  const word = WORDS[state.word];
  out.replaceChildren(...[...word].map((c, i) => {
    const s = document.createElement('span');
    s.textContent = c;
    s.className = i < state.done ? '' : i === state.done ? 'todo next' : 'todo';
    return s;
  }));
}

function type(char) {
  if (!state.practice) {
    if (char === ' ' && (!state.text || state.text.endsWith(' '))) return;
    state.text += char;
  } else if (char === WORDS[state.word][state.done]) {
    state.done++;
    if (state.done === WORDS[state.word].length) {
      say(`You spelled ${WORDS[state.word]}.`);
      setTimeout(nextWord, 1200);
    }
  }
  showText();
}

function nextWord() {
  state.word = (state.word + 1) % WORDS.length;
  state.done = 0;
  showText();
}

function showGuesses(guesses) {
  const best = guesses.filter((g) => g.char !== ' ').sort((a, b) => b.p - a.p).slice(0, 3);
  $('guesses').replaceChildren(...best.map(({ char, p }) => {
    const row = document.createElement('div'), bar = document.createElement('i');
    row.className = 'guess';
    row.append(char, bar);
    bar.style.width = `${Math.round(p * 100)}%`;
    return row;
  }));
}

function setPractice(on) {
  state.practice = on;
  state.done = 0;
  $('mode-type').setAttribute('aria-pressed', !on);
  $('mode-practice').setAttribute('aria-pressed', on);
  $('hint').textContent = on ? 'Spell this word. Each letter fills in once it is read.' : 'Lower your hand to add a space.';
  for (const id of ['back', 'clear', 'copy']) $(id).hidden = on;
  $('skip').hidden = !on;
  if (on && state.source === 'sample') { stop(); say('Start the camera to practice.'); }
  showText();
}

// ---------- the stage ----------
function sizeCanvas(width, height) {
  if (canvas.width !== width || canvas.height !== height) { canvas.width = width; canvas.height = height; }
  ctx.clearRect(0, 0, width, height);
}

function stop() {
  state.run++;
  state.source = null;
  $('video').srcObject?.getTracks().forEach((t) => t.stop());
  $('video').srcObject = null;
  $('video').hidden = true;
  $('stage').classList.remove('live');
  $('camera').textContent = 'Start camera';
  sizeCanvas(canvas.width, canvas.height);
  state.reader?.restart();
  showGuesses([]);
}

async function startCamera() {
  stop();
  const run = state.run;
  $('camera').textContent = 'Stop camera';
  state.source = 'camera';
  try {
    if (!navigator.mediaDevices?.getUserMedia) throw new DOMException('', 'NotFoundError');
    say('Waiting for the camera…');
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: 'user', width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 30 } },
    });
    if (run !== state.run) return stream.getTracks().forEach((t) => t.stop());
    const video = $('video');
    video.srcObject = stream;
    video.hidden = false;
    $('stage').classList.add('live');
    await video.play();
    if (!state.tracker) {
      say('Loading hand tracking (about 23 MB, first time only)…');
      state.tracker = await (await import('./lib/tracker.js')).createTracker();
    }
    if (run !== state.run) return;
    if (!state.practice) { state.text = ''; showText(); }
    watch(video, run);
  } catch (error) {
    if (run !== state.run) return;
    stop();
    say({
      NotAllowedError: 'The camera was declined or is blocked here. You can still play samples.',
      NotFoundError: 'No camera is available here. You can still play samples.',
      NotReadableError: 'Another app is using the camera.',
    }[error.name] ?? `The camera could not start: ${error.message}`);
  }
}

function watch(video, run) {
  let last = -1, message = '';
  const tell = (text) => { if (text !== message) say(message = text); };
  const next = () => (video.requestVideoFrameCallback ? video.requestVideoFrameCallback(frame) : requestAnimationFrame(frame));
  const frame = () => {
    if (run !== state.run) return;
    const now = performance.now(), { videoWidth: w, videoHeight: h } = video;
    if (w && now > last) {
      const hand = state.tracker.find(video, w, h, now);
      last = now;
      sizeCanvas(w, h);
      if (hand) skeleton(hand.drawn, w, h);
      state.reader.see(hand?.points, now, hand?.label);
      tell(hand ? 'Reading your hand' : 'Hold one hand up, palm toward the camera');
    }
    next();
  };
  next();
}

function skeleton(points, w, h) {
  const links = [[0, 1, 2, 3, 4], [0, 5, 6, 7, 8], [5, 9, 10, 11, 12], [9, 13, 14, 15, 16], [13, 17, 18, 19, 20], [0, 17]];
  ctx.lineCap = ctx.lineJoin = 'round';
  for (const [color, width] of [['#17100a', w / 80], ['#ffc42e', w / 160]]) {
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    for (const link of links) {
      ctx.beginPath();
      link.forEach((i, n) => ctx[n ? 'lineTo' : 'moveTo'](points[i].x * w, points[i].y * h));
      ctx.stroke();
    }
  }
}

function playSample() {
  if (state.practice) setPractice(false);
  stop();
  const run = state.run;
  state.source = 'sample';
  state.text = '';
  showText();
  state.sample = (state.sample + 1) % state.samples.length;
  const { phrase, frames } = state.samples[state.sample];
  sizeCanvas(1200, 900);
  const place = follow(frames, 1200, 900);
  const began = performance.now();
  let shown = -1;
  say(`Sample from FSboard. The signer spelled “${phrase}”.`);
  const frame = () => {
    if (run !== state.run) return;
    const at = Math.floor(((performance.now() - began) / 1000) * FPS);
    for (; shown < Math.min(at, frames.length - 1);) {
      shown++;
      state.reader.see(frames[shown], shown * (1000 / FPS));
    }
    if (frames[shown]) {
      sizeCanvas(1200, 900);
      drawHand(ctx, frames[shown], place, HAND);
    }
    if (shown < frames.length - 1) requestAnimationFrame(frame);
    else state.source = null;
  };
  frame();
}

// ---------- alphabet and results ----------
function drawAlphabet(letters) {
  for (const { letter, frames } of letters) {
    const key = document.createElement('button'), pic = document.createElement('canvas'), name = document.createElement('b');
    key.className = 'key';
    key.id = `key-${letter}`;
    key.setAttribute('aria-label', `Letter ${letter.toUpperCase()}`);
    name.textContent = letter.toUpperCase();
    pic.width = pic.height = 400;
    key.append(pic, name);
    const c = pic.getContext('2d'), place = fit(frames, 400, 400, 85);
    c.translate(18, 14);
    drawHand(c, frames[0], place, { ...HAND, edge: '#2a1e10' });
    if (frames.length > 1) {
      const tip = letter === 'j' ? 20 : 8;
      c.beginPath();
      frames.forEach((f, i) => c[i ? 'lineTo' : 'moveTo'](...place(f[tip])));
      c.strokeStyle = '#ff7a5c';
      c.lineWidth = 9;
      c.lineCap = c.lineJoin = 'round';
      c.stroke();
    }
    key.onclick = () => {
      const open = !key.classList.contains('big');
      document.querySelector('.key.big')?.classList.remove('big');
      key.classList.toggle('big', open);
    };
    $('letters').append(key);
  }
}

function showResults({ test }) {
  if (!test) return;
  const percent = (v) => `${Math.round(v * 100)}%`;
  const rows = [
    ['Old model, on photos of single letters like its training set', 0.768, ''],
    ['Old model, same photos with the hand smaller in the frame', 0.263, ''],
    ['New model, on whole words spelled at full speed by people it never saw', 1 - test.letterError, 'new'],
  ];
  $('bars').replaceChildren(...rows.map(([label, value, kind]) => {
    const row = document.createElement('div'), line = document.createElement('div');
    const bar = document.createElement('i'), figure = document.createElement('b');
    row.className = `bar ${kind}`;
    bar.style.width = `calc((100% - 90px) * ${value})`;
    figure.textContent = percent(value);
    line.append(bar, figure);
    row.append(label, line);
    return row;
  }));
  $('caveat').textContent = `Share of letters read correctly. The tests differ, and the new one is harder: ${test.clips} video clips of names and words from ${test.signers} Deaf signers, counting wrong, missing and extra letters as errors. It read ${percent(test.perfect)} of clips with no mistake. By signer, accuracy ran from ${percent(1 - test.worstSigner)} to ${percent(1 - test.bestSigner)}. A quick, blurry or off-angle hand will do worse.`;
}

// ---------- start ----------
$('mode-type').onclick = () => setPractice(false);
$('mode-practice').onclick = () => setPractice(true);
$('back').onclick = () => { state.text = state.text.slice(0, -1); showText(); };
$('clear').onclick = () => { state.text = ''; showText(); };
$('copy').onclick = async () => {
  try { await navigator.clipboard.writeText(state.text.trim()); $('copy').textContent = 'Copied'; }
  catch { $('copy').textContent = 'Copy failed'; }
  setTimeout(() => { $('copy').textContent = 'Copy'; }, 1500);
};
$('skip').onclick = nextWord;
$('sample').onclick = playSample;
$('camera').onclick = () => (state.source === 'camera' ? (stop(), say('Camera stopped.')) : startCamera());
addEventListener('pagehide', stop);
for (const id of ['camera', 'sample']) $(id).disabled = true;

try {
  const [model, demo] = await Promise.all([Speller.load(base), fetch(new URL('demo.json', base)).then((r) => r.json())]);
  state.reader = new Reader(model);
  state.reader.onType = type;
  state.reader.onGuess = showGuesses;
  state.reader.onPause = () => { showGuesses([]); if (!state.practice) type(' '); };
  state.samples = demo.samples;
  drawAlphabet(demo.letters);
  showResults(model.config);
  for (const id of ['camera', 'sample']) $(id).disabled = false;
  if (still) say('Ready. Start the camera or play a sample.');
  else playSample();
} catch (error) {
  say(`The page could not load its model: ${error.message}. Open it through a web server, not as a file.`);
}

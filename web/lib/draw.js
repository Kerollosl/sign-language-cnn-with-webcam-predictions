// Draws a hand from its 21 landmarks as solid fingers, back to front.
const FINGERS = [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16], [17, 18, 19, 20]];
const PALM = [0, 1, 5, 9, 13, 17];

// place: maps a landmark [x, y, z] to canvas pixels [x, y].
export function drawHand(ctx, points, place, { skin, edge }) {
  const at = points.map(place);
  const span = Math.hypot(at[5][0] - at[17][0], at[5][1] - at[17][1]);
  const reach = Math.hypot(at[0][0] - at[9][0], at[0][1] - at[9][1]);
  const thick = Math.max(span * 0.33, reach * 0.22, 4);
  const line = Math.max(1.5, thick * 0.12);
  ctx.lineCap = ctx.lineJoin = 'round';

  const stroke = (path, width) => {
    ctx.beginPath();
    path.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
    ctx.strokeStyle = edge;
    ctx.lineWidth = width + line * 2;
    ctx.stroke();
    ctx.strokeStyle = skin;
    ctx.lineWidth = width;
    ctx.stroke();
  };
  const palm = () => {
    ctx.beginPath();
    PALM.forEach((i, n) => (n ? ctx.lineTo(...at[i]) : ctx.moveTo(...at[i])));
    ctx.closePath();
    ctx.strokeStyle = edge;
    ctx.lineWidth = thick + line * 2;
    ctx.stroke();
    ctx.strokeStyle = ctx.fillStyle = skin;
    ctx.lineWidth = thick;
    ctx.stroke();
    ctx.fill();
  };
  const depth = (ids) => ids.reduce((sum, i) => sum + points[i][2], 0) / ids.length;
  const parts = FINGERS.map((ids) => ({ z: depth(ids.slice(1)), draw: () => stroke(ids.map((i) => at[i]), thick * 0.92) }));
  parts.push({ z: depth(PALM), draw: palm });
  parts.sort((a, b) => b.z - a.z).forEach((p) => p.draw());
}

// Fits a set of frames into a box and returns the place() function for drawHand.
export function fit(frames, width, height, margin) {
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
  for (const points of frames) for (const [x, y] of points ?? []) {
    x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y);
  }
  const scale = Math.min((width - 2 * margin) / (x1 - x0), (height - 2 * margin) / (y1 - y0));
  return ([x, y]) => [width / 2 + (x - (x0 + x1) / 2) * scale, height / 2 + (y - (y0 + y1) / 2) * scale];
}

// Centres on where the hand usually is, so that raising and lowering it does not shrink the picture.
export function follow(frames, width, height) {
  const middle = (values) => values.sort((a, b) => a - b)[values.length >> 1];
  const seen = frames.filter(Boolean);
  const centre = [0, 1].map((k) => middle(seen.map((f) => f.reduce((sum, p) => sum + p[k], 0) / 21)));
  const size = middle(seen.map((f) => Math.max(...f.map((p) => p[1])) - Math.min(...f.map((p) => p[1]))));
  const scale = (height * 0.42) / size;
  return ([x, y]) => [width / 2 + (x - centre[0]) * scale, height / 2 + (y - centre[1]) * scale];
}

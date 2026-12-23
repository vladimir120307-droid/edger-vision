// The two pictures: the board from above, and a section through it.

export const COLOURS = ['#ffd23f', '#4cc9f0', '#b6e35a', '#ff9ecd', '#c9b6ff'];
const FIELD = 4200, HALF = 262, PICTURE_HALF = 300;
const FONT = 'Barlow, "Arial Narrow", sans-serif';

/** Fits a canvas to its box and returns its context in CSS pixels. */
function prepare(canvas, height) {
  const w = canvas.clientWidth, h = height ?? canvas.clientHeight, k = Math.min(window.devicePixelRatio || 1, 3);
  if (height) canvas.style.height = `${h}px`;
  if (canvas.width !== Math.round(w * k) || canvas.height !== Math.round(h * k)) {
    canvas.width = Math.round(w * k);
    canvas.height = Math.round(h * k);
  }
  const c = canvas.getContext('2d');
  c.setTransform(k, 0, 0, k, 0, 0);
  c.clearRect(0, 0, w, h);
  return [c, w, h];
}

const ease = (t) => 1 - (1 - Math.min(Math.max(t, 0), 1)) ** 3;

/** A point of the plan in machine coordinates. */
function toBoard(plan, u, v) {
  const c = Math.cos(plan.angle), s = Math.sin(plan.angle);
  return [u * c - (v + plan.offset) * s, u * s + (v + plan.offset) * c];
}

export const euro = (v) => `€${v.toFixed(2)}`;
const AXIS = 34;

/** t runs from 0 to 1: the board rolls in, its edges are found, the cuts are set. */
export function drawBoard(canvas, { image, result, products, machine, x: at }, t) {
  const width = canvas.clientWidth;
  // The board is ten times as long as it is wide. Its width is drawn larger, so that something can be seen.
  const stretch = Math.max(1.75, 170 / ((width / FIELD) * 2 * HALF));
  const [c, w, h] = prepare(canvas, Math.round((width / FIELD) * 2 * HALF * stretch) + AXIS);
  const H = h - AXIS, kx = w / FIELD, ky = H / (2 * HALF);
  const X = (x) => x * kx, Y = (y) => (HALF - y) * ky;
  const { board, plan, trouble = [] } = result ?? {};
  c.fillStyle = '#0b0c0b';
  c.fillRect(0, 0, w, h);

  const along = (xs, ys, move) => {
    let open = false;
    xs.forEach((x, i) => {
      if (ys[i] === null) return (open = false);
      open ? c.lineTo(X(x), Y(ys[i])) : move ? c.moveTo(X(x), Y(ys[i])) : c.lineTo(X(x), Y(ys[i]));
      open = true;
    });
  };
  c.save();
  c.beginPath();
  c.rect(0, 0, w, H);
  c.clip();
  if (image) {
    const place = () => c.drawImage(image, 0, ((PICTURE_HALF - HALF) / (2 * PICTURE_HALF)) * image.height, image.width,
      (HALF / PICTURE_HALF) * image.height, 0, 0, w, H);
    const rolled = ease(t / 0.4);
    if (rolled < 1 && board) {
      c.globalAlpha = 0.25 + 0.75 * rolled;
      place();
      c.globalAlpha = 1;
      c.fillStyle = '#0b0c0b';
      const [lo, hi] = board.seen;
      c.beginPath(); along(board.x, hi, true); along([...board.x].reverse(), [...lo].reverse()); c.fill();
      c.translate(0, (1 - rolled) * -H);
      c.beginPath(); along(board.x, hi, true); along([...board.x].reverse(), [...lo].reverse()); c.clip();
      place();
    } else place();
  }
  c.restore();
  c.save();
  c.beginPath(); c.rect(0, 0, w, H); c.clip();

  const found = ease((t - 0.4) / 0.3);
  if (board && found > 0) {
    c.save();
    c.beginPath(); c.rect(0, 0, w * found, H); c.clip();
    c.lineWidth = 1.5;
    c.strokeStyle = 'rgba(255,255,255,.55)';
    c.setLineDash([5, 4]);
    c.beginPath(); board.seen.forEach((e) => along(board.x, e, true)); c.stroke();
    c.setLineDash([]);
    c.strokeStyle = '#fff';
    c.beginPath(); board.clean.forEach((e) => along(board.x, e, true)); c.stroke();
    c.restore();
  }

  const cut = ease((t - 0.65) / 0.35);
  if (plan && !trouble.length && cut > 0) {
    plan.cuts.forEach((p, i) => {
      const corners = [[p.start, p.low], [p.start + p.length, p.low], [p.start + p.length, p.low + p.width], [p.start, p.low + p.width]];
      c.beginPath();
      corners.forEach(([u, v]) => { const [x, y] = toBoard(plan, u, v); c.lineTo(X(x), Y(y)); });
      c.closePath();
      c.fillStyle = COLOURS[i];
      c.globalAlpha = 0.3 * cut;
      c.fill();
      c.globalAlpha = cut;
      c.strokeStyle = COLOURS[i];
      c.lineWidth = 2;
      c.stroke();
    });
    // The blades run through the whole length, also beside pieces that are shorter.
    c.strokeStyle = '#ff5b1f';
    c.lineWidth = Math.max(2, machine.kerf * ky);
    const from = board.ends[0] - 90, to = board.ends[1] + 90;
    plan.blades.forEach((b) => {
      const v = b - plan.blades[0] - machine.kerf / 2;
      c.beginPath();
      [from, from + (to - from) * cut].forEach((u) => { const [x, y] = toBoard(plan, u, v); c.lineTo(X(x), Y(y)); });
      c.stroke();
    });
    const size = Math.min(17, Math.max(12, w / 75));
    c.textAlign = 'center';
    c.textBaseline = 'middle';
    plan.cuts.forEach((p, i) => {
      if (p.width * ky < size + 6) return;
      const [x, y] = toBoard(plan, p.start + p.length / 2, p.low + p.width / 2);
      const text = w > 620 ? `${products[p.line].name}, ${(p.length / 1000).toFixed(2)} m` : products[p.line].name;
      c.font = `600 ${size}px ${FONT}`;
      const tw = c.measureText(text).width;
      c.save();
      c.translate(X(x), Y(y));
      c.fillStyle = 'rgba(12,14,12,.78)';
      c.beginPath(); c.roundRect(-tw / 2 - 9, -size / 2 - 5, tw + 18, size + 10, 4); c.fill();
      c.fillStyle = COLOURS[i];
      c.fillText(text, 0, 1);
      c.restore();
    });
    c.globalAlpha = 1;
  }
  if (at !== null && board && t >= 1) {
    c.strokeStyle = 'rgba(255,255,255,.8)';
    c.lineWidth = 1;
    c.beginPath(); c.moveTo(Math.round(X(at)) + 0.5, 0); c.lineTo(Math.round(X(at)) + 0.5, H); c.stroke();
  }
  c.restore();

  c.fillStyle = '#8d918a';
  c.font = `400 14px ${FONT}`;
  c.textBaseline = 'middle';
  for (let m = 0; m <= 4; m++) {
    c.textAlign = m ? 'center' : 'left';
    c.fillRect(X(m * 1000), H, 1, 6);
    c.fillText(`${m} m`, X(m * 1000) + (m ? 0 : 6), H + 19);
  }
  return { toX: (px) => px / kx };
}

/** A section through the board: the round side of the log, the pieces and the blades. */
export function drawSlice(canvas, { result, machine, x }) {
  const [c, w, h] = prepare(canvas);
  const { board, plan, trouble = [] } = result ?? {};
  if (!board || x === null) return;
  const i = board.x.reduce((best, v, k) => (Math.abs(v - x) < Math.abs(board.x[best] - x) ? k : best), 0);
  const T = board.thickness, [lo, hi] = board.outer.map((e) => e[i]);
  const face = board.clean.map((e) => e[i]);
  const middle = (lo + hi) / 2, half = (hi - lo) / 2;
  const widest = Math.max(...board.outer[1].map((v, k) => v - board.outer[0][k]));
  const k = Math.min((w - 40) / (widest + 40), (h - 62) / Math.max(T, 60));
  const X = (y) => w / 2 + (y - middle) * k, base = 22 + (h - 62 + T * k) / 2, Z = (z) => base - z * k;

  // The log the board came from, from the widths of its two faces.
  const top = face[0] === null ? 0 : (face[1] - face[0]) / 2;
  const depth = top ? (half * half - top * top - T * T) / (2 * T) : Math.max(Math.sqrt(Math.max(half * half * 1.1 - half * half, 0)), 1);
  const R = Math.hypot(half, depth);
  c.save();
  c.beginPath();
  c.rect(X(lo) - 2, Z(T), (hi - lo) * k + 4, T * k);
  c.clip();
  c.beginPath();
  c.arc(X(middle), Z(-depth), R * k, 0, 7);
  c.fillStyle = '#d9b481';
  c.fill();
  c.clip();
  c.strokeStyle = 'rgba(122,80,38,.42)';
  c.lineWidth = 1.2;
  for (let r = 6; r < R; r += 7) { c.beginPath(); c.arc(X(middle), Z(-depth), r * k, 0, 7); c.stroke(); }
  c.strokeStyle = '#6d4d2f';
  c.lineWidth = 4;
  c.beginPath(); c.arc(X(middle), Z(-depth), R * k, 0, 7); c.stroke();
  if (plan && !trouble.length) {
    const s = Math.sin(plan.angle), q = Math.cos(plan.angle);
    const place = (v) => ((board.x[i] + (v + plan.offset) * s) / q) * s + (v + plan.offset) * q;
    plan.cuts.forEach((p, n) => {
      const u = board.x[i] / q;
      if (u < p.start || u > p.start + p.length) return;
      c.fillStyle = COLOURS[n];
      c.globalAlpha = 0.55;
      c.fillRect(X(place(p.low)), Z(T), p.width * k, T * k);
      c.globalAlpha = 1;
    });
    c.restore();
    c.save();
    c.fillStyle = '#ff5b1f';
    plan.blades.forEach((b) => {
      const v = b - plan.blades[0] - machine.kerf / 2;
      c.fillRect(X(place(v)) - Math.max(machine.kerf * k, 2) / 2, Z(T) - 14, Math.max(machine.kerf * k, 2), T * k + 28);
    });
  }
  c.restore();
  c.fillStyle = '#1d201c';
  c.font = `500 16px ${FONT}`;
  c.textAlign = 'center';
  const clean = face[0] === null ? 'no clean face here' : `${(face[1] - face[0]).toFixed(0)} mm clean, ${(hi - lo).toFixed(0)} mm in all, ${T.toFixed(0)} mm thick`;
  c.fillText(clean, w / 2, h - 6);
}

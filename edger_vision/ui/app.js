import { connect } from './source.js';
import { COLOURS, drawBoard, drawSlice, euro } from './draw.js';

const $ = (id) => document.getElementById(id);
const calm = matchMedia('(prefers-reduced-motion: reduce)');
const view = { image: null, result: null, products: [], machine: null, x: null };
let source, original, state, everything = false, began = 0, scale;

const el = (tag, text, className) => Object.assign(document.createElement(tag), { textContent: text ?? '', className: className ?? '' });
const signed = (v) => `${v > 0 ? '+' : v < 0 ? '−' : ''}${Math.abs(v).toFixed(1)}`;

function paint(now = performance.now()) {
  const t = calm.matches ? 1 : (now - began) / 1500;
  scale = drawBoard($('board'), view, t);
  if (t < 1) requestAnimationFrame(paint);
}

function repaint() {
  paint();
  drawSlice($('slice'), view);
  $('place').textContent = view.x === null ? '' : `at ${(view.x / 1000).toFixed(2)} m`;
}

/** Everything that depends on the board and its cuts. */
function showResult() {
  const { result: r, products, machine } = view;
  if (!r) return;
  const { board, plan, trouble } = r;
  $('which').textContent = board
    ? `Board ${r.number}, ${board.thickness.toFixed(0)} mm thick, ${((board.ends[1] - board.ends[0]) / 1000).toFixed(2)} m long`
    : `Board ${r.number}`;
  $('alarm').hidden = !trouble.length;
  $('alarm').textContent = trouble.length ? `Left to the operator: ${trouble.join('; ')}` : '';

  const cuts = plan && !trouble.length ? plan.cuts : [];
  $('value').textContent = cuts.length ? euro(plan.value) : 'No cuts';
  const gain = (v) => plan.value - v;
  $('versus').textContent = !cuts.length ? ''
    : gain(plan.simple) > 0.005 ? `${euro(gain(plan.simple))} more than taking the best piece first`
    : gain(plan.straight) > 0.005 ? `${euro(gain(plan.straight))} more than without turning the board`
    : 'Taking the best piece first would earn the same here';
  $('pieces').replaceChildren(...cuts.map((c, i) => {
    const tr = el('tr'), name = el('td');
    const chip = el('span', '', 'chip');
    chip.style.background = COLOURS[i];
    name.append(chip, products[c.line].name);
    tr.append(name, el('td', `${(c.length / 1000).toFixed(2)} m`, 'n'), el('td', euro(c.value), 'n'));
    return tr;
  }));

  const lines = !cuts.length ? [['Status', trouble.length ? 'by hand' : 'nothing worth cutting']] : [
    ['Status', 'cut'],
    ['Positioner 1', `${signed(plan.shifts[0])} mm`],
    ['Positioner 2', `${signed(plan.shifts[1])} mm`],
    ...plan.blades.map((b, i) => [`Blade ${i + 1}`, `${signed(b)} mm`]),
  ];
  $('telegram').replaceChildren(...lines.flatMap(([k, v]) => [el('dt', k), el('dd', v)]));
  showList();
  repaint();
}

function showList() {
  const { products, result: r } = view;
  const fits = new Set(r?.plan?.fits ?? []), used = new Set(r?.trouble.length ? [] : r?.plan?.cuts.map((c) => c.line));
  $('all').textContent = everything ? 'Only lines for this board' : `All ${products.length} lines`;
  $('all').setAttribute('aria-pressed', everything);
  $('rows').replaceChildren(...products.flatMap((p, i) => {
    if (!everything && r?.board && !(fits.has(i) || Math.abs(p.thickness - r.board.thickness) <= 2.5)) return [];
    const tr = el('tr', '', used.has(i) ? 'used' : fits.has(i) ? '' : 'other');
    const m = p.lengths.map((v) => v / 1000), a = Math.min(...m), b = Math.max(...m);
    const wane = p.wane && p.wane_share ? `${p.wane} mm on ${Math.round(p.wane_share * 100)} % of the length` : 'none';
    tr.append(el('td', p.name), el('td', a === b ? a.toFixed(1) : `${a.toFixed(1)} to ${b.toFixed(1)}`), el('td', wane));
    for (const [key, label, max] of [['price', 'Price', 2000], ['need', 'Pieces needed', 9999]]) {
      const td = el('td', '', 'n'), input = el('input');
      Object.assign(input, { type: 'number', min: 0, max, step: 1, value: p[key] ?? '', placeholder: key === 'need' ? 'any' : '' });
      input.setAttribute('aria-label', `${label}, ${p.name}`);
      input.dataset.key = `${i}.${key}`;
      input.oninput = () => {
        if (!input.validity.valid || (key === 'price' && input.value === '')) return;
        const next = { ...view.products[i], [key]: input.value === '' ? null : Number(input.value) };
        change(view.products.map((q, k) => (k === i ? next : q)), view.machine);
      };
      td.append(input);
      tr.append(td);
    }
    return [tr];
  }));
}

let timer, latest = 0;
/** Works out new cuts for this board after the list or the saw has changed. */
function change(products, machine) {
  view.products = products;
  view.machine = machine;
  $('reset').hidden = false;
  clearTimeout(timer);
  timer = setTimeout(async () => {
    const mine = ++latest, board = view.result?.board;
    $('busy').textContent = state?.recorded && !source.ready ? 'Loading Python, a few seconds the first time' : '';
    try {
      const plan = await source.replan(board, products, machine);
      source.ready = true;
      if (mine !== latest) return;
      $('busy').textContent = '';
      if (plan && board === view.result?.board) {
        view.result = { ...view.result, plan };
        const focus = document.activeElement?.dataset?.key, typed = document.activeElement?.value;
        showResult();
        const input = focus && document.querySelector(`[data-key="${focus}"]`);
        if (input) { input.focus(); input.value = typed; }
      }
    } catch (e) {
      if (mine === latest) $('busy').textContent = `No new cuts: ${e.message}`;
    }
  }, 250);
}

function showSaw() {
  for (const key of ['kerf', 'blades', 'turn', 'margin']) if (document.activeElement !== $(key)) $(key).value = view.machine[key];
}

async function show(next) {
  if (next.offline) {
    $('lights').replaceChildren(el('li', 'The vision program does not answer', 'bad'));
    return;
  }
  state = next;
  $('intro').hidden = !next.simulated;
  $('run').textContent = next.running ? 'Stop the line' : 'Run the line';
  $('next').disabled = next.running && !next.recorded;
  if ($('reset').hidden) original = { products: next.products, machine: next.machine };
  Object.assign(view, { products: next.products, machine: next.machine });
  showSaw();
  const r = next.result;
  const lights = [el('li', next.link ? 'PLC linked' : 'No link to the PLC', next.link ? '' : 'bad')];
  if (r?.board) {
    lights.push(el('li', `Cameras had moved the picture by ${r.drift.toFixed(1)} mm, corrected`));
    if (!next.recorded) lights.push(el('li', `${((r.times.edges ?? 0) + (r.times.cuts ?? 0)).toFixed(1)} s from pictures to cuts`));
  }
  $('lights').replaceChildren(...lights);
  if (!r || r.number === view.result?.number) return showList();
  const image = new Image();
  if (next.picture) {
    image.src = next.picture;
    await image.decode().catch(() => {});
  }
  view.image = next.picture ? image : null;
  view.result = r;
  const first = r.plan?.cuts[0];
  view.x = r.board ? (first ? first.start + first.length * 0.4 : (r.board.ends[0] + r.board.ends[1]) / 2) : null;
  began = performance.now();
  showResult();
}

$('run').onclick = async () => {
  state.running = !state.running;
  $('run').textContent = state.running ? 'Stop the line' : 'Run the line';
  $('next').disabled = state.running && !state.recorded;
  await source.run(state.running);
};
$('next').onclick = () => source.next();
$('all').onclick = () => { everything = !everything; showList(); };
$('reset').onclick = () => {
  change(original.products, original.machine);
  showSaw();
  $('reset').hidden = true;
};
for (const key of ['kerf', 'blades', 'turn', 'margin']) {
  $(key).oninput = () => $(key).validity.valid && $(key).value !== '' && change(view.products, { ...view.machine, [key]: Number($(key).value) });
}

const point = (e) => {
  const b = view.result?.board;
  if (!b || !scale) return;
  view.x = Math.min(Math.max(scale.toX(e.offsetX), b.x[0]), b.x.at(-1));
  repaint();
};
$('board').onpointermove = point;
$('board').onpointerdown = point;
$('board').onkeydown = (e) => {
  const step = { ArrowLeft: -20, ArrowRight: 20 }[e.key], b = view.result?.board;
  if (!step || !b) return;
  e.preventDefault();
  view.x = Math.min(Math.max(view.x + step, b.x[0]), b.x.at(-1));
  repaint();
};
new ResizeObserver(repaint).observe($('stage'));
document.fonts.ready.then(repaint);
source = await connect(show);

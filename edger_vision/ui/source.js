// Where the boards come from: the vision PC, or a recorded run with the optimiser in the browser.

async function json(response) {
  if (!response.ok) throw new Error(await response.text() || response.statusText);
  return response.json();
}

const post = (url, body) =>
  fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }).then(json);

/** The program on the vision PC. */
class Live {
  constructor(show) {
    this.show = show;
    this.version = -1;
    this.follow();
  }

  async follow() {
    for (;;) {
      try {
        const s = await json(await fetch(`api/state?since=${this.version}`));
        if (s.version !== this.version) this.show({ ...s, picture: s.picture });
        this.version = s.version;
      } catch {
        this.show({ offline: true });
        await new Promise((r) => setTimeout(r, 1500));
      }
    }
  }

  replan = (_, products, machine) => post('api/settings', { products, machine });
  run = (running) => post('api/line', { running });
  next = () => post('api/line', { running: false, next: true });
}

/** Boards measured earlier. New cuts are worked out here by the same Python file the machine uses. */
class Recorded {
  constructor(show, run) {
    this.show = show;
    this.data = run;
    this.at = -1;
    this.running = true;
    this.products = run.products;
    this.machine = run.machine;
    this.waiting = new Map();
    this.next();
  }

  step = async () => {
    this.at = (this.at + 1) % this.data.boards.length;
    const b = this.data.boards[this.at];
    const changed = this.products !== this.data.products || this.machine !== this.data.machine;
    const plan = changed && b.result.board ? await this.replan(b.result.board, this.products, this.machine) : b.result.plan;
    this.show({ link: true, running: this.running, simulated: true, recorded: true, products: this.products, machine: this.machine,
      picture: b.picture, result: { ...b.result, plan } });
    clearTimeout(this.timer);
    if (this.running) this.timer = setTimeout(this.step, 7000);
  };

  run = async (running) => {
    this.running = running;
    clearTimeout(this.timer);
    if (running) this.timer = setTimeout(this.step, 400);
  };

  next = () => this.step();

  replan = (board, products, machine) => {
    this.products = products;
    this.machine = machine;
    if (!this.worker) {
      this.worker = new Worker('worker.js');
      this.worker.onmessage = ({ data: { id, result, error } }) => {
        const { resolve, reject } = this.waiting.get(id);
        this.waiting.delete(id);
        error ? reject(new Error(error)) : resolve(result);
      };
    }
    const id = (this.count = (this.count ?? 0) + 1);
    return new Promise((resolve, reject) => {
      this.waiting.set(id, { resolve, reject });
      this.worker.postMessage({ id, board, products, machine });
    });
  };
}

export async function connect(show) {
  const run = await fetch('run.json').then((r) => (r.ok ? r.json() : null), () => null);
  return run ? new Recorded(show, run) : new Live(show);
}

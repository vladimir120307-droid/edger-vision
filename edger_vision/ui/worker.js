// Runs optimise.py from the package in the browser.
const PYODIDE = 'https://cdn.jsdelivr.net/pyodide/v0.29.5/full/';
importScripts(PYODIDE + 'pyodide.js');

const ready = (async () => {
  const py = await loadPyodide({ indexURL: PYODIDE });
  await py.loadPackage('numpy');
  py.FS.mkdirTree('/app/edger_vision');
  for (const file of ['__init__.py', 'optimise.py', 'view.py']) {
    py.FS.writeFile(`/app/edger_vision/${file}`, await (await fetch(`edger_vision/${file}`)).text());
  }
  return py.runPython(`
import json, sys
sys.path.insert(0, "/app")
from edger_vision.view import replan
lambda text: json.dumps(replan(**json.loads(text)))
`);
})();

onmessage = async ({ data: { id, board, products, machine } }) => {
  try {
    const replan = await ready;
    postMessage({ id, result: JSON.parse(replan(JSON.stringify({ board, rows: products, machine }))) });
  } catch (e) {
    postMessage({ id, error: String(e.message ?? e) });
  }
};

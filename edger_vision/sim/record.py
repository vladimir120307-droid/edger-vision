"""Writes the demo page: the operator's screen with a recorded run instead of a machine behind it."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import cv2

from .. import optimise, view
from ..station import Station, load_calibration
from .line import SimLine

PACKAGE = Path(__file__).parents[1]
CHOSEN = (8, 24, 1, 31, 28, 49, 2, 45, 19, 15, 26, 5)  # all thicknesses, and one board that sticks out of the picture


def record(folder, calibration, products, numbers) -> None:
    out = Path(folder)
    shutil.copytree(PACKAGE / "ui", out, dirs_exist_ok=True)
    (out / "edger_vision").mkdir(exist_ok=True)
    for name in ("__init__.py", "optimise.py", "view.py"):
        shutil.copy(PACKAGE / name, out / "edger_vision" / name)
    line = SimLine(mishaps=True)
    station = Station(load_calibration(calibration), products, line.grab, line.thickness)
    machine = optimise.Machine()
    boards = []
    for n, seed in enumerate(numbers, 1):
        o = station.work(seed)
        o.number = n
        name = f"board-{n}.webp"
        small = cv2.resize(o.picture, None, fx=2 / 3, fy=2 / 3, interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(out / name), small, [cv2.IMWRITE_WEBP_QUALITY, 74])
        boards.append({"picture": name, "result": view.outcome_data(o, products, machine)})
        print(f"board {n}: {len(o.plan.cuts)} pieces {o.trouble or ''}", flush=True)
    run = {
        "products": [view.product_data(p) for p in products],
        "machine": view.machine_data(machine),
        "boards": boards,
    }
    (out / "run.json").write_text(json.dumps(run, separators=(",", ":")), encoding="utf-8")


if __name__ == "__main__":
    import sys

    from ..cli import _calibration, _products

    calibration = sys.argv[2] if len(sys.argv) > 2 else None
    record(sys.argv[1], _calibration(calibration), _products(None), [int(n) for n in sys.argv[3:]] or CHOSEN)

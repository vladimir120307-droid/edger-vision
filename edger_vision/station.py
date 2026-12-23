"""The station: from the trigger of the PLC to the cuts on their way back to it."""

from __future__ import annotations

import csv
import io
import json
import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from . import telegram as tg
from .calibrate import Watch
from .layout import Layout
from .measure import Board, NoBoard, measure
from .optimise import EMPTY, Machine, Plan, Product, plan

log = logging.getLogger(__name__)
DRIFT_LIMIT = 8.0  # mm the picture may move before the cameras have to be calibrated again


@dataclass
class Outcome:
    """Everything known about one board."""

    number: int
    board: Board | None
    plan: Plan
    trouble: list[str]
    drift: float  # mm the cameras had moved
    times: dict[str, float]  # seconds
    telegram: dict = field(default_factory=dict)
    picture: np.ndarray | None = None  # 1 mm per pixel, y up

    @property
    def by_hand(self) -> bool:
        return bool(self.trouble)


def read_list(text: str) -> list[Product]:
    """A cutting list from CSV with a header line. Lengths are separated by spaces."""
    out = []
    for n, row in enumerate(csv.DictReader(io.StringIO(text)), start=2):
        try:
            need = (row.get("need") or "").strip()
            p = Product(
                name=row["name"].strip(),
                thickness=float(row["thickness"]),
                width=float(row["width"]),
                lengths=tuple(float(v) for v in row["lengths"].split()),
                price=float(row["price"]),
                wane=float(row.get("wane") or 0),
                wane_share=float(row.get("wane_share") or 0),
                need=int(need) if need else None,
            )
        except (KeyError, ValueError, AttributeError) as e:
            raise ValueError(f"cutting list, line {n}: {e}") from None
        if not p.lengths or min(p.lengths) <= 0 or p.width <= 0 or p.thickness <= 0:
            raise ValueError(f"cutting list, line {n}: sizes must be above zero")
        out.append(p)
    return out


def write_list(products) -> str:
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(["name", "thickness", "width", "lengths", "price", "wane", "wane_share", "need"])
    for p in products:
        lengths = " ".join(f"{v:g}" for v in p.lengths)
        need = "" if p.need is None else p.need
        w.writerow(
            [
                p.name,
                f"{p.thickness:g}",
                f"{p.width:g}",
                lengths,
                f"{p.price:g}",
                f"{p.wane:g}",
                f"{p.wane_share:g}",
                need,
            ]
        )
    return out.getvalue()


def save_calibration(path, watches: list[Watch]) -> None:
    Path(path).write_text(json.dumps([w.to_json() for w in watches]), encoding="utf-8")


def load_calibration(path) -> list[Watch]:
    return [Watch.from_json(d) for d in json.loads(Path(path).read_text(encoding="utf-8"))]


def checked(machine: Machine) -> Machine:
    if machine.blades > tg.SLOTS + 1:
        raise ValueError(f"the telegram has room for {tg.SLOTS + 1} blades, not {machine.blades}")
    return machine


class Station:
    """grab() takes the pictures and thickness() reads the laser. Both come from the machine or the simulator.

    grab returns one array per camera, 2 x height x width: lit from the low side, lit from the high side.
    """

    def __init__(
        self,
        watches: list[Watch],
        products: list[Product],
        grab: Callable[[int], list[np.ndarray]],
        thickness: Callable[[int], float],
        machine: Machine | None = None,
        layout: Layout | None = None,
        done: Callable[[Outcome], None] = lambda _: None,
    ):
        self.watches, self.products = watches, products
        self.grab, self.thickness, self.done = grab, thickness, done
        self.machine, self.layout = checked(machine or Machine()), layout or Layout()
        self.lock = threading.Lock()  # the cutting list may change between two boards

    def work(self, number: int) -> Outcome:
        """Pictures, edges and cuts for one board."""
        times, trouble = {}, []
        t = time.perf_counter()
        shots, thickness = self.grab(number), self.thickness(number)
        t = _lap(times, "pictures", t)
        cameras, drift = [], 0.0
        for k, (watch, shot) in enumerate(zip(self.watches, shots)):
            cam, moved, seen = watch.correct(shot)
            if seen < 3:
                trouble.append(f"camera {k + 1}: {seen} frame markers in sight, 3 are needed")
            elif moved > DRIFT_LIMIT:
                trouble.append(f"camera {k + 1} has moved by {moved:.0f} mm, calibrate it again")
            cameras.append(cam)
            drift = max(drift, 0.0 if np.isnan(moved) else moved)
        with self.lock:
            products, machine = list(self.products), self.machine
        board, best, picture = None, EMPTY, None
        try:
            board = measure(shots, cameras, thickness, self.layout)
            trouble += board.trouble
            picture = board.picture
            t = _lap(times, "edges", t)
            best = plan(board.x, board.clean, board.ends, thickness, products, machine)
            _lap(times, "cuts", t)
        except NoBoard as e:
            trouble.append(str(e))
            picture = e.picture
        out = Outcome(number, board, best, trouble, drift, times, picture=picture)
        # Better no cut than a wrong one: with any doubt the operator decides.
        ends = board.ends if board else None
        out.telegram = tg.result(0, number, thickness, ends, None if trouble else best, products)
        return out

    def book(self, outcome: Outcome) -> None:
        """Takes the pieces off the cutting list."""
        if outcome.by_hand:
            return
        with self.lock:
            for c in outcome.plan.cuts:
                for i, p in enumerate(self.products):
                    if p.name == c.product.name and p.need:
                        self.products[i] = replace(p, need=p.need - 1)

    def run(self, link, stop: threading.Event) -> None:
        """Serves one connection to the PLC until it breaks or stop is set."""
        while not stop.is_set():
            trigger = link.wait(0.5)
            if trigger is None:
                continue
            start = time.perf_counter()
            try:
                outcome = self.work(trigger["board"])
            except Exception as e:  # a bug or a broken camera must not stop the saw
                log.exception("board %s", trigger["board"])
                outcome = Outcome(trigger["board"], None, EMPTY, [f"{type(e).__name__}: {e}"], 0.0, {})
                outcome.telegram = tg.result(0, trigger["board"], 0.0, None, None, [])
            outcome.telegram["counter"] = trigger["counter"]
            link.send(outcome.telegram)
            outcome.times["total"] = time.perf_counter() - start
            self.book(outcome)
            self.done(outcome)


def _lap(times: dict, name: str, since: float) -> float:
    now = time.perf_counter()
    times[name] = now - since
    return now

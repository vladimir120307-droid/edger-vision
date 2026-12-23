"""Compares the measured edges and the chosen cuts with the truth, on simulated boards."""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np

from . import optimise
from .measure import measure
from .sim.line import SimLine
from .station import Station, load_calibration

_ready: dict = {}


def _start(calibration, products):
    import cv2

    cv2.setNumThreads(4)
    line = SimLine()
    _ready.update(line=line, station=Station(load_calibration(calibration), products, line.grab, line.thickness))


def too_much_wane(board, cut, plan) -> float:
    """Millimetres by which the true wane on a piece goes beyond what its product allows."""
    u = np.arange(cut.start, cut.start + cut.length, 2.0)
    over = []
    for side in (0, 1):
        x, y = plan.to_board(u, np.full_like(u, cut.low + side * cut.product.width))
        edge = board.edges_at(x, "clean")[side]
        over.append(np.nan_to_num((edge - y) * (1 - 2 * side), nan=99.0))
    over = np.array(over)
    p = cut.product
    allowed = p.wane if p.wane_share else 0.0
    # The share of the length may be used up by the largest wane, the rest has to be clean.
    rest = np.sort(over.ravel())[::-1][int(p.wane_share * u.size) :]
    return float(max(over.max() - allowed, rest[0]))


def one(number: int) -> dict:
    line, station = _ready["line"], _ready["station"]
    shots, thickness = line.grab(number), line.thickness(number)
    grab, laser = station.grab, station.thickness
    station.grab, station.thickness = lambda _: shots, lambda _: thickness
    out = station.work(number)
    station.grab, station.thickness = grab, laser
    b, true = out.board, line.board(number)
    r = {"number": number, "trouble": out.trouble, "times": out.times, "drift": out.drift}
    if b is None:
        return r
    full = np.isfinite(true.edges_at(b.x, "clean")).all(axis=0)
    wide = np.ptp(true.edges_at(b.x, "clean"), axis=0) > 40
    ends = np.array([true.x0, true.x0 + true.length * np.cos(true.angle)])
    r["outer"] = (b.outer - true.edges_at(b.x, "outer")).ravel()
    r["clean"] = (b.clean - true.edges_at(b.x, "clean"))[:, full & wide].ravel()
    r["ends"] = np.array(b.ends) - ends
    stale = measure(shots, [w.camera for w in station.watches], thickness, station.layout)
    r["stale"] = (stale.outer - true.edges_at(stale.x, "outer")).ravel()
    xs = np.arange(ends[0] + 2.5, ends[1] - 2.5, 5.0)
    truth = (xs, true.edges_at(xs, "clean"), tuple(ends), true.thickness, station.products)
    exact = replace(station.machine, margin=0.0)
    r["value"] = {
        "chosen": out.plan.value,
        "straight": optimise.plan(b.x, b.clean, b.ends, thickness, station.products, station.machine, turn=0).value,
        "greedy": optimise.greedy(b.x, b.clean, b.ends, thickness, station.products, station.machine),
        "perfect": optimise.plan(*truth, exact).value,
    }
    r["wane"] = [too_much_wane(true, c, out.plan) for c in out.plan.cuts]
    return r


def run(calibration, products, count: int, say=print) -> dict:
    """Measures `count` boards and returns a summary."""
    start = time.perf_counter()
    workers = max(1, min(3, (os.cpu_count() or 2) // 4))
    rows = []
    with ProcessPoolExecutor(workers, initializer=_start, initargs=(calibration, products)) as pool:
        for r in pool.map(one, range(1, count + 1)):
            rows.append(r)
            say(f"\r{len(rows)} of {count} boards", end="", flush=True)
    say()
    seen = [r for r in rows if "outer" in r]

    def spread(name):
        e = np.concatenate([r[name] for r in seen])
        e = np.abs(e[np.isfinite(e)])
        return {
            "typical": round(float(np.sqrt((e**2).mean())), 2),
            "p99": round(float(np.quantile(e, 0.99)), 2),
            "within_1mm": round(float((e <= 1).mean()) * 100, 2),
        }

    value = {k: sum(r["value"][k] for r in seen) for k in ("chosen", "straight", "greedy", "perfect")}
    wane = np.array([w for r in seen for w in r["wane"]])
    work = [r["times"]["edges"] + r["times"].get("cuts", 0) for r in seen]
    return {
        "boards": count,
        "by_hand": sum(bool(r["trouble"]) for r in rows),
        "edges": {k: spread(k) for k in ("outer", "clean", "ends", "stale")},
        "seconds": {"mean": round(float(np.mean(work)), 2), "worst": round(float(np.max(work)), 2)},
        "value_vs_greedy": round((value["chosen"] / value["greedy"] - 1) * 100, 1),
        "value_vs_straight": round((value["chosen"] / value["straight"] - 1) * 100, 1),
        "value_vs_perfect": round((value["chosen"] / value["perfect"] - 1) * 100, 1),
        "pieces": int(wane.size),
        "pieces_over_1mm": int((wane > 1).sum()),
        "worst_wane": round(float(wane.max()), 2) if wane.size else 0.0,
        "took": round(time.perf_counter() - start),
        "reasons": sorted({t for r in rows for t in r["trouble"]}),
    }


def table(s: dict) -> str:
    names = {
        "clean": "edge of the clean face",
        "outer": "outer edge",
        "ends": "ends of the board",
        "stale": "outer edge, cameras not corrected",
    }
    out = [f"{s['boards']} simulated boards, {s['by_hand']} left to the operator", ""]
    out.append(f"{'':36}{'typical':>9}{'99 of 100':>11}{'within 1 mm':>13}")
    for k, label in names.items():
        e = s["edges"][k]
        out.append(f"{label:36}{e['typical']:>6} mm{e['p99']:>8} mm{e['within_1mm']:>11} %")
    out += [
        "",
        f"from pictures to cuts: {s['seconds']['mean']} s on average, {s['seconds']['worst']} s at worst",
        f"value of the cuts: {s['value_vs_greedy']:+} % against taking the best piece first,",
        f"                   {s['value_vs_straight']:+} % against not turning the board,",
        f"                   {s['value_vs_perfect']:+} % against the best cuts for the true edges",
        f"pieces with more than 1 mm of wane beyond their rule: {s['pieces_over_1mm']} of {s['pieces']}",
    ]
    return "\n".join(out)


def save(s: dict, path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(s, f, indent=2)

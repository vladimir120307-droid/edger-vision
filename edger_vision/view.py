"""Boards and cuts as plain data for the screen. Runs on the machine and in the browser."""

from __future__ import annotations

from dataclasses import asdict, replace

import numpy as np

from .optimise import Machine, Plan, Product, greedy, plan, usable


def _numbers(a) -> list:
    return [None if np.isnan(v) else round(float(v), 1) for v in a]


def _array(a) -> np.ndarray:
    return np.array([np.nan if v is None else v for v in a], float)


def board_data(board) -> dict:
    return {
        "x": _numbers(board.x),
        "outer": [_numbers(e) for e in board.outer],
        "clean": [_numbers(e) for e in board.clean],
        "seen": [_numbers(e) for e in board.seen],
        "ends": [round(float(e), 1) for e in board.ends],
        "thickness": round(float(board.thickness), 1),
    }


def plan_data(p: Plan, products) -> dict:
    return {
        "angle": p.angle,
        "offset": p.offset,
        "value": round(p.value, 2),
        "room": round(p.room, 1),
        "blades": [round(b, 1) for b in p.blades],
        "shifts": [round(s, 1) for s in p.shifts],
        "cuts": [
            {
                "line": products.index(c.product),
                "low": c.low,
                "width": c.product.width,
                "start": c.start,
                "length": c.length,
                "value": round(c.value, 2),
            }
            for c in p.cuts
        ],
    }


def products_from(rows) -> list[Product]:
    return [Product(**{**r, "lengths": tuple(r["lengths"])}) for r in rows]


def replan(board: dict, rows: list, machine: dict) -> dict:
    """The best cuts for a board already measured, with another cutting list or another machine."""
    products = products_from(rows)
    m = replace(Machine(), **{k: v for k, v in machine.items() if v is not None})
    x, clean = _array(board["x"]), np.array([_array(e) for e in board["clean"]])
    where = (x, clean, tuple(board["ends"]), board["thickness"], products, m)
    out = plan_data(plan(*where), products)
    out["simple"] = round(greedy(*where), 2)
    out["straight"] = round(plan(*where, turn=0.0).value, 2)
    out["fits"] = [products.index(p) for p in usable(products, board["thickness"], m)]
    return out


def machine_data(m: Machine) -> dict:
    return {k: v for k, v in asdict(m).items() if k in ("kerf", "blades", "gap", "turn", "margin")}


def product_data(p: Product) -> dict:
    return {**asdict(p), "lengths": list(p.lengths)}


def outcome_data(o, products, machine: Machine) -> dict:
    """What the screen shows about one board."""
    data = {"number": o.number, "trouble": o.trouble, "drift": round(o.drift, 1), "board": None, "plan": None}
    data["times"] = {k: round(v, 3) for k, v in o.times.items()}
    if o.board:
        data["board"] = board_data(o.board)
        data["plan"] = replan(data["board"], [product_data(p) for p in products], machine_data(machine))
    return data

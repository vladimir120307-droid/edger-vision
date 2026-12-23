"""Chooses the cuts that are worth the most.

A multi-blade edger cuts a board into parallel strips in one pass. For every angle at which the
board can be fed and every place of a strip across it, the longest piece of each product that
fits is known from the measured edges. A dynamic programme over the width then finds the best
row of strips for that angle, blades and kerfs included. No pattern on the grid is left out.

Only NumPy is used here, so the same file runs on the machine and in a browser.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Product:
    """One line of the cutting list."""

    name: str
    thickness: float  # mm
    width: float  # mm
    lengths: tuple[float, ...]  # mm
    price: float  # per cubic metre
    wane: float = 0.0  # mm of wane allowed on the edges of the upper face
    wane_share: float = 0.0  # on this share of the length at most, both edges added up
    need: int | None = None  # pieces still needed, None for no limit


@dataclass(frozen=True)
class Machine:
    kerf: float = 4.0  # mm lost in each cut
    blades: int = 5
    gap: float = 40.0  # smallest distance between two blades
    turn: float = 0.8  # degrees the board may be turned away from its own middle line, each way
    trim: float = 10.0  # mm lost at each end
    margin: float = 0.5  # mm kept between a piece and the measured edge
    fixed: float | None = None  # place of the lowest blade if it cannot move, otherwise cuts are centred on y = 0
    stations: tuple[float, float] = (600.0, 3000.0)  # x of the two positioners that shift the board
    thickness_tolerance: float = 2.5

    def __post_init__(self):
        if self.kerf <= 0 or self.blades < 2 or self.stations[0] == self.stations[1]:
            raise ValueError("a saw needs a kerf above zero, two blades and two different positioners")
        if min(self.gap, self.turn, self.trim, self.margin, self.thickness_tolerance) < 0:
            raise ValueError("gap, turn, trim, margin and thickness_tolerance cannot be negative")


@dataclass(frozen=True)
class Cut:
    product: Product
    low: float  # mm from the line y = 0 of the plan to the low edge of the piece
    start: float  # mm along the cutting line
    length: float
    value: float


@dataclass(frozen=True)
class Plan:
    """The cuts in the frame of the turned board. `angle` and `offset` tie it to the board as it lies:
    a point (u, v) of the plan is at x = u cos(angle) - (v + offset) sin(angle),
    y = u sin(angle) + (v + offset) cos(angle)."""

    angle: float  # radians
    offset: float
    cuts: tuple[Cut, ...]
    blades: tuple[float, ...]  # middle of each blade, mm from the saw's centre line
    shifts: tuple[float, float]  # how far each positioner moves the board
    value: float
    room: float  # mm the board may be off before a piece gets too much wane

    def to_board(self, u, v):
        c, s = np.cos(self.angle), np.sin(self.angle)
        return u * c - (v + self.offset) * s, u * s + (v + self.offset) * c


EMPTY = Plan(0.0, 0.0, (), (), (0.0, 0.0), 0.0, 0.0)
CELL = 20.0  # mm along the board
STEP = 0.5  # mm across it
TURN = 0.05  # degrees between two angles


class Outline:
    """The clean face turned by one angle: the tightest low and high edge in every cell along it."""

    def __init__(self, x, clean, ends, angle: float, m: Machine):
        c, s = np.cos(angle), np.sin(angle)
        ok = ~np.isnan(clean).any(axis=0)
        middle = clean[:, ok].mean(axis=0) if ok.any() else np.zeros(1)
        self.u0 = ends[0] * c + middle[0] * s + m.trim
        n = max(int((ends[1] * c + middle[-1] * s - m.trim - self.u0) // CELL), 0)
        self.low, self.high = np.full(n, np.inf), np.full(n, -np.inf)
        if n == 0 or ok.sum() < 2:
            return
        at = self.u0 + np.arange(n * 4 + 1) * CELL / 4
        gone = np.interp(at * c, x, (~ok).astype(float)) > 0
        cells = np.arange(n)[:, None] * 4 + np.arange(5)
        for k, (e, worst) in enumerate(((clean[0], np.inf), (clean[1], -np.inf))):
            v = np.where(gone, worst, np.interp(at, x[ok] * c + e[ok] * s, e[ok] * c - x[ok] * s))[cells]
            if k == 0:
                self.low = v.max(axis=1) + m.margin
            else:
                self.high = v.min(axis=1) - m.margin

    def short(self, places, side: int, wane: float) -> np.ndarray:
        """Running count of the cells where the face ends more than `wane` before each of the places."""
        places = np.asarray(places, float)[:, None]
        bad = self.low > places + wane + 1e-6 if side == 0 else self.high < places - wane - 1e-6
        out = np.zeros((len(places), self.low.size + 1), np.int16)
        np.cumsum(bad, axis=1, dtype=np.int16, out=out[:, 1:])
        return out

    def longest(self, p: Product, low_counts, high_counts) -> tuple[np.ndarray, np.ndarray]:
        """The longest piece of p at every place across the board: its length in cells and its first cell.

        The counts come from `short`, for the places of the low and of the high edge of the piece,
        first with the wane the product allows and then, if it allows any, without wane.
        """
        n = self.low.size
        rows = low_counts[0].shape[0]
        best, first = np.zeros(rows, int), np.zeros(rows, int)
        sizes = sorted({_cells(length) for length in p.lengths}, reverse=True)
        sizes = [k for k in sizes if k <= n]
        if not sizes or not rows:
            return best, first

        def fitting(rows, k):
            fits = None
            for lo, hi, share in zip(low_counts, high_counts, (0.0, p.wane_share)):
                t = lo[rows] + hi[rows]
                now = t[:, k:] - t[:, :-k] <= int(share * k)
                fits = now if fits is None else fits & now
            return fits

        # Where the shortest piece does not fit, no other does.
        todo = np.flatnonzero(fitting(np.arange(rows), sizes[-1]).any(axis=1))
        for k in sizes:
            if not todo.size:
                break
            fits = fitting(todo, k)
            hit = fits.any(axis=1)
            best[todo[hit]] = k
            first[todo[hit]] = _middle_of_run(fits[hit])
            todo = todo[~hit]
        return best, first

    def at(self, low, p: Product):
        """Value, length and first cell of the longest piece of p with its low edge at any given places."""
        low = np.asarray(low, float)
        slacks = _slacks(p)
        counts = [[self.short(low + side * p.width, side, w) for w in slacks] for side in (0, 1)]
        cells, first = self.longest(p, *counts)
        table = _worth(p)
        return table[cells, 0], table[cells, 1], first


def _cells(length: float) -> int:
    return int(np.ceil(length / CELL - 1e-9))


def _slacks(p: Product) -> tuple[float, ...]:
    return (p.wane, 0.0) if p.wane > 0 and p.wane_share > 0 else (0.0,)


def _worth(p: Product) -> np.ndarray:
    """Value and length of a piece by its number of cells."""
    table = np.zeros((max(map(_cells, p.lengths)) + 1, 2))
    for length in sorted(p.lengths):
        table[_cells(length)] = length * p.width * p.thickness * 1e-9 * p.price, length
    return table


def _middle_of_run(fits) -> np.ndarray:
    """For each row the middle of the first run of true values."""
    a = fits.argmax(axis=1)
    after = ~fits & (np.arange(fits.shape[1]) > a[:, None])
    b = np.where(after.any(axis=1), after.argmax(axis=1), fits.shape[1])
    return (a + b - 1) // 2


def usable(products, thickness: float, machine: Machine) -> list[Product]:
    """The lines of the cutting list that this board can serve."""
    return [
        p
        for p in products
        if p.need != 0 and p.width >= machine.gap and -0.5 <= thickness - p.thickness <= machine.thickness_tolerance
    ]


def _best_row(lows, tables, products, m: Machine):
    """The best row of strips for one angle.

    after[k][i] is what can still be earned when a blade has just cut at lows[i] and k blades are left.
    Returns the value and the strips as (index of the low edge, product).
    """
    n = lows.size
    kerf, gap = int(np.ceil(m.kerf / STEP - 1e-9)), int(np.ceil(m.gap / STEP))
    after = np.zeros((m.blades, n + 1))
    choice = np.full((m.blades, n + 1), -1)
    skip_to = np.zeros((m.blades, n + 1), int)
    steps = [int(np.ceil(p.width / STEP - 1e-9)) + kerf for p in products]
    for k in range(1, m.blades):
        prev = after[k - 1]
        for j, value in enumerate(tables):
            gain = value + prev[np.minimum(np.arange(n) + steps[j], n)]
            better = (value > 0) & (gain > after[k, :n] + 1e-9)
            after[k, :n][better], choice[k, :n][better] = gain[better], j
        # A strip of waste between two pieces needs a blade of its own.
        reach = np.arange(n + 1) + gap + kerf
        best_from = np.maximum.accumulate(prev[::-1])[::-1]
        at = _argmax_from(prev)
        ok = reach <= n
        waste = np.where(ok, best_from[np.minimum(reach, n)], 0.0)
        better = waste > after[k] + 1e-9
        after[k][better], choice[k][better] = waste[better], -2
        skip_to[k][better] = at[np.minimum(reach, n)][better]
    k = m.blades - 1
    i = int(after[k, :n].argmax())
    value, strips = after[k, i], []
    while k > 0 and i < n and choice[k, i] != -1:
        j = choice[k, i]
        if j == -2:
            i = skip_to[k, i]
        else:
            strips.append((i, j))
            i = min(i + steps[j], n)
        k -= 1
    return float(value), strips


def _argmax_from(a) -> np.ndarray:
    """For each i the place of the largest value in a[i:]."""
    r = a[::-1]
    new = np.concatenate([[True], r[1:] >= np.maximum.accumulate(r)[:-1]])
    return (a.size - 1 - np.maximum.accumulate(np.where(new, np.arange(a.size), 0)))[::-1]


def _tables(o: Outline, lows, products) -> list[np.ndarray]:
    """Value of the best piece of each product at each place of a grid with steps of STEP."""
    shift = [int(np.ceil(p.width / STEP - 1e-9)) for p in products]
    wide = lows[0] + np.arange(lows.size + max(shift)) * STEP
    slacks = {w for p in products for w in _slacks(p)}
    low = {w: o.short(lows, 0, w) for w in slacks}
    high = {w: o.short(wide, 1, w) for w in slacks}
    out = []
    for p, k in zip(products, shift):
        cells, _ = o.longest(p, [low[w] for w in _slacks(p)], [high[w][k : k + lows.size] for w in _slacks(p)])
        out.append(_worth(p)[cells, 0])
    return out


def _grid(o: Outline, products) -> np.ndarray | None:
    good = np.isfinite(o.low) & np.isfinite(o.high)
    if not good.any():
        return None
    slack = max(p.wane for p in products)
    return np.arange(np.floor(o.low[good].min() - slack), o.high[good].max() + slack, STEP)


def _axis(x, clean) -> float:
    ok = ~np.isnan(clean).any(axis=0)
    return float(np.arctan(np.polyfit(x[ok], clean[:, ok].mean(axis=0), 1)[0]))


def plan(x, clean, ends, thickness: float, products, machine: Machine | None = None, turn: float | None = None) -> Plan:
    """The best cuts for a board with the given clean edges (2 x n, low and high, at places x)."""
    m = machine or Machine()
    todo = usable(products, thickness, m)
    if not todo or (~np.isnan(clean).any(axis=0)).sum() < 10:
        return EMPTY
    steps = int(round((m.turn if turn is None else turn) / TURN))
    found = []
    for a in _axis(x, clean) + np.radians(np.arange(-steps, steps + 1) * TURN):
        o = Outline(x, clean, ends, a, m)
        lows = _grid(o, todo)
        if lows is None or lows.size < 2:
            continue
        value, strips = _best_row(lows, _tables(o, lows, todo), todo, m)
        if strips:
            found.append((value, a, o, lows, strips))
    if not found:
        return EMPTY
    top = max(f[0] for f in found)
    rows = [
        _settle(o, a, lows, [(i, todo[j]) for i, j in strips], m) for v, a, o, lows, strips in found if v > top * 0.999
    ]
    # Many rows earn the same. The one with the most room forgives the most.
    return max(rows, key=lambda r: (round(r.value, 4), r.room))


def _settle(o: Outline, angle: float, lows, strips, m: Machine) -> Plan:
    """Places a row of strips to the tenth of a millimetre, in the middle of the room it has."""
    places, blades = [], []
    at = 0.0
    for n, (i, p) in enumerate(strips):
        if n == 0:
            blades.append(-m.kerf / 2)
        else:
            j, q = strips[n - 1]
            waste = lows[i] - (lows[j] + q.width) - int(np.ceil(m.kerf / STEP - 1e-9)) * STEP
            if waste > STEP:  # a strip of waste with a blade on its other side
                at += waste
                blades.append(at - m.kerf / 2)
        places.append(at)
        at += p.width + m.kerf
        blades.append(at - m.kerf / 2)
    tries = np.arange(-4.0, 4.05, 0.1)
    base = lows[strips[0][0]]
    each = [o.at(base + tries + d, p) for d, (_, p) in zip(places, strips)]
    total = np.sum([e[0] for e in each], axis=0)
    good = total >= total.max() - 1e-6
    # The longest run of places that earn the same.
    edges = np.flatnonzero(np.diff(np.pad(good, 1).astype(int))).reshape(-1, 2)
    a, b = edges[np.argmax(edges[:, 1] - edges[:, 0])]
    k = (a + b - 1) // 2
    offset = base + tries[k]
    cuts = tuple(
        Cut(p, d, o.u0 + e[2][k] * CELL, float(e[1][k]), float(e[0][k])) for d, (_, p), e in zip(places, strips, each)
    )
    # On the saw the row lies around the centre line, or against the fixed blade.
    move = m.fixed - blades[0] if m.fixed is not None else -(blades[0] + blades[-1]) / 2
    c, s = np.cos(angle), np.sin(angle)
    shifts = tuple(float(move - (offset + s_x * s) / c) for s_x in m.stations)
    blades = tuple(float(b + move) for b in blades)
    return Plan(float(angle), float(offset), cuts, blades, shifts, float(total[k]), float(b - a - 1) * 0.05)


def greedy(x, clean, ends, thickness: float, products, machine: Machine | None = None) -> float:
    """What a simple rule earns: the single most valuable piece first, then the best that still fits beside it."""
    m = machine or Machine()
    todo = usable(products, thickness, m)
    if not todo or (~np.isnan(clean).any(axis=0)).sum() < 10:
        return 0.0
    o = Outline(x, clean, ends, _axis(x, clean), m)
    lows = _grid(o, todo)
    if lows is None:
        return 0.0
    tables = np.array(_tables(o, lows, todo))
    widths = np.array([p.width for p in todo])[:, None]
    total, blades, taken = 0.0, m.blades, []
    while blades > 0:
        free = tables.copy()
        for a, b in taken:
            free[(lows > a - widths - m.kerf) & (lows < b + m.kerf)] = 0
        j, i = np.unravel_index(free.argmax(), free.shape)
        a, b = lows[i], lows[i] + widths[j, 0]
        # A piece right beside another shares its blade, any other needs two.
        beside = any(abs(a - q - m.kerf) <= STEP or abs(p - b - m.kerf) <= STEP for p, q in taken)
        blades -= 1 if beside else 2
        if free[j, i] <= 0 or blades < 0:
            break
        total += free[j, i]
        taken.append((a, b))
    return float(total)

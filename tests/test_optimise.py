"""The search is compared with plain enumeration of everything, on problems small enough for that."""

import itertools

import numpy as np
import pytest

from edger_vision import optimise as o
from edger_vision.optimise import Machine, Outline, Product, plan

LENGTHS = (1200.0, 1800.0, 2400.0, 3000.0)


def board(rng, width=180.0, length=3200.0, rough=4.0):
    x = np.arange(50 + 2.5, 50 + length - 2.5, 5.0)
    t = np.linspace(0, 1, x.size)
    bend = rng.uniform(-8, 8) * 4 * t * (1 - t)
    lo = bend - width / 2 + np.cumsum(rng.normal(0, rough / 40, x.size)) + rng.uniform(-20, 20) * t
    hi = bend + width / 2 + np.cumsum(rng.normal(0, rough / 40, x.size)) + rng.uniform(-20, 20) * t
    return x, np.stack([lo, hi]), (50.0, 50.0 + length)


@pytest.mark.parametrize("seed", range(6))
def test_longest_piece_matches_a_plain_search(seed):
    rng = np.random.default_rng(seed)
    x, clean, ends = board(rng, rough=8)
    if seed % 2:
        clean[:, 100:130] = np.nan  # the face has run out here
    m = Machine(margin=0)
    line = Outline(x, clean, ends, 0.004, m)
    p = Product("p", 50, 120, LENGTHS, 200, wane=12 if seed > 2 else 0, wane_share=0.3 if seed > 2 else 0)
    lows = np.arange(-110, 0, 3.0)
    _, length, first = line.at(lows, p)
    for y, got, start in zip(lows, length, first):
        best = 0.0
        for want in LENGTHS:
            k = int(np.ceil(want / o.CELL))
            for a in range(line.low.size - k + 1):
                lo, hi = line.low[a : a + k] - y, y + p.width - line.high[a : a + k]
                worst = max(lo.max(), hi.max())
                some = (lo > 1e-6).sum() + (hi > 1e-6).sum()
                if worst <= p.wane + 1e-6 and some <= int(p.wane_share * k):
                    best = want
        assert got == best
        if got:
            k = int(np.ceil(got / o.CELL))
            assert start + k <= line.low.size
            assert (line.low[start : start + k] - y).max() <= p.wane + 1e-6


@pytest.mark.parametrize("seed", range(20))
def test_best_row_matches_enumeration(seed):
    """Random values for every product at every place, all rows of pieces and gaps tried one by one."""
    rng = np.random.default_rng(seed)
    m = Machine(kerf=2.0, blades=int(rng.integers(2, 6)), gap=4.0)
    products = [Product(str(w), 50, w, (1.0,), 1) for w in (4.0, 5.5, 9.0)]
    n = 60
    lows = np.arange(n) * o.STEP
    tables = [np.where(rng.random(n) < 0.35, rng.uniform(1, 10, n) * p.width, 0.0) for p in products]
    kerf, gap = 4, 8

    def rest(at, blades):
        """Best that can still be earned from this place on, a blade having just cut there."""
        best = 0.0
        if blades == 0:
            return best
        for p, v in zip(products, tables):
            if at < n and v[at] > 0:
                best = max(best, v[at] + rest(at + int(p.width / o.STEP) + kerf, blades - 1))
        if blades > 1:
            for start in range(at + gap + kerf, n):
                for p, v in zip(products, tables):
                    if v[start] > 0:
                        best = max(best, v[start] + rest(start + int(p.width / o.STEP) + kerf, blades - 2))
        return best

    from functools import lru_cache

    rest = lru_cache(None)(rest)
    want = max(rest(i, m.blades - 1) for i in range(n))
    got, strips = o._best_row(lows, tables, products, m)
    assert got == pytest.approx(want)
    assert sum(tables[j][i] for i, j in strips) == pytest.approx(want)


def check(p, x, clean, m, thickness):
    """The plan is something the saw can do and the board really holds the pieces."""
    blades = np.array(p.blades)
    assert len(blades) <= m.blades
    assert (np.diff(blades) >= m.gap).all()
    inner = [(a + m.kerf / 2, b - m.kerf / 2) for a, b in itertools.pairwise(blades)]
    base = blades[0] + m.kerf / 2
    for c in p.cuts:
        assert any(abs(a - base - c.low) < 1e-6 and abs(b - a - c.product.width) < 1e-6 for a, b in inner)
        u = np.arange(c.start, c.start + c.length, 5.0)
        over = []
        for side, edge in ((0.0, clean[0]), (c.product.width, clean[1])):
            px, py = p.to_board(u, np.full_like(u, c.low + side))
            e = np.interp(px, x, edge)
            over.append(e - py if side == 0 else py - e)
        over = np.array(over)
        assert over.max() <= c.product.wane + 0.05
        assert (over > 0.05).sum() <= c.product.wane_share * u.size + 3


@pytest.mark.parametrize("seed", range(12))
def test_plans_can_be_cut(seed):
    rng = np.random.default_rng(seed)
    x, clean, ends = board(rng, width=rng.uniform(120, 330))
    products = [
        Product("wide", 50, 150, LENGTHS, 280),
        Product("narrow", 50, 75, LENGTHS, 230),
        Product("rough", 50, 100, LENGTHS, 150, wane=15, wane_share=0.35),
        Product("other board", 32, 100, LENGTHS, 900),
    ]
    m = Machine(blades=4)
    p = plan(x, clean, ends, 50.4, products, m)
    assert p.cuts and all(c.product.thickness == 50 for c in p.cuts)
    check(p, x, clean, m, 50)
    assert p.value == pytest.approx(sum(c.value for c in p.cuts))
    assert p.value >= o.greedy(x, clean, ends, 50.4, products, m) - 1e-6
    assert p.value >= plan(x, clean, ends, 50.4, products, m, turn=0).value - 1e-6


def test_positioners_bring_the_cut_to_the_blade():
    """After the two positioners have moved the board, the low edge of the first piece touches the first blade."""
    rng = np.random.default_rng(3)
    x, clean, ends = board(rng, width=200)
    m = Machine(fixed=-100.0)
    p = plan(x, clean, ends, 50, [Product("a", 50, 150, LENGTHS, 280)], m)
    assert p.blades[0] == pytest.approx(-100.0)
    for station, shift in zip(m.stations, p.shifts):
        u = (station + (p.cuts[0].low + p.offset) * np.sin(p.angle)) / np.cos(p.angle)
        px, py = p.to_board(u, p.cuts[0].low)
        assert px == pytest.approx(station)
        assert py + shift == pytest.approx(p.blades[0] + m.kerf / 2)


def test_finished_and_foreign_products_are_left_out():
    rng = np.random.default_rng(0)
    x, clean, ends = board(rng)
    done = Product("done", 50, 150, LENGTHS, 900, need=0)
    thick = Product("thick", 60, 150, LENGTHS, 900)
    assert plan(x, clean, ends, 50, [done, thick]).cuts == ()


def test_board_without_a_face_gives_no_cuts():
    x = np.arange(50, 3000, 5.0)
    none = np.full((2, x.size), np.nan)
    assert plan(x, none, (50, 3000), 50, [Product("a", 50, 100, LENGTHS, 200)]).cuts == ()

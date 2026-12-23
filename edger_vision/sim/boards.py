"""Boards sawn from virtual logs, so every edge is known exactly.

A log has a centre line that bends, a radius that grows towards the butt and bumps on
both sides. The board is the slice between two heights in it. The lower face is wider than
the upper one, and what is left of the round surface between them is the wane.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

STEP = 1.0  # mm between samples along the board


@dataclass(frozen=True, eq=False)
class SimBoard:
    length: float
    thickness: float
    centre: np.ndarray  # y of the log's centre line, per mm of length
    radius: np.ndarray  # 2 x n, radius on the low and the high side
    depth: float  # height of the lower face above the log's centre
    x0: float  # where the board lies: its start, the y of its axis there, its angle
    y0: float
    angle: float
    bow: float  # how far the middle lifts off the chains
    seed: int

    @property
    def x(self) -> np.ndarray:
        return np.arange(self.centre.size) * STEP

    def width_at(self, height) -> np.ndarray:
        """Low and high edge of the board at a height above its lower face, nan where the log ends."""
        with np.errstate(invalid="ignore"):
            half = np.sqrt(self.radius**2 - (self.depth + height) ** 2)
        return np.stack([self.centre - half[0], self.centre + half[1]])

    @property
    def outer(self) -> np.ndarray:
        return self.width_at(0.0)

    @property
    def clean(self) -> np.ndarray:
        """Edges of the upper face, the part without wane."""
        edges = self.width_at(self.thickness)
        gone = np.isnan(edges).any(axis=0)
        edges[:, gone] = np.nan
        return edges

    def to_machine(self, x, y):
        c, s = np.cos(self.angle), np.sin(self.angle)
        return self.x0 + x * c - y * s, self.y0 + x * s + y * c

    def edges_at(self, xs, which: str) -> np.ndarray:
        """True low and high edge in machine coordinates at machine positions xs, nan outside the board."""
        out = []
        for y in getattr(self, which):
            mx, my = self.to_machine(self.x, y)
            ok = ~np.isnan(my)
            out.append(np.interp(xs, mx[ok], my[ok], np.nan, np.nan) if ok.any() else np.full(len(xs), np.nan))
        return np.stack(out)


def _wander(rng, n: int, wavelength: float, amplitude: float) -> np.ndarray:
    """Smooth random curve."""
    knots = int(n * STEP / wavelength) + 4
    t = np.linspace(0, knots - 3.001, n)
    p = rng.normal(0, amplitude, knots + 1)
    i = t.astype(int)
    f = t - i
    return (
        p[i] * (1 - f) ** 3
        + p[i + 1] * (3 * f**3 - 6 * f**2 + 4)
        + p[i + 2] * (-3 * f**3 + 3 * f**2 + 3 * f + 1)
        + p[i + 3] * f**3
    ) / 4


def random_board(seed: int, thickness: float | None = None) -> SimBoard:
    rng = np.random.default_rng(seed)
    for _ in range(1000):
        length = float(rng.choice([3000, 3600, 4000]) + rng.uniform(15, 60))
        t = float(thickness or rng.choice([25, 32, 50, 75, 100, 150], p=[0.2, 0.2, 0.25, 0.15, 0.12, 0.08]))
        n = int(length / STEP) + 1
        u = np.linspace(0, 1, n)
        thin = rng.uniform(95, 215)  # radius at the thin end
        taper = rng.uniform(3, 7) * length / 1000
        flare = rng.choice([0, 1], p=[0.6, 0.4]) * rng.uniform(4, 12) * np.exp(-(1 - u) * length / 280)
        shape = _wander(rng, n, 900, 2.0)
        radius = np.stack(
            [thin + taper * u + flare + shape + _wander(rng, n, 420, 1.6) + _wander(rng, n, 130, 0.5) for _ in range(2)]
        )
        bend = rng.uniform(-14, 14) * 4 * u * (1 - u) + rng.normal(0, 3) * np.sin(2 * np.pi * u)
        if rng.random() < 0.5:  # butt first
            radius, bend = radius[:, ::-1], bend[::-1]
        depth = rng.uniform(8, max(9, thin - t))
        board = SimBoard(
            length=length,
            thickness=t,
            centre=bend,
            radius=radius,
            depth=float(depth),
            x0=float(rng.uniform(40, 90)),
            y0=0.0,
            angle=float(np.radians(rng.uniform(-1.2, 1.2))),
            bow=float(rng.uniform(0, 3)),
            seed=seed,
        )
        outer, clean = board.outer, board.clean
        if np.isnan(outer).any():
            continue
        width = clean[1] - clean[0]
        if np.nanmax(outer[1] - outer[0]) > 430 or np.mean(np.nan_to_num(width) > 85) < 0.6:
            continue
        # The board arrives somewhere near the middle of the picture.
        middle = -np.sin(board.angle) * length / 2 + rng.uniform(-25, 25)
        return SimBoard(**{**board.__dict__, "y0": float(middle)})
    raise RuntimeError("no board fits")

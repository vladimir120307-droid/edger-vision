"""The simulated machine: one board after another, cameras that get knocked, a laser with noise."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import replace

import numpy as np

from ..layout import Layout
from .boards import SimBoard, random_board
from .render import Shot, nudge, true_cameras


class SimLine:
    def __init__(self, layout: Layout | None = None, knock: float = 0.012, seed: int = 0, mishaps: bool = False):
        self.shot = Shot(true_cameras(), layout)
        self.knock = knock  # degrees the camera brackets have turned since the calibration, on average
        self.seed = seed
        self.mishaps = mishaps  # now and then a board comes in askew and sticks out of the picture
        self.boards: OrderedDict[int, SimBoard] = OrderedDict()

    def board(self, number: int) -> SimBoard:
        if number not in self.boards:
            b = random_board(self.seed + number)
            if self.mishaps and number % 11 == 6:
                b = replace(b, y0=b.y0 + 190)
            self.boards[number] = b
            while len(self.boards) > 20:
                self.boards.popitem(last=False)
        return self.boards[number]

    def grab(self, number: int) -> list[np.ndarray]:
        rng = np.random.default_rng([self.seed, number, 1])
        cams = [nudge(c, rng, self.knock, 0.2) for c in self.shot.cams]
        return self.shot(self.board(number), rng, ambient=float(rng.uniform(0, 0.12)), cams=cams)

    def thickness(self, number: int) -> float:
        rng = np.random.default_rng([self.seed, number, 2])
        return float(self.board(number).thickness + rng.normal(0, 0.2))

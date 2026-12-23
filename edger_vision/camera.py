"""A calibrated camera in machine coordinates.

Machine coordinates are millimetres: x runs along the board, y across it (the way the
chains move), z up. z = 0 is the top of the chains, where the board lies. Seen from the
cameras x points right and y points up, as on a drawing.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True, eq=False)
class Camera:
    size: tuple[int, int]  # width and height in pixels
    K: np.ndarray  # 3x3 camera matrix
    dist: np.ndarray  # k1 k2 p1 p2 k3
    rvec: np.ndarray  # machine to camera, as a rotation vector
    tvec: np.ndarray

    @property
    def R(self) -> np.ndarray:
        return cv2.Rodrigues(self.rvec)[0]

    @property
    def centre(self) -> np.ndarray:
        """Where the camera hangs."""
        return -self.R.T @ self.tvec

    def moved(self, rvec, tvec) -> Camera:
        return Camera(self.size, self.K, self.dist, np.asarray(rvec, float).ravel(), np.asarray(tvec, float).ravel())

    def project(self, points) -> np.ndarray:
        """Pixels of points given in machine coordinates, n x 3."""
        points = np.asarray(points, float).reshape(-1, 1, 3)
        return cv2.projectPoints(points, self.rvec, self.tvec, self.K, self.dist)[0].reshape(-1, 2)

    def slopes(self, pixels) -> np.ndarray:
        """How far the line of sight through each pixel moves in x and y per millimetre it goes down."""
        K, (k1, k2, p1, p2, k3) = self.K, self.dist
        bent = (np.asarray(pixels, float).reshape(-1, 2) - [K[0, 2], K[1, 2]]) / [K[0, 0], K[1, 1]]
        x, y = bent.T
        for _ in range(12):  # each round removes nine tenths of what is left of the error
            r2 = x * x + y * y
            radial = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
            x, y = (
                (bent[:, 0] - 2 * p1 * x * y - p2 * (r2 + 2 * x * x)) / radial,
                (bent[:, 1] - p1 * (r2 + 2 * y * y) - 2 * p2 * x * y) / radial,
            )
        rays = np.column_stack([x, y, np.ones(len(x))]) @ self.R
        return rays[:, :2] / -rays[:, 2:]

    def at_height(self, pixels, z) -> np.ndarray:
        """Where the lines of sight through these pixels meet the horizontal plane at height z."""
        c = self.centre
        return c[:2] + self.slopes(pixels) * (c[2] - np.reshape(z, (-1, 1)))

    def to_json(self) -> dict:
        return {
            "size": list(self.size),
            "K": self.K.tolist(),
            "dist": self.dist.tolist(),
            "rvec": self.rvec.tolist(),
            "tvec": self.tvec.tolist(),
        }

    @classmethod
    def from_json(cls, d: dict) -> Camera:
        return cls(tuple(d["size"]), *(np.array(d[k], float) for k in ("K", "dist", "rvec", "tvec")))


def smooth_map(f, width: int, height: int, step: int = 16) -> np.ndarray:
    """Evaluates f(xy) at every pixel of a width x height image.

    f changes slowly (a lens, a plane), so it is computed on a coarse grid and interpolated.
    Returns height x width x k in float32.
    """
    pad = 1
    nx, ny = width // step + 1 + 2 * pad, height // step + 1 + 2 * pad
    # cv2.resize puts the centre of coarse cell j at pixel (j + 0.5) * step - 0.5
    gx = (np.arange(nx) - pad + 0.5) * step - 0.5
    gy = (np.arange(ny) - pad + 0.5) * step - 0.5
    coarse = f(np.stack(np.meshgrid(gx, gy), -1).reshape(-1, 2)).reshape(ny, nx, -1).astype(np.float32)
    fine = cv2.resize(coarse, (nx * step, ny * step), interpolation=cv2.INTER_LINEAR)
    fine = fine.reshape(ny * step, nx * step, -1)
    return fine[pad * step : pad * step + height, pad * step : pad * step + width]

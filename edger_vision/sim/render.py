"""Draws what the cameras over the chains see: the board, its wane, the steel around it.

Each shot has two exposures, one per light bar. The picture is computed line of sight by
line of sight through the true lens, so perspective, distortion and hidden surfaces come
out the way they would on the machine.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import cv2
import numpy as np

from ..camera import Camera, smooth_map
from ..layout import Layout
from .boards import SimBoard

F = np.float32
RX, RY = 1.0, 0.5  # mm per texel on the board, along and across
HALF = 280  # mm on each side of the board's axis covered by the textures
DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
OUTSIDE = -60.0
GAIN = 520.0


def true_cameras(seed: int = 1) -> list[Camera]:
    """Two 12 megapixel cameras with 12 mm lenses, two metres up, mounted by hand."""
    rng = np.random.default_rng(seed)
    cams = []
    for x in (1050.0, 3150.0):
        w, h, pitch = 4096, 1400, 0.00345
        f = 12.0 * rng.uniform(0.99, 1.01) / pitch
        K = np.array([[f, 0, w / 2 + rng.normal(0, 8)], [0, f, h / 2 + rng.normal(0, 8)], [0, 0, 1]])
        dist = np.array([-0.092, 0.071, rng.normal(0, 2e-4), rng.normal(0, 2e-4), -0.012])
        look = cv2.Rodrigues(np.array([np.pi, 0.0, 0.0]))[0]  # straight down
        tilt = cv2.Rodrigues(np.radians(rng.uniform(-0.7, 0.7, 3)))[0]
        R = tilt @ look
        c = np.array([x, 0.0, 2000.0]) + rng.uniform(-8, 8, 3)
        cams.append(Camera((w, h), K, dist, cv2.Rodrigues(R)[0].ravel(), -R @ c))
    return cams


def nudge(cam: Camera, rng, degrees: float, mm: float) -> Camera:
    """The same camera after a knock or a warm day."""
    R = cv2.Rodrigues(np.radians(rng.normal(0, degrees, 3)))[0] @ cam.R
    return cam.moved(cv2.Rodrigues(R)[0], -R @ (cam.centre + rng.normal(0, mm, 3)))


def noise(rng, shape, cell, octaves: int = 1) -> np.ndarray:
    """Smooth random texture with features of cell = (rows, columns) texels, spread about 1."""
    out = np.zeros(shape, F)
    total = 0.0
    for o in range(octaves):
        c = [max(1.0, v / 2**o) for v in cell]
        n = (int(shape[0] / c[0]) + 3, int(shape[1] / c[1]) + 3)
        out += cv2.resize(rng.normal(0, 1, n).astype(F), shape[::-1], interpolation=cv2.INTER_CUBIC) * 0.6**o
        total += 0.36**o
    return out / total**0.5


def ramp(a, lo, hi):
    """0 below lo, 1 above hi."""
    return np.clip((a - F(lo)) * F(1 / (hi - lo)), 0, 1)


class BoardTexture:
    """Height, tilt and brightness of the board's surface on a grid."""

    def __init__(self, b: SimBoard):
        rng = np.random.default_rng(b.seed + 77)
        n = int(b.length / RX)
        shape = (int(2 * HALF / RY), n)
        x = (np.arange(n, dtype=F) + 0.5) * F(RX)
        y = ((np.arange(shape[0], dtype=F) + 0.5) * F(RY) - HALF)[:, None]
        centre = np.interp(x, b.x, b.centre).astype(F)
        r_lo, r_hi = (np.interp(x, b.x, r).astype(F) for r in b.radius)
        dy = y - centre
        dy2 = dy * dy
        r = np.where(dy < 0, r_lo, r_hi)
        z = np.sqrt(np.maximum(r * r - dy2, 1))
        arc = np.where(r > np.abs(dy), z - F(b.depth), F(OUTSIDE))
        wane = arc < b.thickness
        self.height = np.minimum(arc, F(b.thickness))

        # Annual rings: the saw cuts through nested cylinders, which gives the usual arches.
        rho = np.sqrt(dy2 + F(b.depth + b.thickness) ** 2)
        rho += noise(rng, shape, (260, 900), 2) * 3 + x * F(rng.uniform(-0.004, 0.004))
        knots = np.zeros(shape, F)
        for _ in range(rng.integers(3, 11)):
            kx, ky = rng.uniform(60, b.length - 60), rng.uniform(-150, 150)
            size = rng.uniform(5, 17)
            i = slice(max(0, int((kx - 90) / RX)), min(n, int((kx + 90) / RX)))
            j = slice(int((ky + HALF - 80) / RY), int((ky + HALF + 80) / RY))
            d2 = ((x[i] - F(kx)) / F(1.5)) ** 2 + (y[j] - F(ky)) ** 2
            rho[j, i] -= np.sign(ky) * size * 0.9 * np.exp(-d2 / F(2 * (size * 1.5) ** 2))
            knots[j, i] = np.maximum(knots[j, i], 1 - ramp(np.sqrt(d2), size * 0.75, size))
        phase = rho / F(rng.uniform(3.0, 5.5))
        phase -= np.floor(phase)
        late = ramp(phase, 0.35, 0.92) * (1 - ramp(phase, 0.94, 1.0))
        face = F(rng.uniform(0.6, 0.68)) * (1 - F(0.24) * late) * (F(0.9) + F(0.1) * ramp(rho, 60, 75))
        face += noise(rng, shape, (2.2, 150)) * F(0.022) + noise(rng, shape, (60, 350), 2) * F(0.035)
        # Saw marks run across the board.
        face *= (1 - F(0.55) * knots) * (1 + F(0.012) * np.sin(x * F(2 * np.pi / 11)))

        side = F(rng.uniform(0.46, 0.56)) + noise(rng, shape, (30, 130), 3) * F(0.05)
        bark = ramp(noise(rng, shape, (70, 110), 3), rng.uniform(1.3, 2.4), 2.6)
        rough = noise(rng, shape, (4, 5), 2)
        side += (F(0.17) + F(0.05) * rough - side) * bark
        albedo = np.where(wane, side, face)

        # Sawdust lies in patches, flakes of bark lie anywhere.
        dust = ramp(noise(rng, shape, (5, 2.5), 2) + noise(rng, shape, (180, 130), 2) * F(0.9), 2.5, 3.0)
        flakes = np.zeros(shape, F)
        for _ in range(rng.integers(0, 9)):
            at = rng.uniform(0, n), rng.uniform(0, shape[0])
            pts = rng.normal(0, 1, (7, 2)) * [rng.uniform(4, 17), rng.uniform(4, 11)] + at
            cv2.fillConvexPoly(flakes, cv2.convexHull(pts.astype(np.int32)), 1.0)
        albedo += (F(0.74) - albedo) * dust
        albedo += (F(0.15) - albedo) * flakes
        self.albedo = np.clip(albedo, 0.03, 0.95)

        slope = np.where(wane, dy / z, 0)
        slope += rough * (np.where(wane, F(0.03) + F(0.25) * bark, F(0.004)) + F(0.35) * dust + F(0.2) * flakes)
        self.ny = slope / np.sqrt(1 + slope * slope)


class Hall:
    """Everything that is not the board: chains, beams, floor, marker plates."""

    def __init__(self, layout: Layout, seed: int = 5):
        rng = np.random.default_rng(seed)
        self.layout = layout
        self.x0, self.y0 = -800.0, -800.0
        shape = (1600, 5800)  # 1 mm per texel
        worn = noise(rng, shape, (40, 14), 3)
        chain, mask = np.full(shape, 0.12, F), np.zeros(shape, F)
        for c in layout.chains:
            a, b = (int(c + s * layout.chain_width / 2 - self.x0) for s in (-1, 1))
            mask[:, a:b] = 1
            chain[:, a:b] = 0.10
            chain[:, a : a + 9] = chain[:, b - 9 : b] = 0.30
            for k, y in enumerate(range(0, shape[0], 76)):
                inset = 13 if k % 2 else 19
                cv2.rectangle(chain, (a + inset, y + 4), (b - inset, y + 70), 0.40, -1)
                cv2.circle(chain, (a + inset + 6, y + 37), 7, 0.55, -1)
                cv2.circle(chain, (b - inset - 6, y + 37), 7, 0.55, -1)
        dust = ramp(noise(rng, shape, (5, 5), 2) + noise(rng, shape, (90, 60), 2), 1.7, 2.4)
        self.chain = (np.clip(chain * (1 + 0.25 * worn), 0.03, 0.9) * (1 - 0.8 * dust) + 0.5 * dust * 0.8).astype(F)
        self.mask = mask
        beam = np.full(shape, 0.0, F)
        for lo, hi in ((-470, -350), (-60, 60), (350, 470)):
            beam[int(lo - self.y0) : int(hi - self.y0)] = 0.22
            beam[int(lo - self.y0) : int(lo - self.y0) + 8] = 0.36
        for bx in range(120, 5800, 480):
            beam[:, bx : bx + 70] = np.maximum(beam[:, bx : bx + 70], 0.17)
        self.beam_mask = (beam > 0).astype(F)
        self.beam = (beam * (1 + 0.2 * noise(rng, shape, (30, 90), 3))).astype(F)
        heaps = ramp(noise(rng, shape, (220, 320), 3), 0.2, 1.6)
        self.floor = (0.10 + 0.32 * heaps * (1 + 0.15 * noise(rng, shape, (4, 4), 2))).astype(F)
        self.plates = []
        for i, at in layout.markers().items():
            m = cv2.aruco.generateImageMarker(DICT, i, 180)
            plate = np.full((264, 264), 0.78, F)
            plate[42:222, 42:222] = np.where(m > 0, 0.78, 0.07)
            texture = cv2.GaussianBlur(plate, (0, 0), 1.2)
            self.plates.append(Plate(texture, layout.marker_mm / 180, np.array(at)))

    def layers(self, roll: int):
        """Depth, brightness and outline of each layer, the deepest first."""
        yield -800.0, self.floor, None
        yield -180.0, self.beam, self.beam_mask
        yield 0.0, np.roll(self.chain, roll, axis=0), self.mask


def _sample(img, u, v):
    return cv2.remap(img, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _tiles(h: int, w: int, size=(64, 1024)):
    """Pieces that fit into the processor's cache. Whole pictures at once take five times as long."""
    return [
        (slice(r, min(r + size[0], h)), slice(c, min(c + size[1], w)))
        for r in range(0, h, size[0])
        for c in range(0, w, size[1])
    ]


@dataclass(frozen=True, eq=False)
class Plate:
    """A flat print, such as a marker or a calibration target, somewhere in space."""

    texture: np.ndarray
    mm: float  # per texel
    middle: np.ndarray
    ux: np.ndarray = field(default_factory=lambda: np.array([1.0, 0, 0]))  # along its rows, to the right
    uy: np.ndarray = field(default_factory=lambda: np.array([0, -1.0, 0]))  # down its columns


class Shot:
    """Cameras, lamps and hall, ready to photograph boards."""

    def __init__(self, cams: list[Camera], layout: Layout | None = None, seed: int = 5):
        self.cams, self.layout = cams, layout or Layout()
        self.hall = Hall(self.layout, seed)

    def __call__(self, board: SimBoard | None, rng, ambient: float = 0.05, cams=None, plates=()) -> list[np.ndarray]:
        """One array per camera, 2 x height x width: lit from the low side, lit from the high side."""
        tex = BoardTexture(board) if board else None
        roll = int(rng.integers(0, 152))
        with ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
            return [self._camera(pool, cam, rng, tex, board, roll, ambient, plates) for cam in cams or self.cams]

    def _light(self, side, X, Y, z, ny=None):
        """What reaches a surface from the light bar on one side; ny is the surface's tilt."""
        vy, vz = F(side * self.layout.lamp_y) - Y, F(self.layout.lamp_z) - z
        facing = vz if ny is None else np.maximum(ny * vy + np.sqrt(1 - ny * ny) * vz, 0)
        # No two bars are alike: one is weaker, both fade towards their ends and flicker along the LEDs.
        power = F(1.04 - 0.06 * side) + F(0.02) * np.sin(X * F(0.0031 + 0.0008 * side))
        ends = 1 - F(0.22) * ((X - 2100) / F(2350)) ** 4
        return facing / (vy * vy + vz * vz) * F(self.layout.lamp_z) * power * ends

    def _camera(self, pool, cam: Camera, rng, tex, board, roll, ambient, plates):
        w, h = cam.size
        c = cam.centre.astype(F)
        S = smooth_map(cam.slopes, w, h)
        shade = {(d, k): self._shadow(board, k, d) for d in (-800.0, -180.0, 0.0) for k in (-1, 1)} if board else {}
        wave, start = F(rng.uniform(1, 4)), F(rng.uniform(0, 6))
        out = np.zeros((2, h, w), F)
        layers = list(self.hall.layers(roll))

        def ambient_at(sx):
            return F(ambient) * (1 + F(0.6) * np.sin(sx * wave + start))

        def hall(tile):
            """Floor, beams and chains, the deepest first."""
            sx, sy = S[tile][..., 0], S[tile][..., 1]
            here = out[(slice(None), *tile)]
            for depth, img, mask in layers:
                g = c[2] - F(depth)
                X, Y = c[0] + g * sx, c[1] + g * sy
                u, v = X - F(self.hall.x0), Y - F(self.hall.y0)
                on = None if mask is None else _sample(mask, u, v)
                if on is not None and not on.any():
                    continue
                a = _sample(img, u, v)
                for k, side in enumerate((-1, 1)):
                    light = self._light(side, X, Y, F(depth))
                    if board:
                        light *= 1 - shade[depth, side](X, Y)
                    lit = a * (light + ambient_at(sx))
                    here[k] = lit if on is None else here[k] + (lit - here[k]) * on

        list(pool.map(hall, _tiles(h, w)))
        for p in [*self.hall.plates, *plates]:
            self._plate(cam, S, p, out, ambient_at, shade)
        if board:
            self._board(pool, cam, board, tex, out, ambient_at)

        mx, my = S[h // 2, w // 2]
        out = np.stack(list(pool.map(lambda img: cv2.GaussianBlur(img, (0, 0), 0.6), out)))
        done = np.empty(out.shape, np.uint8)

        def sensor(job):
            tile, noise_rng = job
            sx, sy = S[tile][..., 0] - mx, S[tile][..., 1] - my
            for k in (0, 1):
                img = out[(k, *tile)] * F(GAIN) / (1 + sx * sx + sy * sy) ** F(1.5)
                img += np.sqrt(img * F(0.0255) + F(0.1)) * noise_rng.standard_normal(img.shape, F)
                done[(k, *tile)] = np.clip(img + F(0.5), 0, 255)

        tiles = _tiles(h, w)
        list(pool.map(sensor, zip(tiles, rng.spawn(len(tiles)))))
        return done

    def _plate(self, cam, S, p: Plate, out, ambient_at, shade):
        th, tw = p.texture.shape
        half = np.array([tw, th]) * p.mm / 2
        corners = [p.middle + i * half[0] * p.ux + j * half[1] * p.uy for i in (-1, 1) for j in (-1, 1)]
        px = cam.project(corners)
        h, w = out.shape[1:]
        cols = slice(*np.clip([px[:, 0].min() - 2, px[:, 0].max() + 3], 0, w).astype(int))
        rows = slice(*np.clip([px[:, 1].min() - 2, px[:, 1].max() + 3], 0, h).astype(int))
        if cols.start >= cols.stop or rows.start >= rows.stop:
            return
        s = S[rows, cols].astype(float)
        n = np.cross(p.ux, p.uy)
        c = cam.centre
        # Points on a line of sight are c + g * (sx, sy, -1); find g on the plate.
        g = n @ (p.middle - c) / (s[..., 0] * n[0] + s[..., 1] * n[1] - n[2])
        at = np.stack([c[0] + g * s[..., 0], c[1] + g * s[..., 1], c[2] - g], -1)
        u = ((at - p.middle) @ p.ux / p.mm + tw / 2 - 0.5).astype(F)
        v = ((at - p.middle) @ p.uy / p.mm + th / 2 - 0.5).astype(F)
        a = _sample(p.texture, u, v)
        on = np.clip(np.minimum(np.minimum(u, tw - 1 - u), np.minimum(v, th - 1 - v)) * F(p.mm / 0.55) + 0.5, 0, 1)
        X, Y, z = (at[..., i].astype(F) for i in range(3))
        for k, side in enumerate((-1, 1)):
            light = self._light(side, X, Y, z, F(n[1] * np.sign(n[2])))
            if shade:
                light *= 1 - shade[0.0, side](X, Y)
            here = out[k, rows, cols]
            here += (a * (light + ambient_at(S[rows, cols, 0])) - here) * on

    def _board(self, pool, cam, b: SimBoard, tex: BoardTexture, out, ambient_at):
        """Finds where each line of sight meets the board. Two samples per pixel row keep the edges true."""
        h, w = out.shape[1:]
        reach = np.abs(b.outer).max() + 6
        ends = [b.to_machine(x, y) for x in (0, b.length) for y in (-reach, reach)]
        px = cam.project([(x, y, z) for x, y in ends for z in (0, b.thickness + b.bow)])
        r0, r1 = np.clip([px[:, 1].min(), px[:, 1].max() + 1], 0, h).astype(int)
        c0, c1 = np.clip([px[:, 0].min() - 8, px[:, 0].max() + 8], 0, w).astype(int)
        if r1 <= r0 or c1 <= c0:
            return
        S = smooth_map(lambda p: cam.slopes(p * [1, 0.5] + [c0, r0 - 0.25]), c1 - c0, 2 * (r1 - r0))
        c = cam.centre
        ca, sa = F(np.cos(b.angle)), F(np.sin(b.angle))
        # Along a line of sight x and y on the board are linear in g, the way down from the camera.
        ax, ay = F((c[0] - b.x0) * ca + (c[1] - b.y0) * sa), F(-(c[0] - b.x0) * sa + (c[1] - b.y0) * ca)
        T, length = F(b.thickness), F(b.length)

        def piece(tile):
            sx, sy = S[tile][..., 0], S[tile][..., 1]
            bx, by = sx * ca + sy * sa, sy * ca - sx * sa
            lift = F(b.bow) * np.maximum(1 - ((ax + F(c[2]) * bx) / length * 2 - 1) ** 2, 0)
            g0 = F(c[2]) - lift

            def at(z):
                g = g0 - z
                return (ax + g * bx) * F(1 / RX) - F(0.5), (ay + g * by + F(HALF)) * F(1 / RY) - F(0.5)

            def gap(z):
                return _sample(tex.height, *at(z)) - z

            f = gap(T)
            z = np.where(f >= F(-1e-3), T, F(np.nan))
            if np.isnan(z).any():
                z = self._down_the_side(z, f, gap, T)
            # The board stops at its sawn ends. A line of sight that comes in from beyond an end
            # meets the end itself, one that goes out past it misses the board.
            x = ax + (g0 - z) * bx
            for beyond, end in ((x < 0, F(0)), (x > length, length)):
                if beyond.any():
                    z_end = g0 - (end - ax) / np.where(bx == 0, F(1e-9), bx)
                    z = np.where(beyond, np.where((z_end < z) & (z_end >= 0), z_end, F(np.nan)), z)
            on = ~np.isnan(z)
            if not on.any():
                return
            z = np.where(on, z, 0)
            u, v = at(z)
            a, ny = _sample(tex.albedo, u, v), _sample(tex.ny, u, v)
            end = on & (_sample(tex.height, u, v) - z > 4)
            a[end], ny[end] = F(0.4), 0
            a *= on
            g = g0 - z
            X, Y = F(c[0]) + g * sx, F(c[1]) + g * sy

            def pairs(img):
                return (img[::2] + img[1::2]) * F(0.5)

            clear = 1 - pairs(on.astype(F))
            hall_light = pairs(a) * ambient_at(sx[::2])
            rows = slice(r0 + tile[0].start // 2, r0 + tile[0].stop // 2)
            cols = slice(c0 + tile[1].start, c0 + tile[1].stop)
            for k, side in enumerate((-1, 1)):
                here = out[k, rows, cols]
                here *= clear
                here += pairs(a * self._light(side, X, Y, z + lift, ny)) + hall_light

        list(pool.map(piece, _tiles(*S.shape[:2])))

    @staticmethod
    def _down_the_side(z, f, gap, T):
        """Height at which lines of sight that miss the upper face meet the round side, nan if they never do."""
        above_z, above_f = np.full_like(f, T), f
        below_z, below_f = np.full_like(f, np.nan), np.full_like(f, np.nan)
        for share in (0.8, 0.6, 0.4, 0.2, 0.0):
            level = T * F(share)
            f = gap(level)
            open_ = np.isnan(below_z) & np.isnan(z)
            first = open_ & (f >= 0)
            below_z[first], below_f[first] = level, f[first]
            still = open_ & ~first
            above_z[still], above_f[still] = level, f[still]
        side = ~np.isnan(below_z)
        for _ in range(2):
            guess = above_z - above_f * (below_z - above_z) / np.where(side, below_f - above_f, 1)
            f = gap(np.where(side, guess, 0))
            low = f >= 0
            below_z, below_f = np.where(low, guess, below_z), np.where(low, f, below_f)
            above_z, above_f = np.where(low, above_z, guess), np.where(low, above_f, f)
        return np.where(side, guess, z)

    def _shadow(self, b: SimBoard, side: int, depth: float):
        """A function of X and Y: how much of the lamp on this side the board hides from points at this depth."""
        lamp_y, lamp_z = side * self.layout.lamp_y, self.layout.lamp_z
        xs = np.arange(-1200.0, 5400.0, 4.0)
        outer, clean = b.edges_at(xs, "outer"), b.edges_at(xs, "clean")
        top = np.where(np.isnan(clean), outer.mean(axis=0), clean)
        reach = [lamp_y + (e - lamp_y) * (lamp_z - depth) / (lamp_z - z) for e, z in ((outer, 0), (top, b.thickness))]
        lo, hi = np.minimum(*reach)[0], np.maximum(*reach)[1]
        there = ~np.isnan(outer).any(axis=0)
        lo, hi = np.where(there, lo, 1e5).astype(F), np.where(there, hi, -1e5).astype(F)
        soft = 6 - depth * 0.03

        def dark(X, Y):
            i = np.clip((X + 1200) * F(0.25), 0, xs.size - 1).astype(np.int32)
            return ramp(Y - lo[i], -soft, soft) * ramp(hi[i] - Y, -soft, soft)

        return dark

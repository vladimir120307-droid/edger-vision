"""Finds the board in the pictures and measures its edges in millimetres.

Two light bars flash one after the other, one from each side. The sawn face is level and looks
the same in both pictures once the distance to the lamps is taken out. The wane slopes, so it is
bright in one and dark in the other, whatever the colour of the wood. That gives the clean edge.
The outer edge is where the brightly lit wane drops to the dark hall behind it.

Both edges are traced along the whole board at once, so a flake of bark, a heap of sawdust or a
chain behind the edge cannot pull a single spot away.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .camera import Camera, smooth_map
from .layout import Layout

F = np.float32
DY = 0.5  # mm per row of the straightened picture
SECTION = 5  # mm of board per measured section, one column per mm


@dataclass
class Board:
    x: np.ndarray  # middle of each section in mm
    outer: np.ndarray  # 2 x n, low and high edge of the board where it is widest
    clean: np.ndarray  # 2 x n, edges of the face without wane, nan where there is none
    ends: tuple[float, float]
    thickness: float
    trouble: list[str] = field(default_factory=list)  # reasons not to trust the result
    picture: np.ndarray | None = None  # brighter of the two exposures, 1 mm per pixel, y up
    seen: np.ndarray | None = None  # the outer edge as it looks in that picture


class NoBoard(Exception):
    picture: np.ndarray | None = None  # what there was to see instead


def straighten(cam: Camera, images, z: float, xs: tuple[float, float], ys: tuple[float, float]) -> np.ndarray:
    """Looks straight down at the plane z: 1 mm per column, DY per row, rows run with y."""
    w, h = int(round(xs[1] - xs[0])), int(round((ys[1] - ys[0]) / DY))

    def where(p):
        return cam.project(np.column_stack([xs[0] + p[:, 0] + 0.5, ys[0] + (p[:, 1] + 0.5) * DY, np.full(len(p), z)]))

    m = smooth_map(where, w, h)
    return np.stack([cv2.remap(i, m[..., 0], m[..., 1], cv2.INTER_LINEAR).astype(F) for i in images])


def _across(img, kernel) -> np.ndarray:
    """Filters each section across the board."""
    k = np.asarray(kernel, F)[::-1].reshape(-1, 1)
    return cv2.filter2D(img, cv2.CV_32F, k[::-1], borderType=cv2.BORDER_REPLICATE)


def _sides(gap: int, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Kernels for the mean of n rows below and of n rows above a point, `gap` rows away from it."""
    size = 2 * (gap + n) - 1
    lo, hi = np.zeros(size), np.zeros(size)
    lo[:n], hi[-n:] = 1 / n, 1 / n
    return lo, hi


def trace(score: np.ndarray, price: float = 0.05) -> np.ndarray:
    """The row of the best continuous line through all columns.

    Works in steps of two rows, 1 mm. The line moves 1 mm per section of 5 mm at most and pays
    `price` for it.
    """
    rows, n = score.shape
    rows //= 2
    score = score[: 2 * rows].reshape(rows, 2, n).max(axis=1).T.copy()
    best = score[0].copy()
    back = np.zeros((n, rows), np.int8)
    cand = np.full((3, rows), -np.inf, F)
    for i in range(1, n):
        np.subtract(best[:-1], price, out=cand[0, 1:])
        cand[1] = best
        np.subtract(best[1:], price, out=cand[2, :-1])
        back[i] = cand.argmax(axis=0)
        best = cand.max(axis=0) + score[i]
    path = np.empty(n, int)
    path[-1] = int(best.argmax())
    for i in range(n - 1, 0, -1):
        path[i - 1] = path[i] + back[i, path[i]] - 1
    return 2 * path


def _peak(img, path, reach: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Exact place of the steepest change near the traced row, and how steep it is."""
    rows, n = img.shape
    r = np.clip(path + np.arange(-reach, reach + 1)[:, None], 1, rows - 2)
    near = np.take_along_axis(img, r, 0)
    j = np.take_along_axis(r, near.argmax(axis=0)[None], 0)[0]
    a, b, c = (img[j + d, np.arange(n)] for d in (-1, 0, 1))
    bend = a - 2 * b + c
    return j + np.where(bend < 0, (a - c) / (2 * np.where(bend < 0, bend, -1)), 0).clip(-1, 1), b


def _steady(y, ok, window: int = 9) -> np.ndarray:
    """Replaces unsure sections by their neighbours and takes out jitter of single sections."""
    i = np.arange(y.size)
    if ok.sum() < 10:
        return np.full(y.size, np.nan)
    y = np.interp(i, i[ok], y[ok])
    pad = window
    p = np.pad(y, pad, mode="reflect", reflect_type="odd")
    views = np.lib.stride_tricks.sliding_window_view(p, 2 * pad + 1)
    middle = np.median(views, axis=1)
    y = np.where(np.abs(y - middle) > 1.5 / DY, middle, y)
    k = np.hanning(window + 2)[1:-1]
    return np.convolve(np.pad(y, window // 2, mode="reflect", reflect_type="odd"), k / k.sum(), "valid")


def measure(shots, cameras: list[Camera], thickness: float, layout: Layout | None = None) -> Board:
    """shots holds 2 x height x width pixels for each camera, lit from the low side and from the high side."""
    layout = layout or Layout()
    T = float(thickness)
    borders = [layout.x[0], *layout.seams, layout.x[1]]
    parts = [
        straighten(cam, img, T, (borders[k], borders[k + 1]), layout.y)
        for k, (cam, img) in enumerate(zip(cameras, shots))
    ]
    flat = np.concatenate(parts, axis=2)  # 2 x rows x mm
    rows, mm = flat.shape[1:]
    picture = cv2.resize(flat.max(axis=0), (mm, int(rows * DY)), interpolation=cv2.INTER_AREA)[::-1]
    picture = np.clip(picture, 0, 255).astype(np.uint8)
    try:
        board = _edges(flat, cameras, T, layout)
    except NoBoard as e:
        e.picture = picture
        raise
    board.picture = picture
    return board


def _edges(flat, cameras, T: float, layout: Layout) -> Board:
    rows, mm = flat.shape[1:]
    n = mm // SECTION
    sections = flat.reshape(2, rows, n, SECTION).mean(axis=3)
    x = layout.x[0] + (np.arange(n) + 0.5) * SECTION
    y = layout.y[0] + (np.arange(rows) + 0.5) * DY
    home = np.searchsorted(layout.seams, x)  # which camera sees each section
    centre = np.array([c.centre for c in cameras])[home]

    # Level the two exposures: what a level surface at this height gets from each lamp.
    down = layout.lamp_z - T
    due = [down / ((s * layout.lamp_y - y) ** 2 + down**2) for s in (-1, 1)]
    low, high = (sections[k] / (due[k] / due[k].max()).astype(F)[:, None] for k in (0, 1))
    bright = np.maximum(low, high)
    tilt = (high - low) / (high + low + 8)

    first, last = _roughly(bright)
    part = slice(first, last)
    x, home, centre = x[part], home[part], centre[part]
    tilt, bright = tilt[:, part], bright[:, part]
    raw = sections[:, :, part]

    # The clean face: tilt steps up from the low wane to the face and again to the high wane.
    lo_k, hi_k = _sides(1, 6)
    rise = _across(tilt, hi_k) - _across(tilt, lo_k)
    rise[bright < 18] = 0
    middle = _middle(bright)
    above = np.arange(rows)[:, None] > middle
    steep = _across(tilt, _slope(1.6))
    clean, sure = [], []
    for side in (~above, above):
        row, strength = _peak(np.where(side, steep, 0), trace(np.where(side, np.clip(rise, 0, 0.5), -1)))
        ok = strength > 0.10
        clean.append(_steady(row, ok))
        sure.append(ok)
    clean = np.array(clean)

    # The outer edge, in the picture lit from its own side.
    chains = np.array([[c - layout.chain_width / 2 - 6, c + layout.chain_width / 2 + 6] for c in layout.chains])
    outer, seen = [], []
    for side, img in ((0, raw[0]), (1, raw[1])):
        inside, outside = (hi_k, lo_k) if side == 0 else (lo_k, hi_k)
        a, b = _across(img, inside), _across(img, outside)
        drop = np.clip((a - b) / (a + b + 12), 0, 0.6)
        beyond = np.arange(rows)[:, None] < clean[0] + 1 if side == 0 else np.arange(rows)[:, None] > clean[1] - 1
        # Chains lie at z = 0 right behind the edge and are as bright as the wood.
        at = centre[:, 0] + (x - centre[:, 0]) * centre[:, 2] / (centre[:, 2] - T)
        hidden = ((at[:, None] > chains[:, 0]) & (at[:, None] < chains[:, 1])).any(axis=1)
        drop[:, hidden] = 0
        slope = _across(img, _slope(1.2)) * (1 if side == 0 else -1)
        path = trace(np.where(beyond, drop, -1))
        row, strength = _peak(np.where(beyond, slope, 0), path)
        ok = ~hidden & (np.take_along_axis(drop, path[None], 0)[0] > 0.10)
        outer.append(_steady(row, ok))
        sure.append(ok | hidden)
        seen.append(ok)
    outer = np.array(outer)

    # Sections before and after the board have no edges on both sides.
    wood = (sure[0] & sure[1]) | (seen[0] & seen[1])
    for a, b in _runs(hidden):  # behind a chain: there is wood if there is wood on both sides of it
        wood[a:b] |= wood[max(a - 4, 0) : a].any() and wood[b : b + 4].any()
    ends = _ends(flat.max(axis=0), first, wood, middle)
    on = (np.arange(first, last) * SECTION >= ends[0]) & (np.arange(first + 1, last + 1) * SECTION <= ends[1])
    ends = (layout.x[0] + ends[0], layout.x[0] + ends[1])

    # Rows to millimetres. The outer edge is on the lower face: follow the line of sight down to it.
    clean = layout.y[0] + (clean + 0.5) * DY
    outer = layout.y[0] + (outer + 0.5) * DY
    clean, face = _face(clean, tilt, y, sure[0] & sure[1])
    looks = outer
    outer = _lower(outer, x, centre, T, home)
    outer = np.stack([np.fmin(outer[0], clean[0]), np.fmax(outer[1], clean[1])])
    x, clean, outer, looks, face = x[on], clean[:, on], outer[:, on], looks[:, on], face[on]

    trouble = []
    if not face.any():
        trouble.append("no clean face found, the board may lie the wrong way up")
    elif max(1 - s[on][face].mean() for s in sure) > 0.3:
        trouble.append("an edge is hard to see on much of the board")
    if np.nanmin(outer) < layout.y[0] + 8 or np.nanmax(outer) > layout.y[1] - 8:
        trouble.append("the board reaches out of the picture")
    if ends[0] < layout.x[0] + 4 or ends[1] > layout.x[1] - 4:
        trouble.append("the end of the board is out of the picture")
    return Board(x, outer, clean, ends, T, trouble, seen=looks)


def _slope(sigma: float) -> np.ndarray:
    r = np.arange(-int(4 * sigma) - 1, int(4 * sigma) + 2)
    g = r * np.exp(-(r**2) / (2 * sigma**2))
    return g / (g * np.sign(r)).sum() * 2 / (sigma * np.sqrt(2 * np.pi)) * sigma


def _runs(on) -> np.ndarray:
    """Start and stop of each run of true values."""
    return np.flatnonzero(np.diff(np.pad(on, 1).astype(int))).reshape(-1, 2)


def _closed(on, gap: int = 9) -> np.ndarray:
    """Fills runs of false values shorter than gap."""
    pad = np.pad(on, gap).astype(np.uint8)[None]
    return cv2.morphologyEx(pad, cv2.MORPH_CLOSE, np.ones((1, gap), np.uint8))[0][gap:-gap] > 0


def _longest(on) -> tuple[int, int]:
    """Start and stop of the longest run of true values, small gaps closed."""
    runs = _runs(_closed(on))
    if not len(runs):
        raise NoBoard("no board in the picture")
    a, b = runs[np.argmax(runs[:, 1] - runs[:, 0])]
    if (b - a) * SECTION < 600:
        raise NoBoard("no whole board in the picture")
    return int(a), int(b)


def _roughly(bright) -> tuple[int, int]:
    """Sections that may have wood in them: at least 50 mm across are about as bright as the brightest."""
    k = int(50 / DY)
    level = np.partition(bright, -k, axis=0)[-k]
    if np.quantile(level, 0.9) < 45:
        raise NoBoard("no board in the picture")
    return _longest(level > 0.45 * np.quantile(level, 0.8))


def _middle(bright) -> np.ndarray:
    """A straight line through the middle of the wood, in rows."""
    w = (bright > 0.5 * np.quantile(bright[::8, ::8], 0.9)).astype(F)
    i = np.arange(bright.shape[1])
    m = (w * np.arange(bright.shape[0])[:, None]).sum(axis=0) / np.maximum(w.sum(axis=0), 1)
    for _ in range(3):
        k = np.polyfit(i, m, 1)
        off = np.abs(m - np.polyval(k, i))
        keep = off <= max(np.quantile(off, 0.8), 1e-6)
        i, m = i[keep], m[keep]
    return np.polyval(k, np.arange(bright.shape[1]))


def _face(clean, tilt, y, sure):
    """Drops the clean edges where the face between them has run out.

    There the two round sides meet in a ridge, and the tilt passes over it without a step.
    """
    lo, hi = clean
    inside = (y[:, None] > lo + 2) & (y[:, None] < hi - 2)
    level = np.abs(tilt - np.median(tilt[inside])) < 0.2 if inside.any() else inside
    share = (inside & level).sum(axis=0) / np.maximum(inside.sum(axis=0), 1)
    face = (hi - lo > 12) & (share > 0.6) & _closed(sure)
    return np.where(face, clean, np.nan), face


def _lower(outer, x, centre, T, home) -> np.ndarray:
    """Moves the outer edge from the plane of the upper face to that of the lower face."""
    out = np.full_like(outer, np.nan)
    f = centre[:, 2] / (centre[:, 2] - T)
    for k in np.unique(home):
        mine = home == k
        down_x = centre[mine, 0] + (x[mine] - centre[mine, 0]) * f[mine]
        for s in (0, 1):
            down_y = centre[mine, 1] + (outer[s, mine] - centre[mine, 1]) * f[mine]
            out[s, mine] = np.interp(x[mine], down_x, down_y)
    return out


def _ends(bright, first, edges, middle) -> tuple[int, int]:
    """Columns where the board starts and stops, from the brightness along its middle."""
    a, b = _longest(edges)
    out = []
    for i, inward in ((a, 1), (b, -1)):
        guess = (first + i) * SECTION
        # From 45 mm outside the guess to 45 mm inside.
        cols = np.clip(guess + inward * np.arange(-45, 45), 0, bright.shape[1] - 1)
        r = int(middle[min(max(i, 0), len(middle) - 1)])
        s = bright[max(r - 24, 0) : r + 24][:, cols].mean(axis=0)
        # The best place to split the strip into dark and bright.
        total, seen = s.sum(), np.cumsum(s)
        n = np.arange(1, s.size)
        gap = (total - seen[:-1]) / (s.size - n) - seen[:-1] / n
        k = int(np.argmax(gap * np.sqrt(n * (s.size - n)))) + 1
        out.append(int(guess + inward * (k - 45)))
    return out[0], out[1] + 1

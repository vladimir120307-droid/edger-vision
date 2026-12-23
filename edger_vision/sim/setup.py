"""The calibration day on the simulated machine, from printed targets to a calibration file."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ..calibrate import BEAM_DICT, Watch, lens, lens_board, marker_corners, place
from .render import F, Plate, Shot

BEAM_MARKER = 80.0


def _print(img, white=0.8, black=0.05) -> np.ndarray:
    return cv2.GaussianBlur(np.where(img > 127, F(white), F(black)), (0, 0), 1.0)


def _turned(rng, tilt: float, spin: float) -> tuple[np.ndarray, np.ndarray]:
    a = np.radians([rng.uniform(-tilt, tilt), rng.uniform(-tilt, tilt), rng.uniform(-spin, spin)])
    R = cv2.Rodrigues(np.array([0, 0, a[2]]))[0] @ cv2.Rodrigues(np.array([a[0], a[1], 0]))[0]
    return R[:, 0], -R[:, 1]


def lens_shots(shot: Shot, rng, count: int = 14) -> list[list[np.ndarray]]:
    """Pictures for each camera, a ChArUco board held under it at different heights and angles."""
    board = lens_board()
    texture = _print(board.generateImage((2700, 1620), marginSize=0))
    out = [[] for _ in shot.cams]
    for _ in range(count):
        held = []
        for cam in shot.cams:
            at = [cam.centre[0] + rng.uniform(-550, 550), rng.uniform(-90, 90), rng.uniform(150, 650)]
            held.append(Plate(texture, 1 / 3, np.array(at), *_turned(rng, 32, 12)))
        for k, img in enumerate(shot(None, rng, plates=held)):
            out[k].append(img.max(axis=0))
    return out


def beam(rng, height: float, survey: float) -> tuple[list[Plate], dict[int, np.ndarray]]:
    """A beam with markers every 200 mm in two rows, and their positions as measured with `survey` mm of error."""
    plates, where = [], {}
    for i in range(42):
        x, y = 50 + 200.0 * (i // 2), (-110.0, 110.0)[i % 2]
        m = np.pad(cv2.aruco.generateImageMarker(BEAM_DICT, i, 280), 35, constant_values=255)
        at = np.array([x, y, height])
        plates.append(Plate(_print(m), BEAM_MARKER / 280, at))
        where[i] = marker_corners(at + [*rng.normal(0, survey, 2), 0], BEAM_MARKER)
    return plates, where


@dataclass
class Pictures:
    """Everything photographed on the calibration day. The outer lists are cameras."""

    lens: list[list[np.ndarray]]
    beam: dict[float, list[np.ndarray]]  # by height of the markers above the chains
    marks: dict[float, dict[int, np.ndarray]]  # their measured corners
    empty: list[np.ndarray]


def pictures(shot: Shot, seed: int = 11, survey: float = 0.1, count: int = 14) -> Pictures:
    rng = np.random.default_rng(seed)
    same = rng.integers(0, 2**31)  # one beam, so the errors of its markers are the same at both heights
    beams, marks = {}, {}
    for height in (0.0, 150.0):
        plates, marks[height] = beam(np.random.default_rng(same), height, survey)
        beams[height] = [v.max(axis=0) for v in shot(None, rng, plates=plates)]
    empty = [v.max(axis=0) for v in shot(None, rng)]
    return Pictures(lens_shots(shot, rng, count), beams, marks, empty)


def calibrate(shot: Shot, seed: int = 11, survey: float = 0.1) -> tuple[list[Watch], dict]:
    """What a person does with a real machine, done with simulated pictures."""
    day = pictures(shot, seed, survey)
    watches, report = [], []
    for k, cam in enumerate(shot.cams):
        K, dist, rms = lens(day.lens[k])
        placed, off = place(cam.size, K, dist, [(day.beam[z][k], day.marks[z]) for z in day.beam])
        watches.append(Watch.start(placed, day.empty[k]))
        report.append({"lens_px": round(rms, 3), "place_px": round(off, 3), "marks": len(watches[-1].marks)})
    return watches, {"cameras": report}


def write(folder, day: Pictures) -> None:
    """The folder that `edger-vision calibrate` reads."""
    out = Path(folder)
    for k in range(len(day.empty)):
        cam = out / f"camera-{k + 1}"
        (cam / "lens").mkdir(parents=True, exist_ok=True)
        for i, img in enumerate(day.lens[k], 1):
            cv2.imwrite(str(cam / "lens" / f"{i:02d}.png"), img)
        for z, imgs in day.beam.items():
            cv2.imwrite(str(cam / f"beam-{z:g}.png"), imgs[k])
        cv2.imwrite(str(cam / "empty.png"), day.empty[k])
    with open(out / "beam.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["marker", "x", "y", "z", "size"])
        for z, marks in day.marks.items():
            for i, corners in marks.items():
                x, y = corners[:, :2].mean(axis=0)
                w.writerow([i, f"{x:.2f}", f"{y:.2f}", f"{z:g}", f"{BEAM_MARKER:g}"])


if __name__ == "__main__":
    import sys

    from .render import true_cameras

    write(sys.argv[1], pictures(Shot(true_cameras())))

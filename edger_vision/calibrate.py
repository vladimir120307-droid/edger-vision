"""From pictures of printed targets to cameras in machine coordinates.

1. `lens` finds focal length and distortion from a ChArUco board shown at different angles.
2. `place` finds where the camera hangs from a beam with markers at measured positions, laid on
   the chains and then on spacers. The accuracy of the whole machine rests on that beam.
3. `Watch` looks at markers bolted to the frame in every picture. A bracket that turns by a
   twentieth of a degree moves the board by almost 2 mm, and this takes it out again.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import cv2
import numpy as np

from .camera import Camera

FRAME_DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
BEAM_DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)
LENS_DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)


class CalibrationError(Exception):
    pass


def lens_board() -> cv2.aruco.CharucoBoard:
    """900 x 540 mm, squares of 60 mm."""
    return cv2.aruco.CharucoBoard((15, 9), 60.0, 44.0, LENS_DICT)


def _marker_detector(dictionary) -> cv2.aruco.ArucoDetector:
    p = cv2.aruco.DetectorParameters()
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    p.cornerRefinementWinSize = 5
    p.cornerRefinementMinAccuracy = 0.005
    p.cornerRefinementMaxIterations = 60
    return cv2.aruco.ArucoDetector(dictionary, p)


def lens(images, board=None) -> tuple[np.ndarray, np.ndarray, float]:
    """Camera matrix, distortion and the mean reprojection error in pixels."""
    board = board or lens_board()

    def read(img):
        corners, ids, *_ = cv2.aruco.CharucoDetector(board).detectBoard(img)
        if ids is None or len(ids) < 20:
            return None
        cv2.cornerSubPix(img, corners, (7, 7), (-1, -1), (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 0.002))
        return [a.astype(np.float32) for a in board.matchImagePoints(corners, ids)]

    with ThreadPoolExecutor(4) as pool:
        seen = [r for r in pool.map(read, images) if r]
    points, pixels = [p for p, _ in seen], [q for _, q in seen]
    if len(points) < 8:
        raise CalibrationError(f"the board is readable in {len(points)} pictures, 8 are needed")
    h, w = images[0].shape
    rms, K, dist, *_ = cv2.calibrateCamera(points, pixels, (w, h), None, None)
    return K, dist.ravel()[:5], float(rms)


def find_markers(img, dictionary) -> dict[int, np.ndarray]:
    """Corners of each marker, 4 x 2 pixels."""
    corners, ids, _ = _marker_detector(dictionary).detectMarkers(img)
    return {} if ids is None else {int(i): c.reshape(4, 2) for i, c in zip(ids.ravel(), corners)}


def marker_corners(middle, size: float) -> np.ndarray:
    """Corners of a marker that lies flat with its top towards +y, in the order the detector uses."""
    h = size / 2
    return np.asarray(middle, float) + [[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]]


def place(size, K, dist, views) -> tuple[Camera, float]:
    """The camera in machine coordinates and the mean error in pixels.

    views holds (image, {marker id: 4 x 3 corner positions in mm}) for each height of the beam.
    """
    points, pixels = [], []
    for img, where in views:
        for i, c in find_markers(img, BEAM_DICT).items():
            if i in where:
                points.append(where[i])
                pixels.append(c)
    if len(points) < 6:
        raise CalibrationError(f"{len(points)} markers of the beam are readable, 6 are needed")
    points, pixels = np.concatenate(points), np.concatenate(pixels).astype(float)
    ok, rvec, tvec = cv2.solvePnP(points, pixels, K, dist, flags=cv2.SOLVEPNP_SQPNP)
    rvec, tvec = cv2.solvePnPRefineLM(points, pixels, K, dist, rvec, tvec)
    cam = Camera(tuple(size), K, dist, rvec.ravel(), tvec.ravel())
    off = cam.project(points) - pixels
    return cam, float(np.sqrt((off**2).sum(1).mean()))


@dataclass
class Watch:
    """Keeps a camera true between calibrations."""

    camera: Camera
    marks: dict[int, np.ndarray] = field(default_factory=dict)  # corners in mm
    reach: int = 40  # pixels around the expected place that are searched

    @classmethod
    def start(cls, camera: Camera, img, height: float = 0.0) -> Watch:
        """Notes where the frame markers are, as seen right after the calibration."""
        marks = {}
        for i, c in find_markers(img, FRAME_DICT).items():
            xy = camera.at_height(c, height)
            marks[i] = np.column_stack([xy, np.full(4, height)])
        if len(marks) < 3:
            raise CalibrationError(f"{len(marks)} frame markers are readable, 3 are needed")
        return cls(camera, marks)

    def correct(self, exposures) -> tuple[Camera, float, int]:
        """The camera as it hangs now, how far it has moved the picture in mm, and the markers seen."""
        w, h = self.camera.size
        detector = _marker_detector(FRAME_DICT)
        points, pixels = [], []
        for i, corners in self.marks.items():
            px = self.camera.project(corners)
            x0, y0 = np.maximum(px.min(0) - self.reach, 0).astype(int)
            x1, y1 = np.minimum(px.max(0) + self.reach, [w, h]).astype(int)
            # A thick board can put a marker into the shadow of one lamp, but not of both.
            crop = exposures[:, y0:y1, x0:x1].max(axis=0)
            found, ids, _ = detector.detectMarkers(crop)
            for c, j in zip(found, [] if ids is None else ids.ravel()):
                if j == i:
                    points.append(corners)
                    pixels.append(c.reshape(4, 2) + [x0, y0])
        if len(points) < 3:
            return self.camera, float("nan"), len(points)
        p, q = np.concatenate(points), np.concatenate(pixels).astype(float)
        cam = self.camera
        off = cam.at_height(q, p[0, 2]) - p[:, :2]
        rvec, tvec = cv2.solvePnPRefineLM(
            p, q, cam.K, cam.dist, cam.rvec.reshape(3, 1).copy(), cam.tvec.reshape(3, 1).copy()
        )
        return cam.moved(rvec, tvec), float(np.hypot(*off.T).max()), len(points)

    def to_json(self) -> dict:
        return {"camera": self.camera.to_json(), "marks": {str(i): m.tolist() for i, m in self.marks.items()}}

    @classmethod
    def from_json(cls, d: dict) -> Watch:
        return cls(Camera.from_json(d["camera"]), {int(i): np.array(m) for i, m in d["marks"].items()})

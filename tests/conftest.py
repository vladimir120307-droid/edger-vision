"""One calibration for all tests, done the way the README tells a person to do it."""

import csv

import numpy as np
import pytest

from edger_vision import cli
from edger_vision.sim import setup
from edger_vision.sim.render import Shot, true_cameras
from edger_vision.station import load_calibration


@pytest.fixture(scope="session")
def calibration(tmp_path_factory):
    folder = tmp_path_factory.mktemp("calibration")
    setup.write(folder / "pictures", setup.pictures(Shot(true_cameras()), count=9))
    with open(folder / "pictures" / "beam.csv", newline="") as f:
        assert len(list(csv.DictReader(f))) == 84
    cli.main(["calibrate", str(folder / "pictures"), "--out", str(folder / "calibration.json")])
    return folder / "calibration.json"


@pytest.fixture
def watches(calibration):
    return load_calibration(calibration)


def errors(board, true):
    """Distance from the true edges in mm: outer edge, edge of the clean face."""
    outer = np.abs(board.outer - true.edges_at(board.x, "outer")).ravel()
    clean = np.abs(board.clean - true.edges_at(board.x, "clean"))
    wide = np.ptp(true.edges_at(board.x, "clean"), axis=0) > 40
    clean = clean[:, wide].ravel()
    return outer, clean[np.isfinite(clean)]

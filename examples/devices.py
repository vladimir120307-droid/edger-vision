"""The two functions a real machine has to provide. These here ask the simulator."""

import numpy as np

from edger_vision.sim.line import SimLine

line = SimLine()


def cameras(board: int) -> list[np.ndarray]:
    """One array per camera, uint8, 2 x height x width.

    [0] is taken with only the light bar at negative y on, [1] with only the other one.
    The board must not move between the two, and exposure and gain stay fixed.
    """
    return line.grab(board)


def laser(board: int) -> float:
    """Thickness of the board in millimetres."""
    return line.thickness(board)

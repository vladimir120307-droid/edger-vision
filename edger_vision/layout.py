"""Where things are on the machine, in millimetres. The station and the simulator share it."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Layout:
    x: tuple[float, float] = (0.0, 4200.0)  # the measured field
    y: tuple[float, float] = (-300.0, 300.0)
    seams: tuple[float, ...] = (2100.0,)  # where one camera takes over from the next
    lamp_y: float = 900.0  # one light bar at -lamp_y, one at +lamp_y, along the whole field
    lamp_z: float = 700.0
    chains: tuple[float, ...] = (300.0, 1020.0, 1740.0, 2460.0, 3180.0, 3900.0)
    chain_width: float = 70.0
    marker_mm: float = 45.0  # ArUco markers bolted to the frame, they show when a camera has moved

    def markers(self) -> dict[int, tuple[float, float, float]]:
        """Middle of each frame marker."""
        out = {}
        for i, x in enumerate((90, 700, 1400, 2030, 2170, 2800, 3500, 4110)):
            out[2 * i] = (float(x), -325.0, 0.0)
            out[2 * i + 1] = (float(x), 325.0, 0.0)
        return out

"""Single-lane polyline geometry for the NeuroDrive simulation.

Coordinates match the existing canvas: +x right, +y down, headings
increase clockwise. Positive lateral offset is to the vehicle's right.
All lengths are simulation units.
"""
from bisect import bisect_right
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class RoadSample:
    station: float
    x: float
    y: float
    heading: float


@dataclass(frozen=True)
class RoadProjection:
    station: float
    x: float
    y: float
    heading: float
    lateral_offset: float
    distance: float


class Road:
    """Finite, non-self-intersecting centerline with constant lane width.

    Projection and sampling use the piecewise-linear centerline. At a
    vertex the heading may change discontinuously. Use dense samples
    for gradual curves.
    """

    def __init__(self, points, lane_width=1.2):
        self.points = tuple((float(x), float(y)) for x, y in points)
        self.lane_width = float(lane_width)
        if len(self.points) < 2:
            raise ValueError("a road needs at least two points")
        if not math.isfinite(self.lane_width) or self.lane_width <= 0:
            raise ValueError("lane width must be finite and positive")
        if not all(math.isfinite(v) for p in self.points for v in p):
            raise ValueError("non-finite coordinates")

        stations = [0.0]
        segments = []
        for (ax, ay), (bx, by) in zip(self.points, self.points[1:]):
            dx, dy = bx - ax, by - ay
            length = math.hypot(dx, dy)
            if length <= 1e-9:
                raise ValueError("consecutive road points must differ")
            segments.append((dx / length, dy / length, length))
            stations.append(stations[-1] + length)

        self._segments = tuple(segments)
        self.stations = tuple(stations)
        self.length = self.stations[-1]

    @staticmethod
    def _heading(ux, uy):
        return math.degrees(math.atan2(uy, ux)) % 360.0

    def sample(self, station):
        """Interpolate at a clamped arc-length station."""
        if not math.isfinite(station):
            raise ValueError("station must be finite")
        station = max(0.0, min(float(station), self.length))
        i = min(bisect_right(self.stations, station) - 1,
                len(self._segments) - 1)
        ax, ay = self.points[i]
        ux, uy, _ = self._segments[i]
        along = station - self.stations[i]
        return RoadSample(station, ax + along * ux, ay + along * uy,
                          self._heading(ux, uy))

    def project(self, x, y):
        """Find the closest point and signed lateral offset."""
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError("position must be finite")
        best = None
        for i, (ux, uy, length) in enumerate(self._segments):
            ax, ay = self.points[i]
            along = max(0.0, min(length, (x - ax) * ux + (y - ay) * uy))
            px, py = ax + along * ux, ay + along * uy
            dx, dy = x - px, y - py
            distance = math.hypot(dx, dy)
            if best is None or distance < best.distance - 1e-12:
                best = RoadProjection(
                    self.stations[i] + along, px, py,
                    self._heading(ux, uy), -uy * dx + ux * dy,
                    distance,
                )
        return best

    def contains(self, x, y):
        """Check a POINT in the lane, including finite end caps.

        This is not a rectangular vehicle or swept-motion safety check.
        """
        p = self.project(x, y)
        tol = 1e-9
        if p.distance > self.lane_width / 2 + tol:
            return False
        if p.station <= tol:
            ax, ay = self.points[0]
            ux, uy, _ = self._segments[0]
            if (x - ax) * ux + (y - ay) * uy < -tol:
                return False
        if p.station >= self.length - tol:
            bx, by = self.points[-1]
            ux, uy, _ = self._segments[-1]
            if (x - bx) * ux + (y - by) * uy > tol:
                return False
        return True

    def boundaries(self):
        """Approximate left/right boundary polylines for display."""
        left, right = [], []
        half = self.lane_width / 2
        for i, (x, y) in enumerate(self.points):
            a = self._segments[max(0, i - 1)]
            b = self._segments[min(i, len(self._segments) - 1)]
            ux, uy = a[0] + b[0], a[1] + b[1]
            norm = math.hypot(ux, uy)
            if norm <= 1e-9:
                ux, uy, norm = b[0], b[1], 1.0
            nx, ny = -uy / norm, ux / norm
            left.append((x - half * nx, y - half * ny))
            right.append((x + half * nx, y + half * ny))
        return tuple(left), tuple(right)


def make_road(name, lane_width=1.2):
    """Generate three finite roads starting at (0, 0), approximately east."""
    if name == "straight":
        points = [(0.0, 0.0), (8.0, 0.0)]
    elif name == "curve":
        radius = 4.0
        points = [
            (radius * math.sin(math.pi * i / 180),
             radius * (1.0 - math.cos(math.pi * i / 180)))
            for i in range(91)
        ]
    elif name == "s_curve":
        points = [
            (8.0 * i / 120,
             3.0 * (i / 120 - math.sin(2 * math.pi * i / 120)
                    / (2 * math.pi)))
            for i in range(121)
        ]
    else:
        raise ValueError(f"unknown road: {name}")
    return Road(points, lane_width)

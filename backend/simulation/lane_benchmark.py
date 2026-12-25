"""Paired development benchmark of neural and conventional steering.

Both controllers receive the same geometric heading error. Everything
except the steering adapter is shared, including the body guard and
longitudinal controller. The conventional baseline is a fixed,
predeclared proportional controller, not an optimized state-of-the-art
baseline.
"""
from dataclasses import dataclass
import math
from statistics import mean
from time import perf_counter

from backend.simulation.road import Road
from backend.simulation.lane_guard import GuardedLaneFollower


class ProportionalSteering:
    """Simple heading-error baseline with the same 4-degree deadband."""
    def reset(self):
        pass

    def steer(self, error):
        if not math.isfinite(error):
            raise ValueError("heading error must be finite")
        command = 0.0 if abs(error) < 4.0 else max(-1, min(1, error / 40.0))
        return {"steering": command}


@dataclass(frozen=True)
class BenchmarkCase:
    name: str
    road: Road
    initial_offset: float
    heading_offset: float
    cruise_speed: float


def straight(length, heading_deg, width):
    angle = math.radians(heading_deg)
    return Road([(0, 0), (length * math.cos(angle),
                         length * math.sin(angle))], width)


def arc(radius, sweep_deg, width, direction):
    count = 100
    points = []
    for i in range(count + 1):
        t = math.radians(sweep_deg) * i / count
        points.append((radius * math.sin(t),
                       direction * radius * (1 - math.cos(t))))
    return Road(points, width)


def s_road(length, offset, width):
    points = []
    for i in range(121):
        t = i / 120
        points.append((length * t, offset * (t - math.sin(2 * math.pi * t)
                                             / (2 * math.pi))))
    return Road(points, width)


def benchmark_cases():
    """Previously untested road configurations; do not tune on results
    and then describe repeated runs as independent holdout validation.
    """
    return [
        BenchmarkCase("straight_heading_error",
                      straight(7, 0, 1.0), -0.18, 15.0, 0.36),
        BenchmarkCase("left_arc_r3",
                      arc(3.0, 90, 1.0, -1), 0.18, 10.0, 0.36),
        BenchmarkCase("tight_right_arc",
                      arc(2.5, 100, 0.95, 1), -0.14, -8.0, 0.32),
        BenchmarkCase("reverse_s_curve",
                      s_road(7.0, -2.4, 0.90), 0.15, 8.0, 0.36),
        BenchmarkCase("long_s_faster",
                      s_road(9.0, 3.7, 1.05), -0.20, -12.0, 0.46),
        BenchmarkCase("angled_narrow_straight",
                      straight(6.5, 30.0, 0.85), 0.12, -12.0, 0.40),
    ]


class BenchmarkFollower(GuardedLaneFollower):
    def __init__(self, case, brain, vehicle, geometry):
        self.heading_offset = case.heading_offset
        super().__init__(case.road, brain, vehicle, geometry,
                         initial_offset=case.initial_offset)
        if not 0 < case.cruise_speed <= vehicle.config.max_speed:
            raise ValueError("benchmark speed exceeds vehicle limits")
        self.cruise_speed = case.cruise_speed

    def reset(self):
        # Start at the same lateral offset as Phase 7.12, then explicitly
        # initialize the new heading and recheck the complete footprint.
        super().reset()
        state = self.vehicle.state
        self.vehicle.reset(x=state.x, y=state.y,
                           heading=(state.heading + self.heading_offset) % 360)
        self.history.clear()
        self._record(None, None)
        return self.vehicle.state


def run_case(case, label, brain, vehicle, geometry, progress=None):
    sim = BenchmarkFollower(case, brain, vehicle, geometry)
    start = perf_counter()
    while sim.status in ("ready", "running"):
        sim.step()
        if progress and (sim.steps % 20 == 0 or sim.status != "running"):
            progress(sim)
    metrics = sim.metrics()
    # Use unrounded timing for the very fast proportional baseline.
    metrics.pop("mean_brain_call_ms")
    metrics["mean_steering_call_ms"] = round(mean(sim.brain_ms), 6)
    metrics["wall_time_seconds"] = round(perf_counter() - start, 4)
    return sim, {
        "scenario": case.name,
        "controller": label,
        "lane_width": case.road.lane_width,
        "initial_heading_offset": case.heading_offset,
        "cruise_speed": case.cruise_speed,
        **metrics,
    }

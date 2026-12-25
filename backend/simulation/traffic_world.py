"""Known-trajectory cross-traffic and ego-only collision guard.

Traffic agents move independently along predefined vertical tracks. Their
rectangles are conservatively enclosed in disks for the ego collision
check. No agent-to-agent collision management, perception, or real-world
intersection control is modeled.
"""
from dataclasses import dataclass
import json
import math

from backend.simulation.road import Road
from backend.simulation.lane_controller import NeuralLaneFollower
from backend.simulation.lane_guard import LaneBodyGuard
from backend.simulation.signal_world import (
    SignalCycle, SignalGuardedVehicle, SignalLaneFollower,
)


@dataclass(frozen=True)
class TrafficAgent:
    name: str
    x: float
    start_y: float
    end_y: float
    speed: float
    start_time: float
    length: float = 0.42
    width: float = 0.22

    def __post_init__(self):
        values = (self.x, self.start_y, self.end_y, self.speed,
                  self.start_time, self.length, self.width)
        if (not all(math.isfinite(v) for v in values)
                or min(self.speed, self.length, self.width) <= 0
                or self.start_time < 0 or self.start_y == self.end_y):
            raise ValueError("invalid moving traffic agent")

    @property
    def radius(self):
        return math.hypot(self.length / 2, self.width / 2)

    def position(self, time_seconds):
        """Park at the track endpoints; move monotonically between them."""
        distance = min(abs(self.end_y - self.start_y),
                       max(0.0, time_seconds - self.start_time) * self.speed)
        return self.x, self.start_y + math.copysign(distance,
                                                   self.end_y - self.start_y)

    def crosses_lane(self, t0, t1, lane_half_width, extra_margin=0.08):
        """Conservative occupancy of the ego lane over a time interval."""
        if t1 < t0:
            raise ValueError("invalid prediction interval")
        y0, y1 = self.position(t0)[1], self.position(t1)[1]
        threshold = lane_half_width + self.radius + extra_margin
        return min(y0, y1) <= threshold and max(y0, y1) >= -threshold


class TrafficAdmission:
    """Extend the deterministic signal with known cross-traffic occupancy."""
    def __init__(self, signal, agents, lane_width=1.2, dt=0.3):
        self.signal = signal
        self.agents = tuple(agents)
        self.lane_width = lane_width
        self.dt = dt
        self.forecast_steps = signal.entry_window_steps + 4

    def phase(self, step):
        return self.signal.phase(step)

    def blocks_entry(self, step):
        t0 = step * self.dt
        t1 = t0 + self.forecast_steps * self.dt
        return any(agent.crosses_lane(t0, t1, self.lane_width / 2)
                   for agent in self.agents)

    def permits_entry(self, step):
        return self.signal.permits_entry(step) and not self.blocks_entry(step)


class TrafficGuardedVehicle(SignalGuardedVehicle):
    def __init__(self, vehicle, guard, admission):
        self.agents = admission.agents
        if not self.agents:
            raise ValueError("traffic scenario requires at least one agent")
        super().__init__(vehicle, guard, admission)
        self._reset_traffic()

    def _reset_traffic(self):
        self.traffic_rejections = 0
        self.traffic_block_steps = 0
        self.traffic_wait_steps = 0
        self.last_traffic_clearance = None
        self.min_traffic_clearance = None

    def _circle_clearance(self, state, center, radius):
        """Exact point-to-ego-rectangle distance minus enclosing disk radius."""
        dx, dy = center[0] - state.x, center[1] - state.y
        theta = math.radians(state.heading)
        c, s = math.cos(theta), math.sin(theta)
        lx, ly = c * dx + s * dy, -s * dx + c * dy
        qx = max(-self.guard.rear, min(self.guard.front, lx))
        qy = max(-self.guard.width / 2, min(self.guard.width / 2, ly))
        return math.hypot(lx - qx, ly - qy) - radius

    def _pose_traffic_clearance(self, state, t):
        return min(self._circle_clearance(state, a.position(t), a.radius)
                   for a in self.agents)

    def _swept_traffic_clearance(self, before, after, t0, dt):
        curvature = abs(math.tan(math.radians(after.steering_deg))
                        / self.guard.wheelbase)
        ego_speed_bound = max(before.speed, after.speed) * (
            1 + self.guard.body_radius * curvature)
        # Each agent's constant-or-zero center speed is bounded by a.speed.
        # Relative clearance is Lipschitz with the sum of point speeds.
        # This bounds the full continuous tick, not just endpoint overlap.
        return min(
            min(self._circle_clearance(before, a.position(t0), a.radius),
                self._circle_clearance(after, a.position(t0 + dt), a.radius))
            - 0.5 * dt * (ego_speed_bound + a.speed)
            for a in self.agents
        )

    def reset(self, **kwargs):
        state = super().reset(**kwargs)
        self._reset_traffic()
        bound = self._pose_traffic_clearance(state, 0.0)
        if bound <= 0:
            raise ValueError("initial traffic clearance is not positive")
        self.last_traffic_clearance = self.min_traffic_clearance = bound
        return state

    def _trial(self, steering, throttle, dt):
        candidate, lane_clearance = super()._trial(steering, throttle, dt)
        if candidate is not None:
            t0 = self.accepted_steps * dt
            bound = self._swept_traffic_clearance(self.state, candidate.state, t0, dt)
            if not math.isfinite(bound) or bound <= 1e-9:
                self.traffic_rejections += 1
                return None, None
        return candidate, lane_clearance

    def step(self, steering, throttle, dt=0.3):
        if self.guard_stop:
            return self.state
        if not math.isclose(dt, self.cycle.dt):
            raise ValueError("traffic prediction requires a fixed control interval")

        before = self.state
        step_before = self.accepted_steps
        # Identify holds due specifically to traffic while the base light
        # would otherwise permit entry.
        traffic_hold = (not self.entered
                        and self.cycle.signal.permits_entry(step_before)
                        and self.cycle.blocks_entry(step_before))
        state = super().step(steering, throttle, dt)
        if self.accepted_steps == step_before:
            return state

        bound = self._swept_traffic_clearance(before, state, step_before * dt, dt)
        self.last_traffic_clearance = bound
        self.min_traffic_clearance = min(self.min_traffic_clearance, bound)
        if traffic_hold:
            self.traffic_block_steps += 1
            if state.speed < 1e-6 and self.stop_line - self._front_x(state) <= 0.25:
                self.traffic_wait_steps += 1
        return state

    def agent_states(self):
        t = self.accepted_steps * self.cycle.dt
        return [{"name": a.name, "x": a.position(t)[0], "y": a.position(t)[1],
                 "heading": 90.0 if a.end_y > a.start_y else 270.0,
                 "length": a.length, "width": a.width,
                 "collision_radius": a.radius} for a in self.agents]


class TrafficLaneFollower(SignalLaneFollower):
    def __init__(self, brain, vehicle, geometry, signal, agents,
                 initial_offset=0.18):
        road = Road([(0.0, 0.0), (10.0, 0.0)], lane_width=1.2)
        guard = LaneBodyGuard(road, geometry)
        admission = TrafficAdmission(signal, agents, road.lane_width)
        wrapped = TrafficGuardedVehicle(vehicle, guard, admission)
        NeuralLaneFollower.__init__(self, road, brain, wrapped,
                                    initial_offset=initial_offset)
        self.max_steps = 300

    def _record(self, heading_error, neural_steering):
        super()._record(heading_error, neural_steering)
        v = self.vehicle
        self.history[-1].update({
            "traffic_clearance_lower_bound": v.last_traffic_clearance,
            "traffic_block_steps": v.traffic_block_steps,
            "traffic_wait_steps": v.traffic_wait_steps,
            "traffic_forecast_blocked": int(v.cycle.blocks_entry(v.accepted_steps)),
            "traffic_agents_json": json.dumps(v.agent_states()),
        })

    def metrics(self):
        result = super().metrics()
        v = self.vehicle
        result.update({
            "traffic_agent_count": len(v.agents),
            "min_traffic_clearance_lower_bound": round(v.min_traffic_clearance, 5),
            "traffic_block_steps": v.traffic_block_steps,
            "traffic_only_wait_seconds": round(v.traffic_wait_steps * self.dt, 3),
            "traffic_guard_rejections": v.traffic_rejections,
            "total_intersection_wait_seconds": round(v.wait_steps * self.dt, 3),
        })
        return result


def traffic_cases():
    """Reproducible timing variants for the same straight intersection."""
    return [
        ("clear_before_arrival", SignalCycle(offset=50),
         (TrafficAgent("A", 4.9, -3, 3, 0.75, 0.0),)),
        ("cross_during_green", SignalCycle(offset=50),
         (TrafficAgent("A", 4.9, -3, 3, 0.75, 9.0),)),
        ("two_crossings", SignalCycle(offset=50),
         (TrafficAgent("A", 4.6, -3, 3, 0.70, 8.0),
          TrafficAgent("B", 5.2, 3, -3, 0.65, 17.0))),
        ("red_with_cross_traffic", SignalCycle(offset=0),
         (TrafficAgent("A", 4.9, -3, 3, 0.75, 2.0),)),
    ]

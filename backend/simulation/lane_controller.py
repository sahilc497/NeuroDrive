"""Experimental FlyBrain lane following in the known-road simulator.

The injected brain provides normalized steering. The conventional controller
chooses the lookahead point and longitudinal speed. Only sampled rear-axle
positions are checked for lane departure here, not the full swept body.
"""
import math
import time
from statistics import mean


def clamp(value, low, high):
    return max(low, min(high, value))


def wrap(angle):
    return (angle + 180.0) % 360.0 - 180.0


def lookahead_error(road, state, lookahead=0.65):
    if not math.isfinite(lookahead) or lookahead <= 0:
        raise ValueError("lookahead must be positive and finite")
    projection = road.project(state.x, state.y)
    target = road.sample(projection.station + lookahead)
    dx, dy = target.x - state.x, target.y - state.y
    bearing = (math.degrees(math.atan2(dy, dx))
               if math.hypot(dx, dy) > 1e-9 else target.heading)
    return projection, target, wrap(bearing - state.heading)


def throttle_for_speed(vehicle, target_speed, dt):
    error = target_speed - vehicle.state.speed
    rate = (vehicle.config.acceleration if error >= 0
            else vehicle.config.braking)
    return clamp(error / (rate * dt), -1.0, 1.0)


class NeuralLaneFollower:
    def __init__(self, road, brain, vehicle, *, initial_offset=0.0):
        self.road = road
        self.brain = brain
        self.vehicle = vehicle
        self.dt = 0.3
        self.lookahead = 0.65
        self.cruise_speed = 0.36
        self.start_station = 0.20
        # Stop before the end cap, leaving room for later body-footprint tests.
        self.goal_station = road.length - 0.45
        self.goal_tolerance = 0.23
        self.max_steps = 180
        if self.goal_station <= self.start_station:
            raise ValueError("road too short")
        if not math.isfinite(initial_offset):
            raise ValueError("initial offset must be finite")
        self.initial_offset = float(initial_offset)
        self.reset()

    def reset(self):
        start = self.road.sample(self.start_station)
        theta = math.radians(start.heading)
        x = start.x - math.sin(theta) * self.initial_offset
        y = start.y + math.cos(theta) * self.initial_offset
        if not self.road.contains(x, y):
            raise ValueError("initial tracking point is outside the lane")
        self.brain.reset()
        self.vehicle.reset(x=x, y=y, heading=start.heading)
        self.goal = self.road.sample(self.goal_station)
        self.status = "ready"
        self.steps = 0
        self.braking = False
        self.neural = None
        self.brain_ms = []
        self.history = []
        self._record(None, None)
        return self.vehicle.state

    def _record(self, heading_error, neural_steering):
        state = self.vehicle.state
        proj = self.road.project(state.x, state.y)
        self.history.append({
            "step": self.steps,
            "time": self.steps * self.dt,
            "x": state.x,
            "y": state.y,
            "heading": state.heading,
            "speed": state.speed,
            "wheel_angle": state.steering_deg,
            "station": proj.station,
            "lateral_offset": proj.lateral_offset,
            "centerline_distance": proj.distance,
            "heading_error": heading_error,
            "neural_steering": neural_steering,
        })

    def step(self):
        if self.status not in ("ready", "running"):
            return self.vehicle.state

        self.status = "running"
        projection, _, error = lookahead_error(
            self.road, self.vehicle.state, self.lookahead)
        remaining = self.goal_station - projection.station
        if remaining <= 0.14:
            # Latch the stop command; do not accelerate again near the goal.
            self.braking = True

        if self.braking:
            target_speed = 0.0
        else:
            target_speed = min(
                self.cruise_speed,
                max(0.12, 0.9 * (remaining - 0.08)),
            )
            if abs(error) > 25.0:
                target_speed = min(target_speed, 0.25)

        start = time.perf_counter()
        self.neural = self.brain.steer(error)
        self.brain_ms.append((time.perf_counter() - start) * 1000.0)
        steering = float(self.neural["steering"])
        if not math.isfinite(steering):
            raise ValueError("brain returned non-finite steering")
        steering = clamp(steering, -1.0, 1.0)
        throttle = throttle_for_speed(self.vehicle, target_speed, self.dt)

        state = self.vehicle.step(steering=steering, throttle=throttle, dt=self.dt)
        self.steps += 1
        self._record(error, steering)
        projection = self.road.project(state.x, state.y)
        goal_distance = math.hypot(state.x - self.goal.x, state.y - self.goal.y)

        # Detect sampled tracking-point departures; do not claim collision
        # avoidance, continuous containment, or full-body safety yet.
        if not self.road.contains(state.x, state.y):
            self.status = "lane_departure"
        elif self.braking and state.speed < 1e-6:
            if (goal_distance <= self.goal_tolerance
                    and projection.distance <= 0.18):
                self.status = "reached_and_stopped"
            else:
                self.status = "goal_miss"
        elif self.steps >= self.max_steps:
            self.status = "timeout"
        return state

    def metrics(self):
        last = self.history[-1]
        distances = [row["centerline_distance"] for row in self.history]
        path_length = sum(
            math.hypot(b["x"] - a["x"], b["y"] - a["y"])
            for a, b in zip(self.history, self.history[1:])
        )
        return {
            "status": self.status,
            "steps": self.steps,
            "initial_offset": round(self.initial_offset, 4),
            "final_goal_distance": round(
                math.hypot(last["x"] - self.goal.x, last["y"] - self.goal.y), 4),
            "final_speed": round(last["speed"], 6),
            "final_lateral_offset": round(last["lateral_offset"], 4),
            "mean_centerline_error": round(mean(distances), 4),
            "rmse_centerline_error": round(
                math.sqrt(mean(d * d for d in distances)), 4),
            "max_centerline_error": round(max(distances), 4),
            "sampled_lane_departures": sum(
                not self.road.contains(row["x"], row["y"])
                for row in self.history),
            "path_length": round(path_length, 4),
            "simulated_time": round(self.steps * self.dt, 2),
            "mean_brain_call_ms": round(mean(self.brain_ms), 2)
            if self.brain_ms else None,
        }

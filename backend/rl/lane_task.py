"""Phase 8.1-8.2: RL steering task using the existing guarded bicycle.

The action replaces the steering adapter only. The Phase 7 lookahead,
speed planner, arrival condition and independent lane guard remain intact.
This module does not import FlyBrain, Gymnasium or a learning algorithm.
"""
import math

import numpy as np

from backend.simulation.geometry import VehicleGeometry
from backend.simulation.vehicle import BicycleVehicle
from backend.simulation.lane_benchmark import (
    BenchmarkCase, BenchmarkFollower, benchmark_cases, straight, arc, s_road,
)
from backend.simulation.lane_controller import lookahead_error, wrap


OBSERVATION_NAMES = (
    "signed_lateral_offset_over_half_width",
    "heading_error_to_lookahead_over_180",
    "heading_error_to_tangent_over_180",
    "tangent_change_ahead_0_65_over_180",
    "tangent_change_ahead_1_30_over_180",
    "speed_over_max",
    "wheel_angle_over_35",
    "remaining_station_over_road_length",
    "goal_distance_over_road_length",
    "lane_width_over_2",
    "cruise_speed_over_max",
    "previous_steering_action",
    "braking_latched",
    "remaining_attempt_fraction",
    "current_body_clearance_over_half_width",
)


class ExternalSteering:
    """Implements the existing steering adapter contract."""
    def __init__(self):
        self.command = 0.0

    def reset(self):
        self.command = 0.0

    def steer(self, error):
        return {"steering": self.command}


def sample_training_case(rng):
    """Generate known, finite road geometry with bounded perturbations.

    These are development/training configurations only. Future test
    configurations and seeds must be reserved before model selection.
    """
    kind = str(rng.choice(("straight", "arc", "s_curve")))
    width = float(rng.uniform(1.05, 1.35))
    offset = float(rng.uniform(-0.16, 0.16))
    heading = float(rng.uniform(-8.0, 8.0))
    cruise = float(rng.uniform(0.32, 0.44))
    if kind == "straight":
        road = straight(float(rng.uniform(6.5, 8.5)),
                        float(rng.uniform(-30, 30)), width)
    elif kind == "arc":
        road = arc(float(rng.uniform(3.0, 4.5)),
                   float(rng.uniform(55, 90)), width,
                   int(rng.choice((-1, 1))))
    else:
        road = s_road(float(rng.uniform(6.5, 8.5)),
                      float(rng.uniform(1.8, 3.0)) * int(rng.choice((-1,1))),
                      width)
    return BenchmarkCase("random_" + kind, road, offset, heading, cruise)


class LaneSteeringTask:
    """Pure simulation task. One normalized steering command per tick."""
    observation_size = len(OBSERVATION_NAMES)

    def __init__(self, *, max_steps=180, vehicle_factory=BicycleVehicle,
                 geometry_factory=VehicleGeometry):
        if not isinstance(max_steps, int) or max_steps <= 0:
            raise ValueError("max_steps must be a positive integer")
        self.max_steps = max_steps
        self.vehicle_factory = vehicle_factory
        self.geometry_factory = geometry_factory
        self.case = self.sim = None
        self.adapter = ExternalSteering()
        self.previous_action = 0.0
        self.episode_return = 0.0
        self.done = True

    def reset(self, rng, case_name=None):
        if case_name is None or case_name == "random":
            case = sample_training_case(rng)
        else:
            matches = {case.name: case for case in benchmark_cases()}
            if case_name not in matches:
                raise ValueError("unknown fixed lane case: " + str(case_name))
            case = matches[case_name]
        sim = BenchmarkFollower(case, self.adapter, self.vehicle_factory(),
                                self.geometry_factory())
        sim.max_steps = self.max_steps
        self.case, self.sim = case, sim
        self.previous_action = 0.0
        self.episode_return = 0.0
        self.done = False
        return self.observation(), self.info({})

    def observation(self):
        if self.sim is None:
            raise RuntimeError("reset task before observing")
        s = self.sim
        state, road = s.vehicle.state, s.road
        projection, _, error = lookahead_error(road, state, s.lookahead)
        half = road.lane_width / 2
        vmax = s.vehicle.config.max_speed
        current = projection.heading
        ahead1 = road.sample(projection.station + 0.65).heading
        ahead2 = road.sample(projection.station + 1.30).heading
        goal_distance = math.hypot(state.x - s.goal.x, state.y - s.goal.y)
        values = [
            projection.lateral_offset / half, error / 180,
            wrap(current - state.heading) / 180,
            wrap(ahead1 - current) / 180, wrap(ahead2 - current) / 180,
            state.speed / vmax, state.steering_deg / 35.0,
            (s.goal_station - projection.station) / road.length,
            goal_distance / road.length, road.lane_width / 2,
            s.cruise_speed / vmax, self.previous_action, float(s.braking),
            (self.max_steps - s.steps) / self.max_steps,
            s.vehicle.last_clearance / half,
        ]
        a = np.asarray(values, dtype=np.float32)
        if not np.all(np.isfinite(a)):
            raise RuntimeError("non-finite simulation observation")
        return np.clip(a, -1.0, 1.0)

    def info(self, terms):
        s = self.sim
        v = s.vehicle
        p, _, error = lookahead_error(s.road, v.state, s.lookahead)
        return {
            "scenario": self.case.name,
            "road_length": s.road.length,
            "lane_width": s.road.lane_width,
            "initial_offset": self.case.initial_offset,
            "initial_heading_offset": self.case.heading_offset,
            "cruise_speed": self.case.cruise_speed,
            "status": s.status,
            "steps": s.steps,
            "accepted_steps": v.accepted_steps,
            "simulated_time": v.accepted_steps * s.dt,
            "station": p.station,
            "heading_error_deg": error,
            "centerline_error": p.distance,
            "lateral_offset": p.lateral_offset,
            "goal_distance": math.hypot(v.state.x-s.goal.x, v.state.y-s.goal.y),
            "speed": v.state.speed,
            "guard_brake_steps": v.brake_steps,
            "guard_rejected_steps": v.rejected_steps,
            "guard_stop": bool(v.guard_stop),
            "body_clearance_lower_bound": v.last_clearance,
            "min_accepted_body_clearance_bound": v.min_clearance,
            "episode_return": self.episode_return,
            "reward_terms": terms,
        }

    def step(self, action):
        if self.done or self.sim is None:
            raise RuntimeError("reset required before a new episode")
        a = np.asarray(action, dtype=np.float64)
        if a.shape != (1,) or not np.all(np.isfinite(a)) or np.any(np.abs(a)>1):
            raise ValueError("action must be a finite shape-(1,) value in [-1, 1]")
        command = float(a[0])
        s = self.sim
        v = s.vehicle
        before = s.road.project(v.state.x, v.state.y)
        rejected_before, brake_before = v.rejected_steps, v.brake_steps
        old_action = self.previous_action
        self.adapter.command = command
        s.step()
        after = s.road.project(v.state.x, v.state.y)

        # No hypothetical progress when a guard rejects a movement.
        # Penalize attempts so an RL policy cannot benefit from outsourcing
        # its steering to the independent guard's braking fallback.
        lateral = after.distance / (s.road.lane_width / 2)
        terms = {
            "progress": 4.0 * (after.station - before.station),
            "time": -0.01,
            "tracking": -0.12 * lateral**2,
            "steering_change": -0.025 * (command - old_action)**2,
            "guard_rejection": -1.0 * (v.rejected_steps - rejected_before),
            "guard_braking": -0.2 * (v.brake_steps - brake_before),
            "terminal": 0.0,
        }
        if s.status == "reached_and_stopped":
            terms["terminal"] = 12.0
        elif s.status in ("guard_stop", "lane_departure", "goal_miss"):
            terms["terminal"] = -12.0
        elif s.status == "timeout":
            terms["terminal"] = -3.0
        terminated = s.status not in ("ready", "running", "timeout")
        truncated = s.status == "timeout"
        self.done = terminated or truncated
        self.previous_action = command
        reward = float(sum(terms.values()))
        self.episode_return += reward
        return self.observation(), reward, terminated, truncated, self.info(terms)

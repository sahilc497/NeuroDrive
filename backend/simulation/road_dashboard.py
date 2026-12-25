"""Adapter between the guarded lane simulator and the existing REST API."""
import math
from statistics import mean
from types import SimpleNamespace

from backend.simulation.geometry import VehicleGeometry
from backend.simulation.vehicle import BicycleVehicle
from backend.simulation.road import make_road
from backend.simulation.lane_controller import lookahead_error
from backend.simulation.lane_guard import GuardedLaneFollower, LaneBodyGuard
from backend.simulation.lane_benchmark import (
    BenchmarkFollower, ProportionalSteering, benchmark_cases,
)


BASIC_ROADS = {"road_straight": "straight", "road_curve": "curve",
               "road_s_curve": "s_curve"}
BENCHMARK_ROADS = {"road_" + case.name: case for case in benchmark_cases()}
ROAD_SCENARIOS = frozenset(BASIC_ROADS) | frozenset(BENCHMARK_ROADS)


class RoadDashboardSimulation:
    """Expose the same reset/step/status/state interface as the open world."""
    def __init__(self, brain, scenario, controller="flybrain",
                 lane_width=1.2, initial_offset=0.0, *,
                 vehicle=None, geometry=None):
        if controller not in ("flybrain", "proportional"):
            raise ValueError("unknown controller")
        if scenario not in ROAD_SCENARIOS:
            raise ValueError("unknown road scenario")

        self.controller = controller
        self.scenario = scenario
        case = BENCHMARK_ROADS.get(scenario)
        if case is not None:
            self.road = case.road
            self.initial_offset = case.initial_offset
            heading_offset = case.heading_offset
        else:
            self.road = make_road(BASIC_ROADS[scenario], lane_width)
            self.initial_offset = float(initial_offset)
            heading_offset = 0.0

        vehicle = vehicle if vehicle is not None else BicycleVehicle()
        geometry = geometry if geometry is not None else VehicleGeometry()

        # Validate the initial footprint before any shared brain reset.
        guard = LaneBodyGuard(self.road, geometry)
        start = self.road.sample(0.20)
        theta = math.radians(start.heading)
        x = start.x - math.sin(theta) * self.initial_offset
        y = start.y + math.cos(theta) * self.initial_offset
        for heading in (start.heading, start.heading + heading_offset):
            initial_pose = SimpleNamespace(x=x, y=y, heading=heading)
            if guard.pose_clearance(initial_pose) <= 0:
                raise ValueError("Initial vehicle footprint is too close to a lane boundary. "
                                 "Increase lane width or reduce initial offset.")
        adapter = brain if controller == "flybrain" else ProportionalSteering()
        if case is not None:
            self.lane = BenchmarkFollower(case, adapter, vehicle, geometry)
        else:
            self.lane = GuardedLaneFollower(self.road, adapter, vehicle,
                                            geometry, initial_offset=self.initial_offset)
        self.left, self.right = self.road.boundaries()

    @property
    def status(self):
        return self.lane.status

    @status.setter
    def status(self, value):
        self.lane.status = value

    def reset(self):
        self.lane.reset()
        return self.state()

    def step(self):
        self.lane.step()
        return self.state()

    def state(self):
        lane = self.lane
        vehicle = lane.vehicle
        pose = vehicle.state
        history = lane.history
        last = history[-1]
        _, target, _ = lookahead_error(self.road, pose, lane.lookahead)
        acceleration = 0.0
        if len(history) > 1 and last["time"] > history[-2]["time"]:
            acceleration = ((last["speed"] - history[-2]["speed"])
                            / (last["time"] - history[-2]["time"]))
        errors = [row["centerline_distance"] for row in history]
        neural = lane.neural if self.controller == "flybrain" else None
        return {
            "x": pose.x, "y": pose.y, "heading": pose.heading,
            "speed": pose.speed, "steering_deg": pose.steering_deg,
            "acceleration": acceleration,
            "goal": (lane.goal.x, lane.goal.y),
            "start": (history[0]["x"], history[0]["y"]),
            "trajectory": [(p["x"], p["y"]) for p in history],
            "distance": math.hypot(lane.goal.x - pose.x, lane.goal.y - pose.y),
            "steps": lane.steps, "accepted_steps": vehicle.accepted_steps,
            "simulation_time": last["time"],
            "status": lane.status,
            "controller": self.controller,
            "lane_width": self.road.lane_width,
            "initial_offset": self.initial_offset,
            "initial_heading_offset": getattr(lane, "heading_offset", 0.0),
            "cruise_speed": lane.cruise_speed,
            "station": last["station"], "goal_station": lane.goal_station,
            "lateral_offset": last["lateral_offset"],
            "centerline_error": last["centerline_distance"],
            "rmse_centerline_error": math.sqrt(mean(e * e for e in errors)),
            "body_clearance_lower_bound": vehicle.last_clearance,
            "min_body_clearance_lower_bound": vehicle.min_clearance,
            "brake_steps": vehicle.brake_steps,
            "guard_rejected_steps": vehicle.rejected_steps,
            "steering_command": last["neural_steering"],
            "steering_call_ms": lane.brain_ms[-1] if lane.brain_ms else None,
            "neural": neural,
            "road_centerline": self.road.points,
            "road_left": self.left,
            "road_right": self.right,
            "lookahead_target": (target.x, target.y),
            "vehicle_footprint": vehicle.guard.corners(pose),
            "obstacles": [], "sensor_angles": [], "sensors": [],
        }

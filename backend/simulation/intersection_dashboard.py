"""Expose the validated signal and cross-traffic scenarios to the dashboard.

This is only an adapter: it does not change the tested steering, vehicle,
admission policy or collision checks.
"""
from backend.simulation.geometry import VehicleGeometry
from backend.simulation.vehicle import BicycleVehicle
from backend.simulation.lane_benchmark import ProportionalSteering
from backend.simulation.road_dashboard import RoadDashboardSimulation
from backend.simulation.signal_world import SignalCycle, SignalLaneFollower
from backend.simulation.traffic_world import TrafficLaneFollower, traffic_cases


SIGNAL_PRESETS = {
    "road_signal_red_wait": 0,
    "road_signal_green_pass": 50,
    "road_signal_late_green": 105,
}
TRAFFIC_PRESETS = {
    "road_traffic_" + name: (cycle, agents)
    for name, cycle, agents in traffic_cases()
}
INTERSECTION_SCENARIOS = frozenset(SIGNAL_PRESETS) | frozenset(TRAFFIC_PRESETS)


class IntersectionDashboardSimulation(RoadDashboardSimulation):
    """Fixed benchmark conditions; inherited step, stop and reset interface."""
    def __init__(self, brain, scenario, controller="flybrain", *,
                 vehicle=None, geometry=None):
        if scenario not in INTERSECTION_SCENARIOS:
            raise ValueError("unknown intersection scenario")
        if controller not in ("flybrain", "proportional"):
            raise ValueError("unknown controller")
        self.controller = controller
        self.scenario = scenario
        self.initial_offset = 0.18
        vehicle = vehicle if vehicle is not None else BicycleVehicle()
        geometry = geometry if geometry is not None else VehicleGeometry()
        adapter = brain if controller == "flybrain" else ProportionalSteering()
        if scenario in TRAFFIC_PRESETS:
            cycle, agents = TRAFFIC_PRESETS[scenario]
            self.lane = TrafficLaneFollower(adapter, vehicle, geometry, cycle,
                                            agents, initial_offset=self.initial_offset)
        else:
            self.lane = SignalLaneFollower(adapter, vehicle, geometry,
                                           SignalCycle(offset=SIGNAL_PRESETS[scenario]),
                                           initial_offset=self.initial_offset)
        self.road = self.lane.road
        self.left, self.right = self.road.boundaries()

    def state(self):
        result = super().state()
        v = self.lane.vehicle
        dt = self.lane.dt
        step = v.accepted_steps
        phase, remaining = v.cycle.phase(step)
        has_traffic = self.scenario in TRAFFIC_PRESETS
        forecast_blocked = has_traffic and v.cycle.blocks_entry(step)
        signal = v.cycle.signal if has_traffic else v.cycle
        signal_allows = signal.permits_entry(step)
        if v.exited:
            admission = "cleared"
        elif v.entered:
            admission = "crossing"
        elif not signal_allows:
            admission = "wait_signal"
        elif forecast_blocked:
            admission = "wait_traffic"
        else:
            admission = "permitted"

        # Current phase and forecast refer to the *next* accepted tick.
        # Last executed phase and holding flag describe the previous tick.
        result.update({
            "intersection": True,
            "signal_phase": phase,
            "signal_remaining_seconds": remaining * dt,
            "executed_signal_phase": v.last_phase if step else None,
            "intersection_admission": admission,
            "entry_allowed": not v.entered and v.cycle.permits_entry(step),
            "intersection_entered": v.entered,
            "intersection_exited": v.exited,
            "entry_phase": v.entry_phase,
            "entry_time_seconds": v.entry_step * dt if v.entry_step is not None else None,
            "exit_time_seconds": v.exit_step * dt if v.exit_step is not None else None,
            "stop_line": v.stop_line,
            "exit_line": v.exit_line,
            "front_stop_line_gap": v.stop_line - v._front_x(v.state),
            "total_intersection_wait_seconds": v.wait_steps * dt,
            "signal_guard_rejections": v.signal_rejections,
            "prohibited_entries": v.prohibited_entries,
            "min_hold_stop_line_clearance": v.min_hold_clearance,
            "has_cross_traffic": has_traffic,
            "traffic_forecast_blocked": forecast_blocked,
            "traffic_forecast_seconds": v.cycle.forecast_steps * dt if has_traffic else None,
            "traffic_agents": v.agent_states() if has_traffic else [],
            "traffic_tracks": [
                {"name": a.name, "start": (a.x, a.start_y), "end": (a.x, a.end_y)}
                for a in v.agents
            ] if has_traffic else [],
            "traffic_only_wait_seconds": v.traffic_wait_steps * dt if has_traffic else None,
            "traffic_clearance_lower_bound": v.last_traffic_clearance if has_traffic else None,
            "min_traffic_clearance_lower_bound": v.min_traffic_clearance if has_traffic else None,
            "traffic_guard_rejections": v.traffic_rejections if has_traffic else None,
        })
        return result

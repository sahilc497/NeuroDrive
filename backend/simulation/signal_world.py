"""Signalized intersection prototype for the simulation only.

FlyBrain remains the steering adapter. A conventional longitudinal
policy handles a known deterministic traffic signal. The intersection
has no independently moving traffic agents in this first experiment.
"""
from dataclasses import dataclass
import math

from backend.simulation.road import Road
from backend.simulation.lane_controller import NeuralLaneFollower, clamp
from backend.simulation.lane_guard import (
    LaneBodyGuard, GuardedVehicle, GuardedLaneFollower,
)


@dataclass(frozen=True)
class SignalCycle:
    red_steps: int = 50
    green_steps: int = 80
    amber_steps: int = 6
    offset: int = 0
    entry_window_steps: int = 24

    def __post_init__(self):
        if min(self.red_steps, self.green_steps, self.amber_steps) <= 0:
            raise ValueError("signal phases must have positive durations")
        if not 0 < self.entry_window_steps < self.green_steps:
            raise ValueError("entry window must fit inside the green phase")

    def phase(self, step):
        t = (step + self.offset) % (self.red_steps + self.green_steps
                                    + self.amber_steps)
        if t < self.red_steps:
            return "red", self.red_steps - t
        t -= self.red_steps
        if t < self.green_steps:
            return "green", self.green_steps - t
        t -= self.green_steps
        return "amber", self.amber_steps - t

    def permits_entry(self, step):
        phase, remaining = self.phase(step)
        return phase == "green" and remaining >= self.entry_window_steps


class SignalGuardedVehicle(GuardedVehicle):
    """Apply signal admission and conservative stop-line checks on top
    of the existing full-body lane guard.

    The road is an eastbound straight line; stop/exit lines are x values.
    Time advances in accepted simulation ticks, including zero-speed
    waiting ticks. A rejection is a simulator halt, not a physical stop.
    """
    def __init__(self, vehicle, guard, cycle, stop_line=4.2, exit_line=5.6):
        self.cycle = cycle
        self.stop_line = float(stop_line)
        self.exit_line = float(exit_line)
        if not 0 < self.stop_line < self.exit_line < guard.road.length:
            raise ValueError("invalid intersection coordinates")
        super().__init__(vehicle, guard)
        self._reset_signal()

    def _reset_signal(self):
        self.entered = False
        self.exited = False
        self.entry_phase = None
        self.entry_step = None
        self.exit_step = None
        self.wait_steps = 0
        self.hold_steps = 0
        self.signal_rejections = 0
        self.prohibited_entries = 0
        self.min_hold_clearance = None
        self.last_phase = self.cycle.phase(0)[0]
        self.entry_allowed = self.cycle.permits_entry(0)
        self.holding = not self.entry_allowed

    def reset(self, **kwargs):
        state = super().reset(**kwargs)
        self._reset_signal()
        if self._front_x(state) >= self.stop_line:
            raise ValueError("initial vehicle must be before the stop line")
        return state

    def _front_x(self, state):
        return max(x for x, _ in self.guard.corners(state))

    def _rear_x(self, state):
        return min(x for x, _ in self.guard.corners(state))

    def _stop_line_bound(self, before, after, dt):
        # A fixed body point's speed is bounded by v*(1+R*curvature).
        # Endpoint maximum plus half the travel bounds x throughout the
        # constant-steering, monotone-speed integration interval.
        curvature = abs(math.tan(math.radians(after.steering_deg))
                        / self.guard.wheelbase)
        movement = 0.5 * dt * max(before.speed, after.speed) * (
            1 + self.guard.body_radius * curvature)
        return self.stop_line - max(self._front_x(before),
                                    self._front_x(after)) - movement

    def _trial(self, steering, throttle, dt):
        candidate, clearance = super()._trial(steering, throttle, dt)
        if candidate is not None and self.holding:
            bound = self._stop_line_bound(self.state, candidate.state, dt)
            if not math.isfinite(bound) or bound <= 1e-9:
                self.signal_rejections += 1
                return None, None
        return candidate, clearance

    def step(self, steering, throttle, dt=0.3):
        if self.guard_stop:
            return self.state

        self.last_phase = self.cycle.phase(self.accepted_steps)[0]
        self.entry_allowed = self.entered or self.cycle.permits_entry(self.accepted_steps)
        self.holding = not self.entry_allowed

        if self.holding:
            # Gradually approach a conservative stop position. The
            # independent movement check still rejects uncertified motion.
            front_gap = self.stop_line - self._front_x(self.state)
            remaining = front_gap - 0.12
            desired_speed = 0.0 if remaining <= 0.045 else min(0.36, remaining)
            error = desired_speed - self.state.speed
            rate = self.config.acceleration if error >= 0 else self.config.braking
            signal_throttle = clamp(error / (rate * dt), -1.0, 1.0)
            throttle = min(throttle, signal_throttle)

        before = self.state
        steps_before = self.accepted_steps
        state = super().step(steering, throttle, dt)

        # No time or state change for an unaccepted simulated movement.
        if self.accepted_steps == steps_before:
            return state

        if self.holding:
            self.hold_steps += 1
            bound = self._stop_line_bound(before, state, dt)
            self.min_hold_clearance = (bound if self.min_hold_clearance is None
                                       else min(self.min_hold_clearance, bound))
            if state.speed < 1e-6 and self.stop_line - self._front_x(state) <= 0.25:
                self.wait_steps += 1

        if not self.entered and self._front_x(state) >= self.stop_line:
            self.entered = True
            self.entry_phase = self.last_phase
            self.entry_step = self.accepted_steps
            if not self.entry_allowed or self.last_phase != "green":
                self.prohibited_entries += 1

        # Once admitted, the modeled vehicle clears the intersection
        # rather than attempting to stop inside it on a phase change.
        if self.entered and not self.exited and self._rear_x(state) >= self.exit_line:
            self.exited = True
            self.exit_step = self.accepted_steps
        return state


class SignalLaneFollower(GuardedLaneFollower):
    def __init__(self, brain, vehicle, geometry, cycle, initial_offset=0.18):
        road = Road([(0.0, 0.0), (10.0, 0.0)], lane_width=1.2)
        guard = LaneBodyGuard(road, geometry)
        signal_vehicle = SignalGuardedVehicle(vehicle, guard, cycle)
        NeuralLaneFollower.__init__(self, road, brain, signal_vehicle,
                                    initial_offset=initial_offset)
        self.max_steps = 300

    def _record(self, heading_error, neural_steering):
        super()._record(heading_error, neural_steering)
        row = self.history[-1]
        v = self.vehicle
        phase, remaining = v.cycle.phase(v.accepted_steps)
        row.update({
            "signal_phase": phase,
            "executed_signal_phase": v.last_phase,
            "phase_remaining_steps": remaining,
            "front_stop_line_gap": v.stop_line - v._front_x(v.state),
            "signal_holding": int(v.holding),
            "signal_wait_steps": v.wait_steps,
            "intersection_entered": int(v.entered),
            "intersection_exited": int(v.exited),
        })

    def metrics(self):
        result = super().metrics()
        v = self.vehicle
        result.update({
            "entry_phase": v.entry_phase or "",
            "entry_time_seconds": round(v.entry_step * self.dt, 3)
            if v.entry_step is not None else None,
            "exit_time_seconds": round(v.exit_step * self.dt, 3)
            if v.exit_step is not None else None,
            "intersection_exited": int(v.exited),
            "signal_wait_steps": v.wait_steps,
            "signal_wait_seconds": round(v.wait_steps * self.dt, 3),
            "signal_hold_steps": v.hold_steps,
            "signal_guard_rejections": v.signal_rejections,
            "prohibited_entries": v.prohibited_entries,
            "min_hold_stop_line_clearance": round(v.min_hold_clearance, 5)
            if v.min_hold_clearance is not None else None,
        })
        return result

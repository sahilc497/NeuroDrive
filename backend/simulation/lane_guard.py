"""Conservative full-body lane guard for the known-road bicycle simulation.

Defines the finite lane as the distance tube of the piecewise-linear
centerline intersected with its two end-cap half planes. Applies to the
three generated non-self-intersecting road types. This is a simulation
movement check, not a physical vehicle safety system.
"""
from copy import copy, deepcopy
import math

from backend.simulation.lane_controller import NeuralLaneFollower


class LaneBodyGuard:
    def __init__(self, road, geometry):
        self.road = road
        self.wheelbase = geometry.wheelbase
        self.rear = geometry.rear_overhang
        self.front = geometry.wheelbase + geometry.front_overhang
        self.width = geometry.width
        dimensions = (self.wheelbase, self.rear, self.front, self.width)
        if (not all(math.isfinite(v) for v in dimensions)
                or self.wheelbase <= 0 or self.rear < 0
                or self.front < self.wheelbase or self.width <= 0):
            raise ValueError("invalid vehicle geometry")
        self.body_radius = math.hypot(max(self.rear, self.front), self.width / 2)
        # Grid includes all four rectangle corners. Each body point is
        # within coverage_radius of a sample. Distance to a closed set
        # is 1-Lipschitz: subtract this radius to bound the entire body.
        nx, ny = 4, 2
        dx = (self.front + self.rear) / nx
        dy = self.width / ny
        self.coverage_radius = 0.5 * math.hypot(dx, dy)
        self.local_samples = tuple(
            (-self.rear + i * dx, -self.width / 2 + j * dy)
            for i in range(nx + 1) for j in range(ny + 1)
        )
        start, end = road.sample(0), road.sample(road.length)
        a, b = math.radians(start.heading), math.radians(end.heading)
        self.start_cap = (start.x, start.y, math.cos(a), math.sin(a))
        self.end_cap = (end.x, end.y, math.cos(b), math.sin(b))

    @staticmethod
    def _transform(x, y, heading, lx, ly):
        theta = math.radians(heading)
        c, s = math.cos(theta), math.sin(theta)
        return x + c * lx - s * ly, y + s * lx + c * ly

    def corners(self, state):
        half = self.width / 2
        return [
            self._transform(state.x, state.y, state.heading, lx, ly)
            for lx, ly in ((-self.rear, -half), (self.front, -half),
                           (self.front, half), (-self.rear, half))
        ]

    def pose_clearance(self, state):
        """Conservative lower bound, positive certifies modeled containment.

        Tube clearance uses the grid coverage radius. End-cap clearance
        is exact for the rectangle, since a linear function attains
        its minimum at a corner.
        """
        theta = math.radians(state.heading)
        c, s = math.cos(theta), math.sin(theta)
        ax, ay, au, av = self.start_cap
        bx, by, bu, bv = self.end_cap
        max_distance = 0.0
        cap = math.inf
        for lx, ly in self.local_samples:
            x = state.x + c * lx - s * ly
            y = state.y + s * lx + c * ly
            max_distance = max(max_distance, self.road.project(x, y).distance)
            cap = min(cap, (x - ax) * au + (y - ay) * av,
                      (bx - x) * bu + (by - y) * bv)
        return min(self.road.lane_width / 2 - max_distance
                   - self.coverage_radius, cap)

    def swept_clearance(self, before, after, dt, *, before_bound=None,
                        after_bound=None):
        """Bound continuous motion over a single constant-steer bicycle step.

        Assumes the existing bicycle model's bounded, monotone speed and
        constant wheel angle during the substep. A fixed point on the
        rigid body moves at no more than v_max*(1+R*abs(curvature)).
        At any time it is within half the substep's maximum travel of
        at least one endpoint. The road clearance functions are
        1-Lipschitz, so subtract that travel from the endpoint bounds.
        """
        a = self.pose_clearance(before) if before_bound is None else before_bound
        b = self.pose_clearance(after) if after_bound is None else after_bound
        curvature = abs(math.tan(math.radians(after.steering_deg)) / self.wheelbase)
        movement = 0.5 * dt * max(before.speed, after.speed) * (
            1 + self.body_radius * curvature)
        return min(a, b) - movement


class GuardedVehicle:
    """Bicycle API wrapper; candidate substeps are committed atomically."""
    def __init__(self, vehicle, guard, substeps=6):
        if not isinstance(substeps, int) or substeps < 1:
            raise ValueError("substeps must be a positive integer")
        if not math.isclose(vehicle.config.wheelbase, guard.wheelbase):
            raise ValueError("vehicle wheelbase does not match lane geometry")
        self.inner = vehicle
        self.guard = guard
        self.substeps = substeps
        self.brake_steps = self.rejected_steps = self.accepted_steps = 0
        self.guard_stop = False
        self.min_clearance = None
        self.last_clearance = None

    @property
    def state(self):
        return self.inner.state

    @property
    def config(self):
        return self.inner.config

    def reset(self, **kwargs):
        self.inner.reset(**kwargs)
        self.brake_steps = self.rejected_steps = self.accepted_steps = 0
        self.guard_stop = False
        self.last_clearance = self.guard.pose_clearance(self.state)
        if self.last_clearance <= 0:
            raise ValueError("initial vehicle body lacks certified lane clearance")
        self.min_clearance = self.last_clearance
        return self.state

    def _trial(self, steering, throttle, dt):
        candidate = deepcopy(self.inner)
        interval = dt / self.substeps
        before_bound = self.guard.pose_clearance(candidate.state)
        minimum = before_bound
        for _ in range(self.substeps):
            before = copy(candidate.state)
            after = candidate.step(steering=steering, throttle=throttle, dt=interval)
            after_bound = self.guard.pose_clearance(after)
            bound = self.guard.swept_clearance(before, after, interval,
                                               before_bound=before_bound,
                                               after_bound=after_bound)
            if not math.isfinite(bound) or bound <= 1e-9:
                return None, None
            minimum = min(minimum, bound)
            before_bound = after_bound
        return candidate, minimum

    def step(self, steering, throttle, dt=0.3):
        if self.guard_stop:
            return self.state
        candidate, bound = self._trial(steering, throttle, dt)
        if candidate is None:
            self.rejected_steps += 1
            # Brake with the neural wheel command; don't claim a stop
            # if even the braking motion cannot be certified.
            candidate, bound = self._trial(steering, -1.0, dt)
            if candidate is None:
                self.guard_stop = True
                return self.state
            self.brake_steps += 1
        self.inner = candidate
        self.accepted_steps += 1
        self.last_clearance = bound
        self.min_clearance = min(self.min_clearance, bound)
        return self.state


class GuardedLaneFollower(NeuralLaneFollower):
    def __init__(self, road, brain, vehicle, geometry, *, initial_offset=0.0):
        guard = LaneBodyGuard(road, geometry)
        super().__init__(road, brain, GuardedVehicle(vehicle, guard),
                         initial_offset=initial_offset)

    def _record(self, heading_error, neural_steering):
        super()._record(heading_error, neural_steering)
        row = self.history[-1]
        row["time"] = self.vehicle.accepted_steps * self.dt
        row["body_clearance_lower_bound"] = self.vehicle.last_clearance
        row["guard_brake_steps"] = self.vehicle.brake_steps
        row["guard_rejected_steps"] = self.vehicle.rejected_steps

    def step(self):
        state = super().step()
        if self.vehicle.guard_stop:
            self.status = "guard_stop"
        return state

    def metrics(self):
        result = super().metrics()
        result.update({
            "accepted_steps": self.vehicle.accepted_steps,
            "simulated_time": round(self.vehicle.accepted_steps * self.dt, 2),
            "body_clearance_lower_bound": round(self.vehicle.min_clearance, 5),
            "guard_brake_steps": self.vehicle.brake_steps,
            "guard_rejected_steps": self.vehicle.rejected_steps,
            "guard_stop": int(self.vehicle.guard_stop),
        })
        return result

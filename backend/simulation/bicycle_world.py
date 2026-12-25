import math

from backend.simulation.planner import plan_route, point_segment
from backend.simulation.vehicle import BicycleVehicle
from backend.simulation.geometry import VehicleGeometry


def wrap(angle):
    return (angle + 180) % 360 - 180


class BicycleNavigation:

    def __init__(
        self, brain, obstacles=(), goal=(4.0, 4.0),
        moving_obstacles=()
    ):

        self.brain = brain
        self.obstacles = list(obstacles)
        self.moving_obstacles = list(moving_obstacles)
        self.goal = goal

        self.vehicle = BicycleVehicle()
        self.dt = 0.3
        self.geometry = VehicleGeometry(
            wheelbase=self.vehicle.config.wheelbase
        )
        self.radius = self.geometry.bounding_radius

        self.reset()

    def reset(self):

        self.brain.reset()
        self.vehicle.reset()

        self.steps = 0
        self.status = "ready"
        self.neural = None

        self.trajectory = [(0.0, 0.0)]
        self.progress = 0.0

        self.min_clearance_bound = float("inf")
        self.brake_steps = 0

        self.route = []
        self.planning_margin = None

        margins = (
            (0.35, 0.30, 0.25, 0.20)
            if self.moving_obstacles
            else (0.35,)
        )

        for margin in margins:

            self.route = plan_route(
                (0.0, 0.0),
                self.goal,
                self.obstacles,
                self.moving_obstacles,
                self.radius,
                margin=margin
            )

            if self.route:

                self.planning_margin = margin

                break

        self.route_lengths = [0.0]

        for a, b in zip(self.route, self.route[1:]):

            self.route_lengths.append(
                self.route_lengths[-1] + math.dist(a, b)
            )

        return self.state()

    def moving_positions(self, step=None):

        if step is None:
            step = self.steps

        positions = []

        for x1, y1, x2, y2, radius, period, phase in self.moving_obstacles:

            u = ((step + phase) % period) / period
            u = 1.0 - abs(2.0 * u - 1.0)

            positions.append((
                x1 + (x2 - x1) * u,
                y1 + (y2 - y1) * u,
                radius
            ))

        return positions

    def distance(self):

        s = self.vehicle.state

        return math.dist(
            (s.x, s.y),
            self.goal
        )

    def lookahead(self):

        s = self.vehicle.state

        p = (s.x, s.y)
        best = (float("inf"), self.progress)

        for i, (a, b) in enumerate(
            zip(self.route, self.route[1:])
        ):

            dx = b[0] - a[0]
            dy = b[1] - a[1]

            length = math.hypot(dx, dy)

            if not length:
                continue

            u = (
                (p[0] - a[0]) * dx
                + (p[1] - a[1]) * dy
            ) / (length * length)

            u = max(0.0, min(1.0, u))

            closest = (
                a[0] + u * dx,
                a[1] + u * dy
            )

            progress = self.route_lengths[i] + u * length

            if progress < self.progress - 0.25:
                continue

            best = min(
                best,
                (math.dist(p, closest), progress)
            )

        self.progress = max(
            self.progress, best[1]
        )

        ahead = min(
            self.route_lengths[-1],
            self.progress + 0.60
        )

        for i, (a, b) in enumerate(
            zip(self.route, self.route[1:])
        ):

            length = (
                self.route_lengths[i + 1]
                - self.route_lengths[i]
            )

            if length and ahead <= self.route_lengths[i + 1] + 1e-9:

                u = (
                    ahead - self.route_lengths[i]
                ) / length

                u = max(0.0, min(1.0, u))

                return (
                    a[0] + u * (b[0] - a[0]),
                    a[1] + u * (b[1] - a[1])
                )

        return self.goal

    def trial(self, steering, throttle):

        s = self.vehicle.state

        candidate = BicycleVehicle(
            self.vehicle.config
        )

        candidate.reset(
            s.x, s.y, s.heading, s.speed
        )

        minimum = float("inf")

        sub_dt = self.dt / 6

        moving_start = self.moving_positions(self.steps)
        moving_end = self.moving_positions(self.steps + 1)

        for i in range(6):

            before = candidate.state

            after = candidate.step(
                steering, throttle, sub_dt
            )

            for ox, oy, radius in self.obstacles:

                clearance = self.geometry.swept_circle_clearance(
                    before,
                    after,
                    sub_dt,
                    ox,
                    oy,
                    radius
                )

                minimum = min(minimum, clearance)

                if clearance <= 0:
                    return None

            for (ox, oy, radius), (nx, ny, _) in zip(
                moving_start, moving_end
            ):

                u0 = i / 6
                u1 = (i + 1) / 6

                ax = ox + (nx - ox) * u0
                ay = oy + (ny - oy) * u0

                bx = ox + (nx - ox) * u1
                by = oy + (ny - oy) * u1

                clearance = self.geometry.swept_circle_clearance(
                    before, after, sub_dt,
                    ax, ay, radius, bx, by
                )

                minimum = min(minimum, clearance)

                if clearance <= 0:
                    return None

        return candidate.state, minimum

    def step(self):

        if self.status not in ("ready", "running"):
            return self.state()

        if not self.route:
            self.status = "blocked"
            return self.state()

        self.status = "running"

        s = self.vehicle.state

        distance = self.distance()

        if distance < 0.25 and s.speed < 1e-6:
            self.status = "reached"
            return self.state()

        target = self.lookahead()

        error = wrap(
            math.degrees(
                math.atan2(
                    target[1] - s.y,
                    target[0] - s.x
                )
            ) - s.heading
        )

        self.neural = self.brain.steer(error)

        steering = max(
            -1.0,
            min(1.0, self.neural["steering"])
        )

        desired_speed = 0.40

        if abs(error) > 35:
            desired_speed = 0.28

        desired_speed = min(
            desired_speed,
            max(0.0, 0.65 * (distance - 0.10))
        )

        if distance < 0.20:
            desired_speed = 0.0

        speed_error = desired_speed - s.speed

        c = self.vehicle.config

        rate = (
            c.acceleration if speed_error >= 0
            else c.braking
        )

        throttle = max(
            -1.0,
            min(1.0, speed_error / (rate * self.dt))
        )

        proposal = self.trial(steering, throttle)

        if proposal is None:

            proposal = self.trial(steering, -1.0)

            self.brake_steps += 1

        if proposal is None:

            # Freeze the simulated episode without
            # accepting the proposed unsafe movement.
            self.status = "safety_stop"

            return self.state()

        candidate, clearance = proposal

        self.vehicle.state = candidate

        self.min_clearance_bound = min(
            self.min_clearance_bound,
            clearance
        )

        self.trajectory.append(
            (candidate.x, candidate.y)
        )

        self.steps += 1

        if self.distance() < 0.25 and candidate.speed < 1e-6:
            self.status = "reached"

        elif self.steps >= 160:
            self.status = "timeout"

        return self.state()

    def sensors(self):
        s = self.vehicle.state
        readings = []

        for offset in [-90, -60, -30, 0, 30, 60, 90]:

            angle = math.radians(s.heading + offset)
            ux = math.cos(angle)
            uy = math.sin(angle)

            nearest = 2.5

            for ox, oy, radius in (
                self.obstacles + self.moving_positions()
            ):

                radius += self.radius + 0.15

                dx = ox - s.x
                dy = oy - s.y

                d2 = dx * dx + dy * dy

                if d2 <= radius * radius:
                    nearest = 0.0
                    break

                projection = dx * ux + dy * uy

                perpendicular = d2 - projection * projection

                if perpendicular <= radius * radius:

                    hit = projection - math.sqrt(
                        max(0.0, radius * radius - perpendicular)
                    )

                    if 0 <= hit < nearest:
                        nearest = hit

            readings.append(nearest)

        return readings

    def state(self):

        s = self.vehicle.state

        return {
            "x": s.x,
            "y": s.y,
            "heading": s.heading,
            "speed": s.speed,
            "steering_deg": s.steering_deg,
            "vehicle_length": self.geometry.length,
            "vehicle_width": self.geometry.width,
            "vehicle_footprint": self.geometry.corners(
                s.x, s.y, s.heading
            ),
            "distance": self.distance(),
            "status": self.status,
            "steps": self.steps,
            "simulation_time": round(self.steps * self.dt, 3),
            "trajectory": list(self.trajectory),
            "goal": self.goal,
            "obstacles": list(self.obstacles) + self.moving_positions(),
            "static_obstacles": list(self.obstacles),
            "moving_obstacles": self.moving_positions(),
            "sensor_angles": [-90, -60, -30, 0, 30, 60, 90],
            "sensors": self.sensors(),
            "planned_route": self.route,
            "planning_margin": self.planning_margin,
            "neural": self.neural,
            "brake_steps": self.brake_steps,
            "clearance_lower_bound": (
                self.min_clearance_bound
                if math.isfinite(self.min_clearance_bound)
                else None
            )
        }

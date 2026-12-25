import math
from backend.simulation.planner import plan_route


def wrap(angle):
    return (angle + 180) % 360 - 180


class Simulation:

    def __init__(self, brain):
        self.brain = brain
        self.obstacles = [(2.0, 2.0, 0.65)]
        self.moving_obstacles = []
        self.goal = (4.0, 4.0)
        self.angles = [-90, -60, -30, 0, 30, 60, 90]
        self.sensor_range = 2.5
        self.radius = 0.15
        self.dt = 0.3
        self.prediction_steps = 12
        self.dynamic_planner = "envelope"
        self.reset()

    def reset(self):
        self.brain.reset()
        self.x = 0.0
        self.y = 0.0
        self.heading = 0.0
        self.steps = 0
        self.speed = 0.0
        self.yield_steps = 0
        self.route = None
        self.route_index = 1
        self.status = "ready"
        self.trajectory = [(0.0, 0.0)]
        self.neural = None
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

    def current_obstacles(self):
        return list(self.obstacles) + self.moving_positions()

    def raycast(self, angle, obstacles=None):

        theta = math.radians(angle)
        ux, uy = math.cos(theta), math.sin(theta)

        nearest = self.sensor_range

        for ox, oy, radius in (
            self.current_obstacles() if obstacles is None else obstacles
        ):

            radius += self.radius + 0.15

            dx = ox - self.x
            dy = oy - self.y

            if dx * dx + dy * dy <= radius**2:
                return 0.0

            projection = dx * ux + dy * uy

            perpendicular = dx * dx + dy * dy - projection**2

            if perpendicular <= radius**2:

                hit = projection - math.sqrt(
                    max(0, radius**2 - perpendicular)
                )

                if 0 <= hit < nearest:
                    nearest = hit

        return nearest

    def sensors(self):
        return [
            self.raycast(self.heading + a)
            for a in self.angles
        ]

    def safe_movement(self, nx, ny):

        vx, vy = nx - self.x, ny - self.y
        length = vx * vx + vy * vy

        for ox, oy, radius in self.obstacles:

            t = 0 if length == 0 else (
                (ox - self.x) * vx + (oy - self.y) * vy
            ) / length

            t = max(0, min(1, t))

            cx = self.x + t * vx
            cy = self.y + t * vy

            if math.hypot(cx - ox, cy - oy) <= radius + self.radius:
                return False

        # Relative swept-motion test for the moving circles.
        for (ox, oy, r), (nx_o, ny_o, _) in zip(
            self.moving_positions(), self.moving_positions(self.steps + 1)
        ):
            rx, ry = self.x - ox, self.y - oy
            dx = (nx - nx_o) - rx
            dy = (ny - ny_o) - ry
            length = dx * dx + dy * dy
            t = 0 if not length else -(rx * dx + ry * dy) / length
            t = max(0.0, min(1.0, t))
            if math.hypot(rx + t * dx, ry + t * dy) <= r + self.radius:
                return False
        return True

    def yield_step(self):
        self.speed = 0.0
        if not self.safe_movement(self.x, self.y):
            # Freeze this simulated episode before accepting an unsafe step.
            self.status = "safety_stop"
            return self.state()
        self.yield_steps += 1
        self.steps += 1
        self.trajectory.append((self.x, self.y))
        if self.steps >= 120:
            self.status = "timeout"
        return self.state()

    def distance(self):
        return math.hypot(
            self.goal[0] - self.x,
            self.goal[1] - self.y
        )

    def envelope_step(self):
        if self.route is None:
            self.route = plan_route(
                (self.x, self.y), self.goal, self.obstacles,
                self.moving_obstacles, self.radius
            )
        if not self.route:
            self.speed = 0.0
            self.status = "blocked"
            return self.state()

        while (self.route_index < len(self.route) - 1
               and math.dist((self.x, self.y), self.route[self.route_index]) < 0.12):
            self.route_index += 1

        target = self.route[self.route_index]
        remaining = math.dist((self.x, self.y), target)
        bearing = math.degrees(math.atan2(target[1] - self.y, target[0] - self.x))
        error = wrap(bearing - self.heading)
        self.neural = self.brain.steer(error)
        self.heading = (self.heading + self.neural["steering"] * 60 * self.dt) % 360

        residual = abs(wrap(bearing - self.heading))
        speed = min(0.65, remaining * 1.8)
        if residual > 15:
            speed = 0.0

        angle = math.radians(self.heading)
        nx = self.x + speed * math.cos(angle) * self.dt
        ny = self.y + speed * math.sin(angle) * self.dt
        if not self.safe_movement(nx, ny):
            return self.yield_step()

        self.speed = speed
        self.x, self.y = nx, ny
        self.steps += 1
        self.trajectory.append((nx, ny))
        if self.distance() < 0.25:
            self.status = "reached"
        elif self.steps >= 120:
            self.status = "timeout"
        return self.state()

    def step(self):

        if self.status not in ("ready", "running"):
            return self.state()

        if self.status == "ready":
            self.brain.reset()

        self.status = "running"

        distance = self.distance()

        if distance < 0.25:
            self.status = "reached"
            return self.state()

        if self.moving_obstacles and self.dynamic_planner == "envelope":
            return self.envelope_step()

        readings = self.sensors()
        if self.moving_obstacles:
            # Simulator-only lookahead using known obstacle trajectories.
            forecast = self.current_obstacles()
            for k in range(1, self.prediction_steps + 1):
                forecast += self.moving_positions(self.steps + k)
            readings = [
                min(d, self.raycast(self.heading + a, forecast))
                for a, d in zip(self.angles, readings)
            ]

        goal_bearing = math.degrees(
            math.atan2(
                self.goal[1] - self.y,
                self.goal[0] - self.x
            )
        )

        candidates = []

        for offset, clearance in zip(self.angles, readings):

            if clearance >= min(1.3, distance):

                bearing = self.heading + offset

                cost = abs(wrap(goal_bearing - bearing))
                cost += 20 * (1 - clearance / self.sensor_range)

                candidates.append((cost, bearing))

        if not candidates:
            self.speed = 0.0
            if self.moving_obstacles:
                self.neural = None
                return self.yield_step()
            self.status = "blocked"
            return self.state()

        _, desired_heading = min(candidates)

        error = wrap(desired_heading - self.heading)

        self.neural = self.brain.steer(error)

        steering = self.neural["steering"]

        self.heading = (
            self.heading + steering * 60 * self.dt
        ) % 360

        speed = min(0.65, distance)

        if abs(error) > 45:
            speed = 0.0

        if self.moving_obstacles:
            front = self.raycast(
                self.heading, self.current_obstacles()
                + self.moving_positions(self.steps + 1)
            )
            speed *= min(1.0, max(0.0, (front - 0.15) / 0.9))

        angle = math.radians(self.heading)

        nx = self.x + speed * math.cos(angle) * self.dt
        ny = self.y + speed * math.sin(angle) * self.dt

        if not self.safe_movement(nx, ny):
            self.speed = 0.0
            if self.moving_obstacles:
                return self.yield_step()
            self.status = "safety_stop"
            return self.state()

        self.speed = speed
        self.x, self.y = nx, ny
        self.steps += 1

        self.trajectory.append((self.x, self.y))

        if self.distance() < 0.25:
            self.status = "reached"
        elif self.steps >= 120:
            self.status = "timeout"

        return self.state()

    def state(self):
        return {
            "x": self.x,
            "y": self.y,
            "heading": self.heading,
            "goal": self.goal,
            "obstacles": self.current_obstacles(),
            "static_obstacles": self.obstacles,
            "moving_obstacles": self.moving_positions(),
            "simulation_time": round(self.steps * self.dt, 3),
            "speed": self.speed if self.status == "running" else 0.0,
            "yield_steps": self.yield_steps,
            "dynamic_planner": self.dynamic_planner,
            "planned_route": self.route or [],
            "sensor_angles": self.angles,
            "sensors": self.sensors(),
            "trajectory": self.trajectory,
            "distance": self.distance(),
            "steps": self.steps,
            "status": self.status,
            "neural": self.neural
        }
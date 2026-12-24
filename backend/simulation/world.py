import math


def wrap(angle):
    return (angle + 180) % 360 - 180


class Simulation:

    def __init__(self, brain):
        self.brain = brain
        self.obstacles = [(2.0, 2.0, 0.65)]
        self.goal = (4.0, 4.0)
        self.angles = [-90, -60, -30, 0, 30, 60, 90]
        self.sensor_range = 2.5
        self.radius = 0.15
        self.dt = 0.3
        self.reset()

    def reset(self):
        self.brain.reset()
        self.x = 0.0
        self.y = 0.0
        self.heading = 0.0
        self.steps = 0
        self.status = "ready"
        self.trajectory = [(0.0, 0.0)]
        self.neural = None
        return self.state()

    def raycast(self, angle):

        theta = math.radians(angle)
        ux, uy = math.cos(theta), math.sin(theta)

        nearest = self.sensor_range

        for ox, oy, radius in self.obstacles:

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

        return True

    def distance(self):
        return math.hypot(
            self.goal[0] - self.x,
            self.goal[1] - self.y
        )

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

        readings = self.sensors()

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

        angle = math.radians(self.heading)

        nx = self.x + speed * math.cos(angle) * self.dt
        ny = self.y + speed * math.sin(angle) * self.dt

        if not self.safe_movement(nx, ny):
            self.status = "safety_stop"
            return self.state()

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
            "obstacles": self.obstacles,
            "sensor_angles": self.angles,
            "sensors": self.sensors(),
            "trajectory": self.trajectory,
            "distance": self.distance(),
            "steps": self.steps,
            "status": self.status,
            "neural": self.neural
        }
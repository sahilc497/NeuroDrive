import math
from dataclasses import dataclass


@dataclass(frozen=True)
class VehicleGeometry:

    wheelbase: float = 0.30
    front_overhang: float = 0.06
    rear_overhang: float = 0.06
    width: float = 0.22

    @property
    def length(self):
        return (
            self.wheelbase
            + self.front_overhang
            + self.rear_overhang
        )

    @property
    def bounding_radius(self):

        return math.hypot(
            max(
                self.rear_overhang,
                self.wheelbase + self.front_overhang
            ),
            self.width / 2
        )

    def corners(self, x, y, heading):

        theta = math.radians(heading)

        front = self.wheelbase + self.front_overhang
        rear = -self.rear_overhang
        half_width = self.width / 2

        local = [
            (rear, -half_width),
            (front, -half_width),
            (front, half_width),
            (rear, half_width)
        ]

        return [
            (
                x + a * math.cos(theta) - b * math.sin(theta),
                y + a * math.sin(theta) + b * math.cos(theta)
            )
            for a, b in local
        ]

    def circle_clearance(
        self,
        x,
        y,
        heading,
        obstacle_x,
        obstacle_y,
        obstacle_radius
    ):

        theta = math.radians(heading)

        dx = obstacle_x - x
        dy = obstacle_y - y

        local_x = (
            dx * math.cos(theta)
            + dy * math.sin(theta)
        )

        local_y = (
            -dx * math.sin(theta)
            + dy * math.cos(theta)
        )

        front = self.wheelbase + self.front_overhang
        rear = -self.rear_overhang
        half_width = self.width / 2

        nearest_x = max(rear, min(front, local_x))
        nearest_y = max(
            -half_width,
            min(half_width, local_y)
        )

        distance = math.hypot(
            local_x - nearest_x,
            local_y - nearest_y
        )

        return distance - obstacle_radius


    def swept_circle_clearance(
        self, before, after, dt, ox, oy, radius,
        end_ox=None, end_oy=None
    ):
        # Assumes consecutive bicycle states under
        # constant steering and monotonic speed.

        curvature = abs(
            math.tan(math.radians(after.steering_deg))
            / self.wheelbase
        )

        vmax = max(before.speed, after.speed)

        motion_bound = (
            0.5 * dt * vmax
            * (1.0 + self.bounding_radius * curvature)
        )

        if end_ox is None:
            end_ox = ox

        if end_oy is None:
            end_oy = oy

        motion_bound += 0.5 * math.hypot(
            end_ox - ox,
            end_oy - oy
        )

        start_clearance = self.circle_clearance(
            before.x, before.y, before.heading,
            ox, oy, radius
        )

        end_clearance = self.circle_clearance(
            after.x, after.y, after.heading,
            end_ox, end_oy, radius
        )

        return min(
            start_clearance,
            end_clearance
        ) - motion_bound

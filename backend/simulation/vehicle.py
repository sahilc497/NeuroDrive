import math
from dataclasses import dataclass


@dataclass(frozen=True)
class VehicleConfig:
    wheelbase: float = 0.30
    max_speed: float = 0.65
    max_steering_deg: float = 35.0
    acceleration: float = 0.45
    braking: float = 0.80

    def __post_init__(self):
        for value in (
            self.wheelbase,
            self.max_speed,
            self.acceleration,
            self.braking
        ):
            if not math.isfinite(value) or value <= 0:
                raise ValueError("Invalid vehicle parameters")

        if not 0 < self.max_steering_deg < 90:
            raise ValueError("Invalid steering angle")


@dataclass
class VehicleState:
    x: float = 0.0
    y: float = 0.0
    heading: float = 0.0
    speed: float = 0.0
    steering_deg: float = 0.0


class BicycleVehicle:

    def __init__(self, config=None):
        self.config = config or VehicleConfig()
        self.reset()

    def reset(self, x=0.0, y=0.0, heading=0.0, speed=0.0):

        if not all(math.isfinite(v) for v in (
            x, y, heading, speed
        )):
            raise ValueError("State must be finite")

        if not 0 <= speed <= self.config.max_speed:
            raise ValueError("Invalid initial speed")

        self.state = VehicleState(
            x, y, heading % 360, speed
        )

        return self.state

    def step(self, steering, throttle, dt=0.3):

        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("Invalid time step")

        if not -1 <= steering <= 1:
            raise ValueError("Invalid steering command")

        if not -1 <= throttle <= 1:
            raise ValueError("Invalid throttle command")

        c = self.config
        s = self.state

        v0 = s.speed

        acceleration = throttle * (
            c.acceleration if throttle >= 0
            else c.braking
        )

        v1 = max(
            0.0,
            min(c.max_speed, v0 + acceleration * dt)
        )

        active_time = (
            dt if acceleration == 0 else
            min(dt, abs((v1 - v0) / acceleration))
        )

        distance = (
            (v0 + v1) * 0.5 * active_time
            + v1 * (dt - active_time)
        )

        delta_deg = steering * c.max_steering_deg

        curvature = (
            math.tan(math.radians(delta_deg))
            / c.wheelbase
        )

        theta = math.radians(s.heading)

        next_theta = theta + distance * curvature

        if abs(curvature) < 1e-10:

            x = s.x + distance * math.cos(theta)
            y = s.y + distance * math.sin(theta)

        else:

            x = s.x + (
                math.sin(next_theta) - math.sin(theta)
            ) / curvature

            y = s.y + (
                math.cos(theta) - math.cos(next_theta)
            ) / curvature

        self.state = VehicleState(
            x=x,
            y=y,
            heading=math.degrees(next_theta) % 360,
            speed=v1,
            steering_deg=delta_deg
        )

        return self.state

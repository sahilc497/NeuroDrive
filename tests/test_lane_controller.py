"""Controller plumbing tests; the brain and vehicle doubles are not FlyBrain."""
from types import SimpleNamespace
import math
import unittest

from backend.simulation.road import make_road
from backend.simulation.lane_controller import (
    NeuralLaneFollower, lookahead_error, throttle_for_speed, wrap,
)


class MockBrain:
    def reset(self):
        self.calls = []

    def steer(self, error):
        self.calls.append(error)
        steering = 0.0 if abs(error) < 4 else max(-1, min(1, error / 40))
        return {"steering": steering}


class MockVehicle:
    def __init__(self):
        self.config = SimpleNamespace(acceleration=0.45, braking=0.8)
        self.reset()

    def reset(self, x=0, y=0, heading=0):
        self.state = SimpleNamespace(
            x=x, y=y, heading=heading, speed=0.0, steering_deg=0.0)
        return self.state

    def step(self, steering, throttle, dt):
        old = self.state
        rate = self.config.acceleration if throttle >= 0 else self.config.braking
        speed = max(0, min(0.65, old.speed + throttle * rate * dt))
        distance = (old.speed + speed) * dt / 2
        wheel = steering * 35
        curvature = math.tan(math.radians(wheel)) / 0.30
        yaw = distance * curvature
        middle = math.radians(old.heading) + yaw / 2
        self.state = SimpleNamespace(
            x=old.x + distance * math.cos(middle),
            y=old.y + distance * math.sin(middle),
            heading=(old.heading + math.degrees(yaw)) % 360,
            speed=speed, steering_deg=wheel,
        )
        return self.state


class LaneControllerTests(unittest.TestCase):
    def test_centerline_error_zero(self):
        s = SimpleNamespace(x=2, y=0, heading=0)
        _, target, error = lookahead_error(make_road("straight"), s)
        self.assertAlmostEqual(target.x, 2.65)
        self.assertAlmostEqual(error, 0)

    def test_offset_correction_sign(self):
        road = make_road("straight")
        for offset in (-0.25, 0.25):
            s = SimpleNamespace(x=2, y=offset, heading=0)
            p, _, error = lookahead_error(road, s)
            self.assertAlmostEqual(p.lateral_offset, offset)
            self.assertLess(offset * error, 0)

    def test_wrapped_heading(self):
        self.assertEqual(wrap(359), -1)
        self.assertEqual(wrap(-359), 1)

    def test_throttle_limits(self):
        v = MockVehicle()
        self.assertEqual(throttle_for_speed(v, 1, 0.3), 1)
        v.state.speed = 0.65
        self.assertEqual(throttle_for_speed(v, 0, 0.3), -1)

    def test_initial_offset_and_reset(self):
        b = MockBrain()
        sim = NeuralLaneFollower(make_road("straight"), b, MockVehicle(),
                                 initial_offset=0.25)
        self.assertAlmostEqual(sim.history[0]["lateral_offset"], 0.25)
        sim.step()
        self.assertEqual(len(b.calls), 1)
        sim.reset()
        self.assertEqual(sim.steps, 0)
        self.assertEqual(b.calls, [])

    def test_departure_detected(self):
        sim = NeuralLaneFollower(make_road("straight"), MockBrain(), MockVehicle())
        sim.vehicle.state.y = 0.8
        sim.step()
        self.assertEqual(sim.status, "lane_departure")
        self.assertGreater(sim.metrics()["sampled_lane_departures"], 0)

    def test_mock_straight_arrival(self):
        sim = NeuralLaneFollower(make_road("straight"), MockBrain(), MockVehicle())
        while sim.status in ("ready", "running"):
            sim.step()
        self.assertEqual(sim.status, "reached_and_stopped")
        self.assertEqual(sim.metrics()["final_speed"], 0)
        self.assertEqual(sim.metrics()["sampled_lane_departures"], 0)

    def test_terminal_step_is_noop(self):
        sim = NeuralLaneFollower(make_road("straight"), MockBrain(), MockVehicle())
        sim.status = "timeout"
        before = sim.steps
        sim.step()
        self.assertEqual(sim.steps, before)


if __name__ == "__main__":
    unittest.main()

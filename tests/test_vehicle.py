import math
import unittest

from backend.simulation.vehicle import BicycleVehicle


class VehicleTests(unittest.TestCase):

    def setUp(self):
        self.vehicle = BicycleVehicle()

    def test_no_rotation_when_stationary(self):

        s = self.vehicle.step(1, 0)

        self.assertEqual(s.x, 0)
        self.assertEqual(s.y, 0)
        self.assertEqual(s.heading, 0)
        self.assertEqual(s.speed, 0)

    def test_straight_acceleration(self):

        s = self.vehicle.step(0, 1, 0.3)

        self.assertAlmostEqual(s.speed, 0.135)
        self.assertAlmostEqual(s.x, 0.02025)
        self.assertAlmostEqual(s.y, 0)
        self.assertAlmostEqual(s.heading, 0)

    def test_speed_limit(self):

        for _ in range(20):
            s = self.vehicle.step(0, 1)

        self.assertAlmostEqual(s.speed, 0.65)

    def test_symmetric_turns(self):

        self.vehicle.reset(speed=0.65)
        left = self.vehicle.step(-1, 0)

        self.vehicle.reset(speed=0.65)
        right = self.vehicle.step(1, 0)

        self.assertAlmostEqual(left.x, right.x)
        self.assertAlmostEqual(left.y, -right.y)

        self.assertAlmostEqual(
            math.remainder(left.heading + right.heading, 360),
            0
        )

    def test_braking_stops_without_reversing(self):

        self.vehicle.reset(speed=0.65)

        s = self.vehicle.step(0, -1, 1.0)

        self.assertEqual(s.speed, 0)

        self.assertAlmostEqual(
            s.x,
            0.65 ** 2 / (2 * 0.80)
        )

        stopped = self.vehicle.step(0, -1)

        self.assertEqual(stopped.x, s.x)
        self.assertEqual(stopped.speed, 0)

    def test_turn_radius(self):

        self.vehicle.reset(speed=0.65)

        c = self.vehicle.config

        radius = c.wheelbase / math.tan(
            math.radians(c.max_steering_deg)
        )

        duration = math.pi * radius / (
            2 * c.max_speed
        )

        s = self.vehicle.step(1, 0, duration)

        self.assertAlmostEqual(s.heading, 90)
        self.assertAlmostEqual(s.x, radius)
        self.assertAlmostEqual(s.y, radius)

    def test_consistent_time_steps(self):

        a = self.vehicle.step(0.5, 1, 0.9)

        self.vehicle.reset()

        for _ in range(3):
            b = self.vehicle.step(0.5, 1, 0.3)

        self.assertAlmostEqual(a.x, b.x)
        self.assertAlmostEqual(a.y, b.y)
        self.assertAlmostEqual(a.heading, b.heading)

    def test_invalid_controls(self):

        for steering, throttle, dt in [
            (2, 1, 0.3),
            (0, -2, 0.3),
            (0, 1, 0),
            (float("nan"), 0, 0.3)
        ]:
            with self.assertRaises(ValueError):
                self.vehicle.step(steering, throttle, dt)


if __name__ == "__main__":
    unittest.main()

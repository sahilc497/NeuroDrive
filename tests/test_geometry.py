import math
import unittest

from backend.simulation.geometry import VehicleGeometry


class GeometryTests(unittest.TestCase):

    def setUp(self):
        self.geometry = VehicleGeometry()

    def test_vehicle_length(self):
        self.assertAlmostEqual(
            self.geometry.length, 0.42
        )

    def test_front_clearance(self):

        clearance = self.geometry.circle_clearance(
            0, 0, 0,
            0.55, 0, 0.10
        )

        self.assertAlmostEqual(clearance, 0.09)

    def test_side_clearance(self):

        clearance = self.geometry.circle_clearance(
            0, 0, 0,
            0.10, 0.35, 0.10
        )

        self.assertAlmostEqual(clearance, 0.14)

    def test_obstacle_overlap(self):

        clearance = self.geometry.circle_clearance(
            0, 0, 0,
            0.10, 0, 0.1
        )

        self.assertLess(clearance, 0)

    def test_rotated_vehicle(self):

        clearance = self.geometry.circle_clearance(
            0, 0, 90,
            0, 0.55, 0.10
        )

        self.assertAlmostEqual(clearance, 0.09)

    def test_corner_clearance(self):

        clearance = self.geometry.circle_clearance(
            0, 0, 0,
            0.46, 0.21, 0.05
        )

        self.assertAlmostEqual(
            clearance,
            math.hypot(0.1, 0.1) - 0.05
        )


if __name__ == "__main__":
    unittest.main()

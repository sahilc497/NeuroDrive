import math
import unittest

from backend.simulation.road import Road, make_road


class RoadTests(unittest.TestCase):
    def test_straight_sampling(self):
        road = make_road("straight")
        self.assertAlmostEqual(road.length, 8.0)
        p = road.sample(3.0)
        self.assertEqual((p.x, p.y, p.heading), (3.0, 0.0, 0.0))

    def test_signed_projection(self):
        road = make_road("straight")
        for y in [-0.4, 0.0, 0.4]:
            p = road.project(3.0, y)
            self.assertAlmostEqual(p.station, 3.0)
            self.assertAlmostEqual(p.lateral_offset, y)
            self.assertAlmostEqual(p.distance, abs(y))

    def test_lane_edges(self):
        road = make_road("straight")
        for y in [-0.6, 0, 0.6]:
            self.assertTrue(road.contains(3.0, y))
        for y in [-0.61, 0.61]:
            self.assertFalse(road.contains(3.0, y))

    def test_end_caps(self):
        road = make_road("straight")
        self.assertTrue(road.contains(0, 0))
        self.assertTrue(road.contains(8, 0))
        self.assertFalse(road.contains(-0.01, 0))
        self.assertFalse(road.contains(8.01, 0))

    def test_sample_clamping(self):
        road = make_road("straight")
        self.assertEqual(road.sample(-10).station, 0.0)
        self.assertEqual(road.sample(100).station, road.length)

    def test_curve_length_and_heading(self):
        road = make_road("curve")
        self.assertAlmostEqual(road.length, 2 * math.pi, places=3)
        p = road.sample(road.length / 2)
        self.assertLess(abs(p.heading - 45), 1.0)
        end = road.sample(road.length)
        self.assertAlmostEqual(end.x, 4.0)
        self.assertAlmostEqual(end.y, 4.0)

    def test_s_curve(self):
        road = make_road("s_curve")
        self.assertGreater(road.length, math.hypot(8, 3))
        self.assertAlmostEqual(road.points[-1][0], 8.0)
        self.assertAlmostEqual(road.points[-1][1], 3.0)
        self.assertGreater(road.sample(road.length / 2).heading, 25)
        self.assertLess(road.sample(road.length).heading, 2)

    def test_projection_on_all_centerlines(self):
        for name in ("straight", "curve", "s_curve"):
            road = make_road(name)
            for ratio in (0.1, 0.25, 0.5, 0.75, 0.9):
                p = road.sample(road.length * ratio)
                q = road.project(p.x, p.y)
                self.assertAlmostEqual(q.distance, 0.0)
                self.assertAlmostEqual(q.station, p.station)
                self.assertTrue(road.contains(p.x, p.y))

    def test_boundary_width(self):
        road = make_road("curve")
        left, right = road.boundaries()
        for a, b in zip(left, right):
            self.assertAlmostEqual(math.dist(a, b), road.lane_width)

    def test_invalid_input(self):
        for points in ([], [(0, 0)], [(0, 0), (0, 0)],
                       [(0, 0), (math.inf, 0)]):
            with self.assertRaises(ValueError):
                Road(points)
        with self.assertRaises(ValueError):
            make_road("straight", -1.0)
        with self.assertRaises(ValueError):
            make_road("unknown")


if __name__ == "__main__":
    unittest.main()

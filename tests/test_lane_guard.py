from types import SimpleNamespace
import unittest

from backend.simulation.road import make_road
from backend.simulation.lane_guard import LaneBodyGuard, GuardedVehicle
from test_lane_controller import MockVehicle


def geometry():
    return SimpleNamespace(wheelbase=0.30, rear_overhang=0.06,
                           front_overhang=0.06, width=0.22)


def pose(x, y, heading=0, speed=0, steering_deg=0):
    return SimpleNamespace(x=x, y=y, heading=heading, speed=speed,
                           steering_deg=steering_deg)


class TestLaneGuard(unittest.TestCase):
    def setUp(self):
        self.road = make_road("straight")
        self.guard = LaneBodyGuard(self.road, geometry())

    def test_centered_body(self):
        p = pose(2, 0)
        bound = self.guard.pose_clearance(p)
        self.assertGreater(bound, 0)
        self.assertLessEqual(bound, 0.6 - 0.11)

    def test_rear_axle_inside_body_outside(self):
        p = pose(2, 0.52)
        self.assertTrue(self.road.contains(p.x, p.y))
        self.assertLessEqual(self.guard.pose_clearance(p), 0)

    def test_rotated_footprint(self):
        self.assertGreater(self.guard.pose_clearance(pose(2, 0.23)), 0)
        self.assertLessEqual(self.guard.pose_clearance(pose(2, 0.23, 90)), 0)

    def test_end_cap(self):
        self.assertLessEqual(self.guard.pose_clearance(pose(0.03, 0)), 0)
        self.assertGreater(self.guard.pose_clearance(pose(0.20, 0)), 0)
        self.assertLessEqual(self.guard.pose_clearance(pose(7.8, 0)), 0)

    def test_swept_bound(self):
        a, b = pose(2, 0, speed=0.4), pose(2.02, 0, speed=0.4)
        bound = self.guard.swept_clearance(a, b, 0.05)
        self.assertAlmostEqual(bound, self.guard.pose_clearance(a) - 0.01)

    def _vehicle(self):
        vehicle = MockVehicle()
        vehicle.config.wheelbase = 0.30
        return GuardedVehicle(vehicle, self.guard)

    def test_safe_step_committed(self):
        v = self._vehicle()
        v.reset(x=2, y=0, heading=0)
        v.step(0, 1)
        self.assertGreater(v.state.x, 2.0)
        self.assertEqual(v.accepted_steps, 1)
        self.assertGreater(v.min_clearance, 0)

    def test_initial_body_outside_rejected(self):
        v = self._vehicle()
        with self.assertRaises(ValueError):
            v.reset(x=2, y=0.52, heading=0)

    def test_brake_fallback(self):
        v = self._vehicle()
        # Start near the conservative lane boundary at a standstill.
        # A full-steer acceleration trial is rejected; braking in place
        # is admissible. No invalid trajectory is committed.
        v.reset(x=2, y=0.40, heading=0)
        v.step(1, 1)
        self.assertEqual(v.rejected_steps, 1)
        self.assertEqual(v.brake_steps, 1)
        self.assertFalse(v.guard_stop)
        self.assertEqual(v.state.speed, 0)

    def test_no_safe_trial_freezes(self):
        v = self._vehicle()
        v.reset(x=2, y=0.40, heading=0)
        v.inner.state.speed = 0.6
        before = (v.state.x, v.state.y, v.state.speed)
        v.step(1, 1)
        self.assertTrue(v.guard_stop)
        self.assertEqual(v.accepted_steps, 0)
        self.assertEqual((v.state.x, v.state.y, v.state.speed), before)


if __name__ == "__main__":
    unittest.main()

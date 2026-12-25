import unittest

from backend.simulation.road_dashboard import RoadDashboardSimulation
from test_lane_controller import MockBrain, MockVehicle
from test_lane_guard import geometry


def vehicle():
    v = MockVehicle()
    v.config.wheelbase = 0.30
    v.config.max_speed = 0.65
    return v


class TestRoadDashboard(unittest.TestCase):
    def make(self, scenario="road_curve", controller="flybrain", **kwargs):
        return RoadDashboardSimulation(MockBrain(), scenario, controller,
                                       vehicle=vehicle(), geometry=geometry(),
                                       **kwargs)

    def test_road_state_fields(self):
        sim = self.make()
        s = sim.state()
        self.assertEqual(s["status"], "ready")
        self.assertEqual(len(s["vehicle_footprint"]), 4)
        self.assertEqual(len(s["road_centerline"]), len(s["road_left"]))
        self.assertGreater(s["body_clearance_lower_bound"], 0)
        self.assertEqual(s["controller"], "flybrain")
        self.assertEqual(s["steps"], 0)

    def test_advance_and_reset(self):
        sim = self.make()
        s = sim.step()
        self.assertEqual(s["status"], "running")
        self.assertEqual(s["steps"], 1)
        self.assertGreater(s["speed"], 0)
        self.assertGreater(s["acceleration"], 0)
        self.assertIsNotNone(s["steering_call_ms"])
        self.assertEqual(sim.reset()["steps"], 0)

    def test_stop_freezes(self):
        sim = self.make()
        sim.step()
        sim.status = "stopped"
        before = sim.state()
        after = sim.step()
        self.assertEqual(before["trajectory"], after["trajectory"])
        self.assertEqual(after["status"], "stopped")

    def test_proportional_does_not_use_shared_brain(self):
        class UnusedBrain:
            def reset(self):
                raise AssertionError("Shared brain must not be reset")
            def steer(self, error):
                raise AssertionError("Shared brain must not be stimulated")
        sim = RoadDashboardSimulation(UnusedBrain(), "road_straight", "proportional",
                                      vehicle=vehicle(), geometry=geometry())
        state = sim.step()
        self.assertIsNone(state["neural"])
        self.assertIsNotNone(state["steering_command"])

    def test_presets_preserve_conditions(self):
        sim = self.make("road_long_s_faster", "proportional")
        state = sim.state()
        self.assertAlmostEqual(state["lane_width"], 1.05)
        self.assertAlmostEqual(state["initial_offset"], -0.20)
        self.assertAlmostEqual(state["initial_heading_offset"], -12)
        self.assertAlmostEqual(state["cruise_speed"], 0.46)

    def test_uncertified_initial_pose(self):
        with self.assertRaises(ValueError):
            self.make("road_straight", lane_width=0.85, initial_offset=0.35)

    def test_invalid_scenario(self):
        with self.assertRaises(ValueError):
            self.make("unknown")


if __name__ == "__main__":
    unittest.main()

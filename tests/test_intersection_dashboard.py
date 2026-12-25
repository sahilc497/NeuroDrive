import json
import unittest

from backend.simulation.intersection_dashboard import (
    IntersectionDashboardSimulation, INTERSECTION_SCENARIOS,
    SIGNAL_PRESETS, TRAFFIC_PRESETS,
)
from test_lane_controller import MockBrain
from test_signal_world import vehicle
from test_lane_guard import geometry


class TestIntersectionDashboard(unittest.TestCase):
    def make(self, scenario="road_traffic_cross_during_green",
             controller="flybrain", brain=None):
        return IntersectionDashboardSimulation(
            MockBrain() if brain is None else brain, scenario, controller,
            vehicle=vehicle(), geometry=geometry(),
        )

    def test_all_presets(self):
        self.assertEqual(len(INTERSECTION_SCENARIOS), 7)
        for scenario in INTERSECTION_SCENARIOS:
            with self.subTest(scenario=scenario):
                s = self.make(scenario).state()
                self.assertTrue(s["intersection"])
                self.assertEqual(s["lane_width"], 1.2)
                self.assertEqual(s["initial_offset"], .18)
                self.assertEqual(s["status"], "ready")
                self.assertEqual(s["simulation_time"], 0)
                self.assertEqual(s["has_cross_traffic"], scenario in TRAFFIC_PRESETS)
                self.assertEqual(len(s["vehicle_footprint"]), 4)
                json.dumps(s, allow_nan=False)
                if scenario in SIGNAL_PRESETS:
                    self.assertEqual(s["traffic_agents"], [])
                    self.assertIsNone(s["traffic_clearance_lower_bound"])

    def test_wait_signal_and_green_permissions(self):
        self.assertEqual(self.make("road_signal_red_wait").state()["intersection_admission"],
                         "wait_signal")
        self.assertEqual(self.make("road_signal_green_pass").state()["intersection_admission"],
                         "permitted")
        s = self.make("road_signal_late_green").state()
        self.assertEqual(s["signal_phase"], "green")
        self.assertTrue(s["entry_allowed"])

    def test_green_traffic_hold(self):
        s = self.make("road_traffic_clear_before_arrival").state()
        self.assertEqual(s["signal_phase"], "green")
        self.assertEqual(s["intersection_admission"], "wait_traffic")
        self.assertFalse(s["entry_allowed"])
        self.assertTrue(s["traffic_forecast_blocked"])

    def test_traffic_movement_and_reset(self):
        sim = self.make("road_traffic_clear_before_arrival")
        initial = sim.state()
        next_state = sim.step()
        self.assertEqual(next_state["accepted_steps"], 1)
        self.assertGreater(next_state["traffic_agents"][0]["y"],
                           initial["traffic_agents"][0]["y"])
        restored = sim.reset()
        self.assertEqual(restored["traffic_agents"], initial["traffic_agents"])
        self.assertEqual(restored["total_intersection_wait_seconds"], 0)
        self.assertIsNone(restored["entry_time_seconds"])
        self.assertEqual(restored["signal_remaining_seconds"], initial["signal_remaining_seconds"])

    def test_stop_freezes_traffic(self):
        sim = self.make("road_traffic_clear_before_arrival")
        sim.step()
        sim.status = "stopped"
        s = sim.state()
        self.assertEqual(sim.step(), s)

    def test_mock_completion_all_presets(self):
        for scenario in INTERSECTION_SCENARIOS:
            with self.subTest(scenario=scenario):
                sim = self.make(scenario)
                s = sim.state()
                while s["status"] in ("ready", "running"):
                    s = sim.step()
                self.assertEqual(s["status"], "reached_and_stopped")
                self.assertTrue(s["intersection_exited"])
                self.assertEqual(s["entry_phase"], "green")
                self.assertEqual(s["prohibited_entries"], 0)
                self.assertEqual(s["speed"], 0)
                self.assertEqual(s["intersection_admission"], "cleared")
                self.assertGreater(s["min_body_clearance_lower_bound"], 0)
                if scenario in TRAFFIC_PRESETS:
                    self.assertGreater(s["min_traffic_clearance_lower_bound"], 0)
                if scenario == "road_traffic_cross_during_green":
                    self.assertGreater(s["traffic_only_wait_seconds"], 0)

    def test_proportional_does_not_access_brain(self):
        class UnusedBrain:
            def reset(self):
                raise AssertionError("Unexpected brain reset")
            def steer(self, error):
                raise AssertionError("Unexpected stimulation")
        sim = self.make(controller="proportional", brain=UnusedBrain())
        s = sim.step()
        self.assertIsNone(s["neural"])
        self.assertIsNotNone(s["steering_command"])

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            self.make("road_curve")
        with self.assertRaises(ValueError):
            self.make(controller="unknown")


if __name__ == "__main__":
    unittest.main()

import unittest

from backend.simulation.lane_benchmark import (
    BenchmarkFollower, ProportionalSteering, benchmark_cases, run_case,
)
from test_lane_controller import MockVehicle
from test_lane_guard import geometry


def vehicle():
    result = MockVehicle()
    result.config.wheelbase = 0.30
    result.config.max_speed = 0.65
    return result


class TestLaneBenchmark(unittest.TestCase):
    def test_baseline_sign_and_deadband(self):
        b = ProportionalSteering()
        for error in (-3.99, 0, 3.99):
            self.assertEqual(b.steer(error)["steering"], 0)
        self.assertAlmostEqual(b.steer(20)["steering"], 0.5)
        self.assertAlmostEqual(b.steer(-20)["steering"], -0.5)
        self.assertEqual(b.steer(90)["steering"], 1)
        self.assertEqual(b.steer(-90)["steering"], -1)

    def test_invalid_steering_input(self):
        with self.assertRaises(ValueError):
            ProportionalSteering().steer(float("nan"))

    def test_case_count_and_unique_names(self):
        cases = benchmark_cases()
        self.assertEqual(len(cases), 6)
        self.assertEqual(len({c.name for c in cases}), 6)

    def test_initial_conditions_certified(self):
        for case in benchmark_cases():
            with self.subTest(case=case.name):
                sim = BenchmarkFollower(case, ProportionalSteering(),
                                        vehicle(), geometry())
                state = sim.vehicle.state
                expected = (case.road.sample(sim.start_station).heading
                            + case.heading_offset) % 360
                self.assertAlmostEqual(state.heading, expected)
                self.assertGreater(sim.vehicle.min_clearance, 0)
                self.assertEqual(len(sim.history), 1)
                self.assertAlmostEqual(sim.cruise_speed, case.cruise_speed)

    def test_all_mock_runs(self):
        for case in benchmark_cases():
            with self.subTest(case=case.name):
                _, result = run_case(case, "proportional",
                                     ProportionalSteering(), vehicle(), geometry())
                self.assertEqual(result["status"], "reached_and_stopped")
                self.assertEqual(result["sampled_lane_departures"], 0)
                self.assertGreater(result["body_clearance_lower_bound"], 0)


if __name__ == "__main__":
    unittest.main()

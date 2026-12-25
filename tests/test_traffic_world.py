import unittest
from types import SimpleNamespace

from backend.simulation.road import Road
from backend.simulation.lane_guard import LaneBodyGuard
from backend.simulation.signal_world import SignalCycle
from backend.simulation.traffic_world import (
    TrafficAgent, TrafficAdmission, TrafficGuardedVehicle,
    TrafficLaneFollower, traffic_cases,
)
from test_lane_controller import MockBrain
from test_lane_guard import geometry
from test_signal_world import vehicle


class TestTraffic(unittest.TestCase):
    def test_trajectory(self):
        agent = TrafficAgent("A", 4.9, -3, 3, 0.75, 2)
        self.assertEqual(agent.position(0), (4.9, -3))
        self.assertEqual(agent.position(6), (4.9, 0))
        self.assertEqual(agent.position(20), (4.9, 3))

    def test_reverse_trajectory(self):
        agent = TrafficAgent("B", 5.2, 3, -3, 0.5, 0)
        self.assertEqual(agent.position(6), (5.2, 0))
        self.assertEqual(agent.position(12), (5.2, -3))

    def test_detection_between_endpoints(self):
        agent = TrafficAgent("A", 4.9, -3, 3, 1, 0)
        self.assertTrue(agent.crosses_lane(0, 6, 0.6))
        self.assertFalse(agent.crosses_lane(7, 10, 0.6))

    def test_green_can_be_blocked_by_traffic(self):
        signal = SignalCycle(offset=50)
        a = TrafficAgent("A", 4.9, -3, 3, 0.75, 0)
        gate = TrafficAdmission(signal, (a,))
        self.assertTrue(signal.permits_entry(0))
        self.assertTrue(gate.blocks_entry(0))
        self.assertFalse(gate.permits_entry(0))
        self.assertTrue(gate.permits_entry(20))

    def test_rectangle_disk_clearance(self):
        road = Road([(0, 0), (10, 0)])
        guard = LaneBodyGuard(road, geometry())
        a = TrafficAgent("A", 4.9, -3, 3, 0.75, 0)
        v = TrafficGuardedVehicle(vehicle(), guard, TrafficAdmission(SignalCycle(), (a,)))
        p = SimpleNamespace(x=2, y=0, heading=0)
        self.assertAlmostEqual(v._circle_clearance(p, (3, 0), 0.2), 0.44)
        self.assertLess(v._circle_clearance(p, (2, 0), 0.2), 0)

    def test_uncertified_crossing_not_committed(self):
        road = Road([(0, 0), (10, 0)])
        a = TrafficAgent("A", 4.4, 0, 3, 0.01, 0)
        guard = LaneBodyGuard(road, geometry())
        v = TrafficGuardedVehicle(vehicle(), guard,
                                  TrafficAdmission(SignalCycle(offset=50), (a,)))
        v.reset(x=3.7, y=0, heading=0)
        # Fault injection: admission has been granted and ego is too fast.
        v.entered = True
        v.inner.state.speed = 0.65
        before = v.state.x, v.state.speed
        v.step(0, 1)
        self.assertTrue(v.guard_stop)
        self.assertGreater(v.traffic_rejections, 0)
        self.assertEqual((v.state.x, v.state.speed), before)
        self.assertEqual(v.accepted_steps, 0)

    def test_all_mock_cases(self):
        for name, signal, agents in traffic_cases():
            with self.subTest(case=name):
                sim = TrafficLaneFollower(MockBrain(), vehicle(), geometry(),
                                          signal, agents)
                while sim.status in ("ready", "running"):
                    sim.step()
                m = sim.metrics()
                self.assertEqual(m["status"], "reached_and_stopped")
                self.assertEqual(m["intersection_exited"], 1)
                self.assertEqual(m["prohibited_entries"], 0)
                self.assertGreater(m["min_traffic_clearance_lower_bound"], 0)
                if name == "cross_during_green":
                    self.assertGreater(m["traffic_only_wait_seconds"], 0)


if __name__ == "__main__":
    unittest.main()

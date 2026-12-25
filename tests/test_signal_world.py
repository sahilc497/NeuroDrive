import unittest

from backend.simulation.road import Road
from backend.simulation.lane_guard import LaneBodyGuard
from backend.simulation.signal_world import (
    SignalCycle, SignalGuardedVehicle, SignalLaneFollower,
)
from test_lane_controller import MockBrain, MockVehicle
from test_lane_guard import geometry


def vehicle():
    v = MockVehicle()
    v.config.wheelbase = 0.30
    return v


class SignalTests(unittest.TestCase):
    def test_phase_schedule(self):
        c = SignalCycle()
        self.assertEqual(c.phase(0), ("red", 50))
        self.assertEqual(c.phase(50), ("green", 80))
        self.assertEqual(c.phase(130), ("amber", 6))
        self.assertEqual(c.phase(136), ("red", 50))

    def test_entry_window(self):
        c = SignalCycle()
        self.assertFalse(c.permits_entry(0))
        self.assertTrue(c.permits_entry(50))
        self.assertTrue(c.permits_entry(106))
        self.assertFalse(c.permits_entry(107))
        self.assertFalse(c.permits_entry(130))

    def test_offset(self):
        c = SignalCycle(offset=50)
        self.assertEqual(c.phase(0), ("green", 80))

    def test_invalid_cycle(self):
        with self.assertRaises(ValueError):
            SignalCycle(red_steps=0)
        with self.assertRaises(ValueError):
            SignalCycle(green_steps=20)

    def test_red_trial_freezes_if_braking_cannot_be_certified(self):
        road = Road([(0, 0), (10, 0)])
        guard = LaneBodyGuard(road, geometry())
        v = SignalGuardedVehicle(vehicle(), guard, SignalCycle())
        v.reset(x=3.8, y=0, heading=0)
        v.inner.state.speed = 0.65
        before = (v.state.x, v.state.speed)
        v.step(0, 1)
        self.assertTrue(v.guard_stop)
        self.assertGreater(v.signal_rejections, 0)
        self.assertEqual((v.state.x, v.state.speed), before)
        self.assertFalse(v.entered)

    def test_wait_then_green_entry(self):
        sim = SignalLaneFollower(MockBrain(), vehicle(), geometry(), SignalCycle())
        while sim.status in ("ready", "running"):
            sim.step()
        m = sim.metrics()
        self.assertEqual(m["status"], "reached_and_stopped")
        self.assertEqual(m["entry_phase"], "green")
        self.assertGreater(m["signal_wait_steps"], 0)
        self.assertEqual(m["prohibited_entries"], 0)
        self.assertEqual(m["intersection_exited"], 1)
        self.assertGreater(m["min_hold_stop_line_clearance"], 0)

    def test_green_pass(self):
        sim = SignalLaneFollower(MockBrain(), vehicle(), geometry(),
                                 SignalCycle(offset=50))
        while sim.status in ("ready", "running"):
            sim.step()
        m = sim.metrics()
        self.assertEqual(m["status"], "reached_and_stopped")
        self.assertEqual(m["entry_phase"], "green")
        self.assertEqual(m["signal_wait_steps"], 0)
        self.assertEqual(m["prohibited_entries"], 0)
        self.assertEqual(m["intersection_exited"], 1)

    def test_reset_clears_signal_state(self):
        sim = SignalLaneFollower(MockBrain(), vehicle(), geometry(), SignalCycle())
        sim.step()
        sim.reset()
        self.assertEqual(sim.vehicle.accepted_steps, 0)
        self.assertEqual(sim.vehicle.wait_steps, 0)
        self.assertIsNone(sim.vehicle.entry_step)
        self.assertEqual(len(sim.history), 1)


if __name__ == "__main__":
    unittest.main()

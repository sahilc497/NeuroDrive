import unittest
import importlib.util
import numpy as np

from backend.rl.lane_task import LaneSteeringTask, OBSERVATION_NAMES
from backend.simulation.lane_benchmark import benchmark_cases, ProportionalSteering
from test_lane_controller import MockVehicle
from test_lane_guard import geometry


def vehicle():
    v = MockVehicle()
    v.config.wheelbase = 0.30
    v.config.max_speed = 0.65
    return v


def task(**kwargs):
    return LaneSteeringTask(vehicle_factory=vehicle, geometry_factory=geometry,
                            **kwargs)


class RLTaskTests(unittest.TestCase):
    def test_observation_contract(self):
        t = task()
        obs, info = t.reset(np.random.default_rng(42))
        self.assertEqual(obs.shape, (len(OBSERVATION_NAMES),))
        self.assertEqual(obs.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(obs)))
        self.assertTrue(np.all(np.abs(obs)<=1))
        self.assertEqual(info["steps"], 0)
        self.assertGreater(info["body_clearance_lower_bound"], 0)

    def test_seed_reproduces_road_and_transition(self):
        t1, t2 = task(), task()
        a, x = t1.reset(np.random.default_rng(15))
        b, y = t2.reset(np.random.default_rng(15))
        np.testing.assert_array_equal(a,b)
        self.assertEqual(x,y)
        self.assertEqual(t1.case.road.points,t2.case.road.points)
        for command in (0, .1, -.1):
            a,*x=t1.step([command])
            b,*y=t2.step([command])
            np.testing.assert_array_equal(a,b)
            self.assertEqual(x,y)

    def test_random_geometry_and_initial_clearance(self):
        kinds = set()
        t = task()
        for seed in range(30):
            obs, info = t.reset(np.random.default_rng(seed))
            kinds.add(info["scenario"])
            self.assertGreater(info["body_clearance_lower_bound"], 0)
        self.assertEqual(kinds, {"random_straight","random_arc","random_s_curve"})

    def test_invalid_actions_are_atomic(self):
        t = task()
        t.reset(np.random.default_rng(0))
        for action in ([2], [float("nan")], [float("inf")], [], [0,0], 0):
            with self.subTest(action=action):
                with self.assertRaises(ValueError):
                    t.step(action)
                self.assertEqual(t.sim.steps,0)

    def test_reward_sum_and_previous_action(self):
        t = task()
        t.reset(np.random.default_rng(5))
        obs, reward, terminated, truncated, info = t.step([.25])
        self.assertAlmostEqual(sum(info["reward_terms"].values()),reward)
        self.assertAlmostEqual(obs[OBSERVATION_NAMES.index("previous_steering_action")], .25)
        self.assertAlmostEqual(info["episode_return"],reward)
        self.assertFalse(terminated or truncated)

    def test_timeout_requires_reset(self):
        t = task(max_steps=1)
        t.reset(np.random.default_rng(5))
        _,_,terminated,truncated,info=t.step([0])
        self.assertFalse(terminated)
        self.assertTrue(truncated)
        self.assertEqual(info["status"],"timeout")
        with self.assertRaises(RuntimeError):
            t.step([0])
        _, info=t.reset(np.random.default_rng(5))
        self.assertEqual(info["episode_return"],0)

    def test_guard_failure_is_terminal(self):
        t = task()
        t.reset(np.random.default_rng(9), "straight_heading_error")
        for _ in range(180):
            _,_,terminated,truncated,info=t.step([1])
            if terminated or truncated:
                break
        self.assertTrue(terminated)
        self.assertEqual(info["status"],"guard_stop")
        self.assertGreater(info["guard_rejected_steps"],0)
        self.assertEqual(info["reward_terms"]["terminal"],-12)
        self.assertLess(info["accepted_steps"],info["steps"])
        self.assertGreater(info["min_accepted_body_clearance_bound"],0)

    def test_proportional_fixed_cases(self):
        controller = ProportionalSteering()
        for case in benchmark_cases():
            with self.subTest(case=case.name):
                t = task()
                _,info=t.reset(np.random.default_rng(0),case.name)
                while not t.done:
                    a=controller.steer(info["heading_error_deg"])["steering"]
                    _,_,terminated,truncated,info=t.step([a])
                self.assertTrue(terminated)
                self.assertFalse(truncated)
                self.assertEqual(info["status"],"reached_and_stopped")
                self.assertLess(info["speed"],1e-6)
                self.assertGreater(info["min_accepted_body_clearance_bound"],0)

    def test_unknown_case(self):
        t=task()
        with self.assertRaises(ValueError):
            t.reset(np.random.default_rng(1),"missing")


@unittest.skipUnless(importlib.util.find_spec("gymnasium"),"install requirements-rl.txt for Gymnasium check")
class GymAdapterTests(unittest.TestCase):
    def test_gymnasium_contract(self):
        from gymnasium.utils.env_checker import check_env
        from backend.rl.lane_env import NeuroDriveLaneEnv
        env = NeuroDriveLaneEnv(vehicle_factory=vehicle,geometry_factory=geometry)
        check_env(env,skip_render_check=True)
        obs,info=env.reset(seed=42,options={"case":"left_arc_r3"})
        self.assertTrue(env.observation_space.contains(obs))
        self.assertEqual(info["scenario"],"left_arc_r3")
        obs,*_=env.step(env.action_space.sample())
        self.assertTrue(env.observation_space.contains(obs))
        env.close()


if __name__ == "__main__":
    unittest.main()

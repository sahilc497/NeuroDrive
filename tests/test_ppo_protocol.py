import unittest
import numpy as np

from backend.rl.ppo_protocol import (
    EvaluationCase, TrainingSeeds, TRAIN_SEED_LOW, TRAIN_SEED_HIGH,
    VALIDATION_SEEDS, FINAL_TEST_SEEDS, evaluation_cases, run_episode, summarize,
)
from backend.rl.lane_task import LaneSteeringTask
from backend.simulation.lane_benchmark import ProportionalSteering
from test_rl_lane_task import vehicle, geometry


class TestEnv:
    """Test-only adapter: no Gymnasium or PPO package needed here."""
    def __init__(self):
        self.task=LaneSteeringTask(vehicle_factory=vehicle,geometry_factory=geometry)
    def reset(self, *, seed, options):
        return self.task.reset(np.random.default_rng(seed),options.get("case"))
    def step(self,action):
        return self.task.step(action)


class ProtocolTests(unittest.TestCase):
    def test_seed_partition(self):
        a,b=TrainingSeeds(7),TrainingSeeds(7)
        sample=[a.next() for _ in range(1000)]
        self.assertEqual(sample,[b.next() for _ in range(1000)])
        self.assertTrue(all(TRAIN_SEED_LOW<=x<TRAIN_SEED_HIGH for x in sample))
        dev={x.seed for x in evaluation_cases("development")}
        val=set(VALIDATION_SEEDS)
        final=set(FINAL_TEST_SEEDS)
        self.assertFalse(dev&val or dev&final or val&final)
        self.assertFalse(set(sample)&(dev|val|final))

    def test_suites(self):
        for name in ("development","validation","final_test"):
            cases=evaluation_cases(name)
            self.assertEqual(len(cases),12)
            self.assertEqual(len({c.key for c in cases}),12)

    def test_paired_reproducibility(self):
        e=TestEnv()
        baseline=ProportionalSteering()
        choose=lambda obs,info:[baseline.steer(info["heading_error_deg"])["steering"]]
        case=EvaluationCase("validation",20042,"random")
        a,trace1=run_episode(e,case,"a",choose)
        b,trace2=run_episode(e,case,"b",choose)
        self.assertEqual(trace1,trace2)
        for key in a.keys()-{"controller","wall_time_seconds","mean_action_selection_ms"}:
            self.assertEqual(a[key],b[key],key)
        self.assertEqual(a["status"],"reached_and_stopped")

    def test_failure_retained_in_summary(self):
        e=TestEnv()
        case=EvaluationCase("fixed",0,"straight_heading_error")
        good,_=run_episode(e,case,"proportional",
            lambda obs,info:[ProportionalSteering().steer(info["heading_error_deg"])["steering"]])
        bad,_=run_episode(e,case,"constant",lambda obs,info:[1])
        self.assertEqual(good["status"],"reached_and_stopped")
        self.assertEqual(bad["status"],"guard_stop")
        data={r["controller"]:r for r in summarize([good,bad])}
        self.assertEqual(data["proportional"]["successful"],1)
        self.assertEqual(data["constant"]["successful"],0)
        self.assertEqual(data["constant"]["guard_stops"],1)
        self.assertIsNone(data["constant"]["mean_rmse_completed"])
        self.assertIsNotNone(data["constant"]["mean_rmse_all_episodes"])


if __name__=="__main__":
    unittest.main()

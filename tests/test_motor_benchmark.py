import unittest
import numpy as np
from backend.rl.motor_benchmark import (
    MOTOR_DEV_SEEDS, motor_cases, make_controllers, paired_case, steering_action,
)
from backend.rl.ppo_protocol import (
    VALIDATION_SEEDS, FINAL_TEST_SEEDS, TRAIN_SEED_LOW, TRAIN_SEED_HIGH, summarize,
)
from backend.rl.neural_decoder import MotorDecoder
from test_ppo_protocol import TestEnv


class FakeBrain:
    def __init__(self):
        self.resets = 0
    def reset(self):
        self.resets += 1
    def steer(self, error):
        return {"left_hz":max(0,-error),"right_hz":max(0,error),
                "steering":0.0 if abs(error)<4 else max(-1,min(1,error/40))}


class FakePPO:
    def predict(self, obs, deterministic=True):
        assert deterministic
        return np.array([0.0], dtype=np.float32), None


class MotorBenchmarkTests(unittest.TestCase):
    def test_seed_partition(self):
        self.assertEqual(len(set(MOTOR_DEV_SEEDS)),6)
        self.assertFalse(set(MOTOR_DEV_SEEDS)&(set(VALIDATION_SEEDS)|set(FINAL_TEST_SEEDS)))
        self.assertTrue(all(not TRAIN_SEED_LOW<=s<TRAIN_SEED_HIGH for s in MOTOR_DEV_SEEDS))
        self.assertEqual(len(motor_cases()),6)

    def test_action_range(self):
        class High:
            def steer(self,error):
                return {"steering":9}
        self.assertEqual(steering_action(High(),None,{"heading_error_deg":4}),[1.0])

    def test_nonfinite_rejected(self):
        class Bad:
            def steer(self,error):
                return {"steering":float("nan")}
        with self.assertRaises(ValueError):
            steering_action(Bad(),None,{"heading_error_deg":4})

    def test_paired_seeding_and_resets(self):
        brain=FakeBrain()
        controllers=make_controllers(brain,MotorDecoder(25,(.3,.6,.25)),FakePPO())
        env=TestEnv()
        case=motor_cases()[0]
        seen=[]
        entries=paired_case(env,case,controllers,reverse_neural=True,on_episode=seen.append)
        self.assertEqual(brain.resets,2)
        self.assertEqual(len(entries),4)
        self.assertEqual([r["controller"] for r,t in entries],
                         ["proportional","ppo","flybrain_calibrated","flybrain_original"])
        self.assertEqual([r for r,t in entries],seen)
        for key in ("case_id","seed","scenario","lane_width","initial_heading_offset","cruise_speed","initial_offset"):
            self.assertEqual(len({r[key] for r,t in entries}),1,key)
        self.assertEqual(len({tuple(t[0]) for r,t in entries}),1)
        rows=[r for r,t in entries]
        self.assertEqual(len(summarize(rows)),4)
        self.assertEqual(sum(r["total"] for r in summarize(rows)),4)
        # The original test adapter duplicates proportional steering exactly.
        ref=dict((r["controller"],t) for r,t in entries)
        self.assertEqual(ref["proportional"],ref["flybrain_original"])


if __name__ == "__main__":
    unittest.main()

import unittest
import numpy as np

from backend.rl.residual_control import (
    RESIDUAL_FEATURES, RESIDUAL_LIMIT, NeuralDecision, observe_brain,
    combine_action, ResidualEpisode, ResidualSelector,
)
from backend.rl.lane_task import OBSERVATION_NAMES
from backend.rl.ppo_protocol import EvaluationCase, run_episode, VALIDATION_SEEDS, FINAL_TEST_SEEDS
from backend.rl.motor_benchmark import steering_action, MOTOR_DEV_SEEDS
from experiments.phase86_evaluate_residual import SEEDS
from test_ppo_protocol import TestEnv


class FakeBrain:
    def __init__(self):
        self.calls=0
        self.resets=0
    def reset(self):
        self.resets+=1
    def steer(self,error):
        self.calls+=1
        return {"left_hz":max(0,-error),"right_hz":max(0,error),
                "steering":0.0 if abs(error)<4 else float(np.clip(error/40,-1,1))}


class ZeroPPO:
    def predict(self,obs,deterministic=True):
        assert deterministic
        assert obs.shape==(len(RESIDUAL_FEATURES),)
        return np.array([0.0],dtype=np.float32),None


class ResidualTests(unittest.TestCase):
    def test_seed_partition(self):
        self.assertEqual(len(set(SEEDS)),6)
        self.assertFalse(set(SEEDS)&(set(VALIDATION_SEEDS)|set(FINAL_TEST_SEEDS)|set(MOTOR_DEV_SEEDS)))
        self.assertTrue(all(s<100000 for s in SEEDS))

    def test_observation(self):
        brain=FakeBrain()
        base=np.zeros(len(OBSERVATION_NAMES),dtype=np.float32)
        decision=observe_brain(brain,base,{"heading_error_deg":20})
        self.assertEqual(brain.calls,1)
        self.assertEqual(decision.observation.shape,(len(RESIDUAL_FEATURES),))
        self.assertTrue(np.all(abs(decision.observation)<=1))
        self.assertAlmostEqual(decision.base,.5)
        self.assertAlmostEqual(decision.observation[-1],20/70)

    def test_bound_and_clipping(self):
        for base in (-1,-.95,0,.95,1):
            d=NeuralDecision(None,base)
            for a in (-1,-.5,0,.5,1):
                command,requested,applied=combine_action(d,[a])
                self.assertLessEqual(abs(command),1)
                self.assertLessEqual(abs(applied),RESIDUAL_LIMIT+1e-12)
                self.assertAlmostEqual(command-base,applied)
            self.assertEqual(combine_action(d,[0])[0],base)
        with self.assertRaises(ValueError):
            combine_action(d,[1.2])
        with self.assertRaises(ValueError):
            combine_action(d,[float("nan")])

    def test_one_call_per_action_and_reset(self):
        brain=FakeBrain()
        env=ResidualEpisode(TestEnv(),brain)
        obs,info=env.reset(seed=41000,options={"case":"random"})
        self.assertEqual(brain.calls,1)
        for i in range(4):
            obs,r,t,tr,info=env.step([.5])
            self.assertFalse(t or tr)
            self.assertEqual(brain.calls,i+2)
            self.assertAlmostEqual(info["residual_requested"],.1)
        env.reset(seed=41000,options={"case":"random"})
        self.assertEqual(brain.resets,2)

    def test_zero_residual_equivalent(self):
        base=FakeBrain()
        env=TestEnv()
        case=EvaluationCase("hybrid_development",41000,"random")
        base.reset()
        a,ta=run_episode(env,case,"original",lambda o,i:steering_action(base,o,i))
        hybrid=ResidualSelector(base,ZeroPPO())
        hybrid.reset()
        b,tb=run_episode(env,case,"hybrid",hybrid.choose)
        self.assertEqual(ta,tb)
        for key in ("status","steps","rmse_centerline_error","episode_return","guard_stop"):
            self.assertEqual(a[key],b[key])
        self.assertTrue(all(x==0 for x in hybrid.applied))

    def test_terminal_does_not_query_brain(self):
        class EndImmediately:
            def reset(self,**kw):
                return np.zeros(len(OBSERVATION_NAMES),dtype=np.float32),{"heading_error_deg":0}
            def step(self,action):
                obs,info=self.reset()
                return obs,1.,True,False,info
        brain=FakeBrain()
        env=ResidualEpisode(EndImmediately(),brain)
        env.reset()
        obs,_,done,_,_=env.step([0])
        self.assertTrue(done)
        self.assertEqual(brain.calls,1)
        self.assertEqual(obs.shape,(len(RESIDUAL_FEATURES),))
        with self.assertRaises(RuntimeError):
            env.step([0])


if __name__=="__main__":
    unittest.main()

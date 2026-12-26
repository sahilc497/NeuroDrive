import unittest
import numpy as np
from backend.rl.stress_suite import (
    StressEvalEnv,StressLaneTask,stress_roads,stress_cases,
    STRESS_SEEDS,HEADING_INDEX,NOISE_LIMIT_DEG,
)
from backend.rl.motor_benchmark import MOTOR_DEV_SEEDS
from backend.rl.ppo_protocol import VALIDATION_SEEDS,FINAL_TEST_SEEDS,run_episode
from experiments.phase86_evaluate_residual import SEEDS
from experiments.phase87_robustness import noise_effects
from test_rl_lane_task import vehicle,geometry
from backend.simulation.lane_benchmark import ProportionalSteering


def make_env():
    return StressEvalEnv(task=StressLaneTask(vehicle_factory=vehicle,geometry_factory=geometry))


class StressTests(unittest.TestCase):
    def test_seed_partition(self):
        self.assertEqual(len(stress_cases()),8)
        self.assertFalse(set(STRESS_SEEDS)&(set(VALIDATION_SEEDS)|set(FINAL_TEST_SEEDS)|set(MOTOR_DEV_SEEDS)|set(SEEDS)))
        self.assertTrue(all(s<100000 for s in STRESS_SEEDS))

    def test_initial_clearance(self):
        self.assertEqual(len(stress_roads()),4)
        self.assertTrue(all(clearance>0 for _,clearance in make_env().check_initial_clearances()))

    def test_noise_only_one_observation(self):
        a,b=make_env(),make_env()
        c=stress_cases()[0]
        b.set_noise(True)
        x,i=a.reset(seed=c.seed,options={"case":c.case})
        y,j=b.reset(seed=c.seed,options={"case":c.case})
        np.testing.assert_array_equal(np.delete(x,HEADING_INDEX),np.delete(y,HEADING_INDEX))
        self.assertEqual(i["true_heading_error_deg"],j["true_heading_error_deg"])
        self.assertAlmostEqual(float(y[HEADING_INDEX]),j["heading_error_deg"]/180,places=6)
        self.assertLessEqual(abs(j["heading_measurement_noise_deg"]),NOISE_LIMIT_DEG)
        self.assertEqual(a.task.sim.vehicle.state,b.task.sim.vehicle.state)
        x,r,*_=a.step([0])
        y,q,*_=b.step([0])
        self.assertEqual(r,q) # noise does not change reward or plant for same action
        self.assertEqual(a.task.sim.vehicle.state,b.task.sim.vehicle.state)
        np.testing.assert_array_equal(np.delete(x,HEADING_INDEX),np.delete(y,HEADING_INDEX))

    def test_noise_reproducible_at_same_decision_index(self):
        e=make_env()
        e.set_noise(True)
        c=stress_cases()[1]
        seqs=[]
        for commands in ([0,0,0],[.2,-.2,.1]):
            e.reset(seed=c.seed,options={"case":c.case})
            for command in commands:
                e.step([command])
            seqs.append(list(e.errors))
        self.assertEqual(seqs[0],seqs[1])
        self.assertEqual(len(seqs[0]),4)

    def test_protocol_keeps_outcomes(self):
        e=make_env()
        baseline=ProportionalSteering()
        rows=[]
        for case in (stress_cases()[0],stress_cases()[4]):
            e.set_noise(case.group=="stress_heading_noise")
            row,trace=run_episode(e,case,"prop",lambda o,i:[baseline.steer(i["heading_error_deg"])["steering"]])
            rows.append(row)
            self.assertGreater(len(trace),1)
            self.assertIn(row["status"],("reached_and_stopped","guard_stop","lane_departure","goal_miss","timeout"))
        effect=noise_effects(rows)[0]
        self.assertEqual(effect["paired_roads"],1)
        self.assertIn(effect["noisy_successful"],(0,1))
        with self.assertRaises(ValueError):
            noise_effects(rows[:1])


if __name__=="__main__":
    unittest.main()

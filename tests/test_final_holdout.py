import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments import phase89_final_holdout as h
from backend.rl.ppo_protocol import FINAL_TEST_SEEDS, VALIDATION_SEEDS, TRAIN_SEED_LOW
from backend.rl.stress_suite import HEADING_INDEX, NOISE_LIMIT_DEG
from test_rl_lane_task import task
from test_neural_decoder import FakeBrain


class ZeroPolicy:
    def predict(self, obs, deterministic=True):
        if not deterministic:
            raise AssertionError("evaluation must be deterministic")
        return np.zeros(1,dtype=np.float32),None


def fixture():
    return [{
        "group":g,"seed":s,"controller":c,"scenario":"random_straight",
        "lane_width":1.2,"initial_offset":0.0,"initial_heading_offset":0.0,
        "cruise_speed":.4,"road_sha256":"example",
        "status":h.SUCCESS,"guard_stop":0,"episode_return":20.0,
        "rmse_centerline_error":.04 if g==h.GROUPS[0] else .05,
    } for g in h.GROUPS for s in h.FINAL_TEST_SEEDS for c in h.LABELS]


class FinalHoldoutTests(unittest.TestCase):
    def test_reserved_protocol(self):
        self.assertEqual(h.FINAL_TEST_SEEDS,tuple(range(90000,90012)))
        self.assertEqual(len(h.cases())*len(h.LABELS),96)
        self.assertFalse(set(FINAL_TEST_SEEDS)&set(VALIDATION_SEEDS))
        self.assertLess(max(FINAL_TEST_SEEDS),TRAIN_SEED_LOW)

    def test_same_road_and_noise_only_heading(self):
        # Test using development seed, never a real holdout simulation.
        a,b=h.HoldoutEnv(task=task()),h.HoldoutEnv(task=task())
        with patch.object(h,"FINAL_TEST_SEEDS",(42,)):
            b.set_noise(True)
            x,i=a.reset(seed=42,options={"case":"random"})
            y,j=b.reset(seed=42,options={"case":"random"})
            self.assertEqual(h.road_hash(a.task.sim),h.road_hash(b.task.sim))
            self.assertEqual(a.task.sim.vehicle.state,b.task.sim.vehicle.state)
            np.testing.assert_array_equal(np.delete(x,HEADING_INDEX),np.delete(y,HEADING_INDEX))
            self.assertAlmostEqual(float(y[HEADING_INDEX]),j["heading_error_deg"]/180,places=6)
            self.assertLessEqual(abs(j["heading_measurement_noise_deg"]),NOISE_LIMIT_DEG)
            x,r,*_=a.step([.01])
            y,q,*_=b.step([.01])
            self.assertEqual(r,q)
            self.assertEqual(a.task.sim.vehicle.state,b.task.sim.vehicle.state)
            self.assertNotEqual(b.errors,[0.,0.])

    def test_noise_stream_reproduces_by_decision_index(self):
        env=h.HoldoutEnv(task=task())
        env.set_noise(True)
        with patch.object(h,"FINAL_TEST_SEEDS",(42,)):
            traces=[]
            for actions in ((0.,0.,0.),(.05,-.1,.15)):
                env.reset(seed=42,options={"case":"random"})
                for a in actions:
                    env.step([a])
                traces.append(env.errors[:])
            self.assertEqual(traces[0],traces[1])
            self.assertEqual(len(traces[0]),4)
            with self.assertRaises(ValueError):
                env.reset(seed=43,options={"case":"random"})

    def test_paired_summary_includes_failures(self):
        rows=fixture()
        target=next(r for r in rows if r["group"]==h.GROUPS[1] and r["controller"]=="flybrain_original")
        target.update(status="guard_stop",guard_stop=1,episode_return=-1.0)
        noise,comp=h.paired_summaries(rows)
        item=next(r for r in noise if r["controller"]=="flybrain_original")
        self.assertEqual(item["reference_successful"],12)
        self.assertEqual(item["comparison_successful"],11)
        self.assertEqual(item["reference_only_successful"],1)
        self.assertEqual(item["both_successful"],11)
        self.assertEqual(item["comparison_guard_stops"],1)
        self.assertAlmostEqual(item["mean_comparison_minus_reference_rmse_both_successful"],.01)
        self.assertAlmostEqual(item["mean_comparison_minus_reference_return_all_pairs"],-21/12)
        self.assertEqual(len(comp),8)

    def test_reject_incomplete_duplicate_or_mismatched_pairs(self):
        rows=fixture()
        for bad in (rows[:-1],rows+[rows[0]], [{**rows[0],"road_sha256":"wrong"},*rows[1:]]):
            with self.assertRaises(ValueError):
                h.paired_summaries(bad)

    def test_mock_pipeline_writes_complete_outputs(self):
        env=h.HoldoutEnv(task=task(max_steps=2))
        brain=FakeBrain()
        with tempfile.TemporaryDirectory() as tmp, patch.object(h,"FINAL_TEST_SEEDS",(42,)):
            out=Path(tmp)
            h.evaluate(env,brain,ZeroPolicy(),ZeroPolicy(),out,{"test_only":True})
            protocol=json.loads((out/"phase89_protocol.json").read_text())
            self.assertEqual(protocol["status"],"complete")
            self.assertEqual(protocol["completed_episodes"],8)
            self.assertEqual(brain.resets,4)
            self.assertEqual(brain.calls,8)
            with (out/"phase89_holdout.csv").open() as f:
                rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),8)
            self.assertTrue(all(r["status"]=="timeout" for r in rows))
            for name in ("phase89_holdout_summary.csv","phase89_paired_noise_effect.csv",
                         "phase89_paired_controller_effect.csv","phase89_clean.png","phase89_noisy.png"):
                self.assertGreater((out/name).stat().st_size,0)
            with self.assertRaises(FileExistsError):
                h.evaluate(env,brain,ZeroPolicy(),ZeroPolicy(),out,{})


if __name__=="__main__":
    unittest.main()

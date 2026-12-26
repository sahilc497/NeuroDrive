import tempfile
import unittest
from pathlib import Path

from backend.rl.neural_decoder import MotorDecoder, fit_motor_decoder, neural_rates, CalibratedBrain
from backend.rl.neural_probes import collect_probe, probe_sequences, summarize_probes


class FakeBrain:
    """Synthetic test double, not a connectome simulation."""
    def __init__(self):
        self.calls=0
        self.resets=0

    def reset(self):
        self.resets+=1

    def steer(self,error):
        self.calls+=1
        return {"left_hz":max(-error,0)*1.5,"right_hz":max(error,0)*1.5,
                "steering":max(-1,min(1,error/100))}


class NeuralDecoderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        brain=FakeBrain()
        cls.rows=[row for seq in probe_sequences() for row in collect_probe(brain,seq)]
        cls.decoder=fit_motor_decoder(cls.rows)

    def test_rate_validation(self):
        self.assertEqual(neural_rates({"left_hz":1,"right_hz":2}),(1,2))
        for bad in ({},{"left_hz":-1,"right_hz":0},{"left_hz":float("nan"),"right_hz":1}):
            with self.assertRaises(ValueError):
                neural_rates(bad)

    def test_symmetric_bounded(self):
        for left,right in [(0,0),(30,0),(0,30),(5,8),(1000,3000)]:
            self.assertLessEqual(abs(self.decoder.predict(left,right)),1)
            self.assertAlmostEqual(self.decoder.predict(left,right),-self.decoder.predict(right,left))
        self.assertEqual(self.decoder.predict(4,4),0)

    def test_no_validation_leak(self):
        changed=[{**r,"teacher_steering":-r["teacher_steering"]} if r["split"]=="validation" else r for r in self.rows]
        self.assertEqual(self.decoder,fit_motor_decoder(changed))

    def test_no_imbalance(self):
        with self.assertRaises(ValueError):
            fit_motor_decoder([{**r,"left_hz":0,"right_hz":0} for r in self.rows])

    def test_save_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"decoder.json"
            self.decoder.save(path)
            self.assertEqual(self.decoder,MotorDecoder.load(path))

    def test_wrapper_calls(self):
        brain=FakeBrain()
        wrapper=CalibratedBrain(brain,self.decoder)
        wrapper.reset()
        self.assertEqual(brain.resets,1)
        out=wrapper.steer(20)
        self.assertEqual(brain.calls,1)
        self.assertEqual(out["raw_steering"],.2)
        self.assertEqual(out["steering"],self.decoder.predict(0,30))

    def test_no_heading_bypass(self):
        class ConstantBrain(FakeBrain):
            def steer(self,error):
                return {"left_hz":1.5,"right_hz":12,"steering":error/100}
        wrapper=CalibratedBrain(ConstantBrain(),self.decoder)
        self.assertEqual(wrapper.steer(-40)["steering"],wrapper.steer(40)["steering"])

    def test_probe_split_and_imitation(self):
        self.assertEqual(len(self.rows),231)
        train={r["sequence"] for r in self.rows if r["split"]=="train"}
        val={r["sequence"] for r in self.rows if r["split"]=="validation"}
        self.assertFalse(train&val)
        rows=[{**r,"calibrated_steering":self.decoder.predict(r["left_hz"],r["right_hz"])} for r in self.rows]
        summaries={(r["split"],r["decoder"]):r for r in summarize_probes(rows)}
        self.assertLess(summaries["validation","calibrated"]["steering_rmse_vs_proportional"],
                        summaries["validation","original"]["steering_rmse_vs_proportional"])


if __name__=="__main__":
    unittest.main()

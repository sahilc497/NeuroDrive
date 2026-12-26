import unittest
import numpy as np
try:
    from fastapi.testclient import TestClient
except (ImportError,RuntimeError):
    TestClient=None
from backend.research_app import create_app
from backend.rl.research_session import ResearchSession,DashboardEnv,SCENARIOS
from backend.rl.stress_suite import StressLaneTask
from backend.rl.residual_control import RESIDUAL_FEATURES
from backend.rl.lane_task import OBSERVATION_NAMES
from test_rl_lane_task import vehicle,geometry


class MockBrain:
    def __init__(self):
        self.calls=0
        self.resets=0
    def reset(self):
        self.resets+=1
    def steer(self,error):
        self.calls+=1
        return {"left_hz":max(-error,0),"right_hz":max(error,0),"steering":.1}


class MockPPO:
    def __init__(self,label):
        self.label=label
    def predict(self,obs,deterministic=True):
        assert deterministic
        expected=len(OBSERVATION_NAMES if self.label=="ppo" else RESIDUAL_FEATURES)
        assert obs.shape==(expected,)
        return np.array([.5],dtype=np.float32),None


def make_session():
    brain=MockBrain()
    session=ResearchSession(env_factory=lambda:DashboardEnv(task=StressLaneTask(vehicle_factory=vehicle,geometry_factory=geometry)),
                            brain_factory=lambda:brain,model_loader=MockPPO)
    return session,brain


class DashboardTests(unittest.TestCase):
    def test_lazy_brain_and_four_modes(self):
        session,brain=make_session()
        self.assertEqual(session.state()["controller"],"proportional")
        self.assertIsNone(session.brain)
        for label in ("proportional","ppo","flybrain_original","flybrain_residual_ppo"):
            state=session.reset(label,"random",60000,False)
            self.assertEqual(state["step"],0)
            count=brain.calls
            state=session.step()
            self.assertEqual(state["step"],1)
            self.assertGreater(state["min_clearance"],0)
            if label.startswith("flybrain"):
                self.assertEqual(brain.calls,count+1)
                self.assertAlmostEqual(state["telemetry"]["base_steering"],.1)
                if label.endswith("residual_ppo"):
                    self.assertAlmostEqual(state["telemetry"]["residual_applied"],.1)
                    self.assertAlmostEqual(state["telemetry"]["steering_command"],.2)
            else:
                self.assertEqual(brain.calls,count)
                self.assertIsNone(state["telemetry"]["left_hz"])

    def test_status_read_not_stimulation(self):
        session,brain=make_session()
        session.reset("flybrain_original","random",60000,False)
        session.step()
        count=brain.calls
        session.state();session.state()
        self.assertEqual(brain.calls,count)
        stopped=session.stop()
        self.assertTrue(stopped["terminal"])
        self.assertEqual(session.step()["step"],stopped["step"])
        self.assertEqual(brain.calls,count)

    def test_noise_and_stress_settings(self):
        session,_=make_session()
        for scenario in ("tight_right_arc","fixed_tight_right_arc"):
            self.assertIn(scenario,SCENARIOS)
            state=session.reset("proportional",scenario,51002,True)
            self.assertTrue(state["noisy"])
            self.assertEqual(state["scenario"],scenario)
            self.assertGreater(state["clearance"],0)
        state=session.step()
        t=state["telemetry"]
        self.assertLessEqual(abs(t["measured_heading_error_deg"]-t["true_heading_error_deg"]),12.00001)

    @unittest.skipIf(TestClient is None,"optional HTTP test client not installed")
    def test_api(self):
        session,_=make_session()
        client=TestClient(create_app(session))
        self.assertEqual(client.get("/").status_code,200)
        self.assertIn("NeuroDrive",client.get("/").text)
        self.assertEqual(len(client.get("/api/options").json()["controllers"]),4)
        self.assertEqual(client.get("/api/state").json()["status"],"ready")
        response=client.post("/api/reset",json={"controller":"flybrain_residual_ppo","scenario":"random","seed":60000})
        self.assertEqual(response.status_code,200,response.text)
        step=client.post("/api/step").json()
        self.assertEqual(step["step"],1)
        self.assertAlmostEqual(step["telemetry"]["residual_applied"],.1)
        self.assertEqual(client.post("/api/reset",json={"seed":90000}).status_code,422)
        self.assertEqual(client.post("/api/stop").json()["status"],"stopped")

    def test_missing_checkpoint_does_not_replace_session(self):
        session,_=make_session()
        session.state()
        def fail(label):
            raise FileNotFoundError("missing model")
        session.model_loader=fail
        with self.assertRaises(FileNotFoundError):
            session.reset("ppo","random",60001,False)
        self.assertEqual(session.state()["controller"],"proportional")


if __name__=="__main__":
    unittest.main()

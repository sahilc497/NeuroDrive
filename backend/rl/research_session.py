"""Interactive, single-session research simulator using the frozen controllers."""
import json
import math
from pathlib import Path
from statistics import mean
from time import perf_counter
import numpy as np

from backend.rl.lane_task import OBSERVATION_NAMES
from backend.rl.stress_suite import StressEvalEnv, stress_roads
from backend.rl.residual_control import RESIDUAL_FEATURES,RESIDUAL_LIMIT,observe_brain,combine_action
from backend.rl.neural_decoder import neural_rates
from backend.simulation.lane_benchmark import ProportionalSteering,benchmark_cases

ROOT=Path(__file__).resolve().parents[2]
CONTROLLERS=("proportional","ppo","flybrain_original","flybrain_residual_ppo")
SCENARIOS={"random":"Randomized road",
           **{c.name:"Stress · "+c.name.replace("_"," ").title() for c in stress_roads()},
           **{"fixed_"+c.name:"Benchmark · "+c.name.replace("_"," ").title() for c in benchmark_cases()}}
STRESS_NAMES={c.name for c in stress_roads()}
TERMINAL={"reached_and_stopped","guard_stop","lane_departure","goal_miss","timeout","stopped","error"}


class DashboardEnv(StressEvalEnv):
    """Reuse the same Phase 8 plant, guard and heading measurement model."""
    def reset(self, *, seed, options):
        if options["case"] in STRESS_NAMES:
            return super().reset(seed=seed,options=options)
        self.rng=np.random.default_rng(int(seed))
        self.errors=[]
        name=options["case"].removeprefix("fixed_")
        obs,info=self.task.reset(np.random.default_rng(seed),name)
        return self._measure(obs,info)


class RecordingBrain:
    """Record the last real response without a second stimulation call."""
    def __init__(self, brain):
        self.brain=brain
        self.reply=None

    def reset(self):
        self.reply=None
        return self.brain.reset()

    def steer(self,error):
        self.reply=self.brain.steer(error)
        return self.reply


def load_brain():
    from backend.brain.adapter import BrainAdapter
    return BrainAdapter()


def load_model(label):
    import torch
    from stable_baselines3 import PPO
    torch.set_num_threads(1)
    if label=="ppo":
        path=ROOT/"results/phase83_ppo_seed7/ppo_final.zip"
        expected=len(OBSERVATION_NAMES)
    elif label=="flybrain_residual_ppo":
        path=ROOT/"results/phase86_hybrid_seed7/hybrid_final.zip"
        config=path.parent/"configuration.json"
        if not config.is_file():
            raise FileNotFoundError("Hybrid configuration not found: "+str(config))
        cfg=json.loads(config.read_text())
        if (cfg.get("observation_features")!=list(RESIDUAL_FEATURES) or
            cfg.get("residual_limit")!=RESIDUAL_LIMIT or
            cfg.get("base_controller")!="original FlyBrain"):
            raise ValueError("Incompatible hybrid configuration")
        expected=len(RESIDUAL_FEATURES)
    else:
        raise ValueError("unknown model")
    if not path.is_file():
        raise FileNotFoundError("Trained checkpoint not found: "+str(path))
    # Only load the known project-generated checkpoints, not arbitrary uploads.
    model=PPO.load(str(path),device="cpu")
    if model.observation_space.shape!=(expected,) or model.action_space.shape!=(1,):
        raise ValueError("Checkpoint shape mismatch")
    return model


class ResearchSession:
    """All API calls must be serialized by the application's lock."""
    def __init__(self,*,env_factory=DashboardEnv,brain_factory=load_brain,model_loader=load_model):
        self.env_factory=env_factory
        self.brain_factory=brain_factory
        self.model_loader=model_loader
        self.env=None
        self.brain=None
        self.models={}
        self.baseline=ProportionalSteering()
        self.status="ready"
        self.error=None

    def ensure(self):
        if self.env is None:
            self.reset("proportional","random",60000,False)

    def reset(self,controller,scenario,seed,noisy):
        if controller not in CONTROLLERS or scenario not in SCENARIOS:
            raise ValueError("unknown controller or scenario")
        if not 0<=seed<90000:
            raise ValueError("dashboard seeds must be below 90000; final test range reserved")
        if controller in ("ppo","flybrain_residual_ppo") and controller not in self.models:
            self.models[controller]=self.model_loader(controller)
        candidate=self.env_factory()
        candidate.set_noise(noisy)
        obs,info=candidate.reset(seed=seed,options={"case":scenario})
        if controller.startswith("flybrain"):
            if self.brain is None:
                self.brain=RecordingBrain(self.brain_factory())
            try:
                self.brain.reset()
            except Exception:
                # An unsuccessful reset may change shared neural state.
                self.status="error"
                raise
        if self.env is not None:
            self.env.close()
        self.env,self.obs,self.info=candidate,obs,info
        self.controller,self.scenario,self.seed,self.noisy=controller,scenario,seed,bool(noisy)
        self.status="ready"
        self.error=None
        self.last={}
        self.actions_ms=[]
        return self.state()

    def step(self):
        self.ensure()
        if self.status in TERMINAL:
            return self.state()
        try:
            start=perf_counter()
            self.last={"base_steering":None,"residual_requested":None,
                       "residual_applied":None,"left_hz":None,"right_hz":None}
            if self.controller=="proportional":
                command=self.baseline.steer(self.info["heading_error_deg"])["steering"]
            elif self.controller=="ppo":
                action,_=self.models["ppo"].predict(self.obs,deterministic=True)
                command=float(np.asarray(action).reshape(-1)[0])
            else:
                decision=observe_brain(self.brain,self.obs,self.info)
                command=decision.base
                left,right=neural_rates(self.brain.reply)
                self.last.update(base_steering=decision.base,left_hz=left,right_hz=right)
                if self.controller=="flybrain_residual_ppo":
                    action,_=self.models[self.controller].predict(decision.observation,deterministic=True)
                    command,requested,applied=combine_action(decision,action)
                    self.last.update(residual_requested=requested,residual_applied=applied)
            if not math.isfinite(command) or abs(command)>1:
                raise ValueError("invalid steering command")
            self.last["steering_command"]=float(command)
            self.last["action_latency_ms"]=(perf_counter()-start)*1000
            self.last["measured_heading_error_deg"]=float(self.info["heading_error_deg"])
            self.last["true_heading_error_deg"]=float(self.info["true_heading_error_deg"])
            self.actions_ms.append(self.last["action_latency_ms"])
            self.obs,_,terminated,truncated,self.info=self.env.step(np.array([command],dtype=np.float32))
            self.status=self.info["status"] if terminated or truncated else "running"
            return self.state()
        except Exception as error:
            self.status="error"
            self.error=str(error)
            raise

    def stop(self):
        self.ensure()
        if self.status not in TERMINAL:
            self.status="stopped"
        return self.state()

    def state(self):
        self.ensure()
        sim=self.env.task.sim
        vehicle=sim.vehicle
        pose=vehicle.state
        hist=sim.history
        distances=[r["centerline_distance"] for r in hist]
        left,right=sim.road.boundaries()
        goal_distance=math.hypot(pose.x-sim.goal.x,pose.y-sim.goal.y)
        return {
            "controller":self.controller,"scenario":self.scenario,"road_type":self.info["scenario"],
            "seed":self.seed,"noisy":self.noisy,"status":self.status,"error":self.error,
            "terminal":self.status in TERMINAL,"step":int(sim.steps),
            "max_steps":int(sim.max_steps),"simulated_time":float(vehicle.accepted_steps*sim.dt),
            "speed":float(pose.speed),"heading":float(pose.heading),
            "wheel_angle":float(pose.steering_deg),"goal_distance":goal_distance,
            "rmse":math.sqrt(mean(d*d for d in distances)),
            "lateral_offset":float(hist[-1]["lateral_offset"]),
            "clearance":float(vehicle.last_clearance),"min_clearance":float(vehicle.min_clearance),
            "guard_brake_steps":int(vehicle.brake_steps),"guard_rejected_steps":int(vehicle.rejected_steps),
            "guard_stop":bool(vehicle.guard_stop),"episode_return":float(self.info["episode_return"]),
            "lane_width":float(sim.road.lane_width),"mean_latency_ms":mean(self.actions_ms) if self.actions_ms else None,
            "telemetry":dict(self.last),
            "road":{"left":left,"right":right,"center":sim.road.points,
                    "goal":[sim.goal.x,sim.goal.y],"body":vehicle.guard.corners(pose),
                    "trace":[[r["x"],r["y"]] for r in hist]},
            "error_trace":[[r["step"],r["lateral_offset"]] for r in hist],
        }

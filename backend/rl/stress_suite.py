"""Predeclared development stress cases with paired heading-noise conditions.

Only the steering observation of lookahead heading error is perturbed.
The plant, speed policy, true road geometry, reward and independent guard
remain unchanged. Other observation features are still idealized.
"""
from dataclasses import dataclass
import math
import numpy as np
from backend.rl.lane_task import LaneSteeringTask, OBSERVATION_NAMES
from backend.rl.ppo_protocol import EvaluationCase
from backend.simulation.lane_benchmark import BenchmarkCase, BenchmarkFollower, straight, arc, s_road

NOISE_SIGMA_DEG = 6.0
NOISE_LIMIT_DEG = 12.0
STRESS_SEEDS = (51000,51001,51002,51003)
HEADING_INDEX = OBSERVATION_NAMES.index("heading_error_to_lookahead_over_180")


def stress_roads():
    return [
        BenchmarkCase("narrow_angled_straight",straight(7.6,24,.85),-.16,12,.43),
        BenchmarkCase("tight_left_arc",arc(2.6,100,.95,-1),.13,10,.42),
        BenchmarkCase("tight_right_arc",arc(2.3,105,.95,1),-.14,-8,.40),
        BenchmarkCase("sharper_fast_s",s_road(6.7,-3.2,.90),.12,10,.48),
    ]


def stress_cases():
    return [
        EvaluationCase(group,seed,road.name)
        for group in ("stress_clean","stress_heading_noise")
        for seed,road in zip(STRESS_SEEDS,stress_roads())
    ]


class StressLaneTask(LaneSteeringTask):
    """Same task step implementation; only the reset case selection differs."""
    def reset_stress(self, case):
        sim = BenchmarkFollower(case,self.adapter,self.vehicle_factory(),self.geometry_factory())
        sim.max_steps = self.max_steps
        self.case,self.sim = case,sim
        self.previous_action=0.0
        self.episode_return=0.0
        self.done=False
        return self.observation(),self.info({})


class StressEvalEnv:
    """Minimal evaluation adapter compatible with Phase 8 paired protocol."""
    def __init__(self, *, task=None):
        self.task=task if task is not None else StressLaneTask()
        self.noise=False
        self.rng=None
        self.errors=[]

    def set_noise(self, enabled):
        self.noise=bool(enabled)

    def _measure(self, obs, info):
        obs=np.asarray(obs,dtype=np.float32).copy()
        info=dict(info)
        true_error=float(info["heading_error_deg"])
        perturbation=(float(np.clip(self.rng.normal(0,NOISE_SIGMA_DEG),
                                    -NOISE_LIMIT_DEG,NOISE_LIMIT_DEG))
                      if self.noise else 0.0)
        self.errors.append(perturbation)
        measured=(true_error+perturbation+180.0)%360.0-180.0
        obs[HEADING_INDEX]=measured/180.0
        info["true_heading_error_deg"]=true_error
        info["heading_error_deg"]=measured
        info["heading_measurement_noise_deg"]=perturbation
        return obs,info

    def reset(self, *, seed, options):
        cases={case.name:case for case in stress_roads()}
        name=options.get("case")
        if name not in cases:
            raise ValueError("unknown stress road: "+str(name))
        self.rng=np.random.default_rng(int(seed))
        self.errors=[]
        obs,info=self.task.reset_stress(cases[name])
        return self._measure(obs,info)

    def step(self, action):
        obs,reward,terminated,truncated,info=self.task.step(action)
        # The terminal observation is never used for another action.
        if not (terminated or truncated):
            obs,info=self._measure(obs,info)
        return obs,reward,terminated,truncated,info

    def close(self):
        pass

    def check_initial_clearances(self):
        """Fail explicitly if actual vehicle geometry cannot initialize a case."""
        state=self.noise
        self.set_noise(False)
        result=[]
        try:
            for case,seed in zip(stress_roads(),STRESS_SEEDS):
                _,info=self.reset(seed=seed,options={"case":case.name})
                clearance=float(info["body_clearance_lower_bound"])
                if not math.isfinite(clearance) or clearance<=0:
                    raise ValueError("invalid initial clearance for "+case.name)
                result.append((case.name,clearance))
        finally:
            self.set_noise(state)
        return result

"""Frozen FlyBrain steering with a bounded learned residual.

The biological adapter is called once per decision. Its original steering
is the reference, and the residual policy receives current road/vehicle
features plus measured neural activity. No surrogate is used.
"""
from dataclasses import dataclass
import math
import numpy as np
from backend.rl.neural_decoder import neural_rates
from backend.rl.lane_task import OBSERVATION_NAMES

RESIDUAL_LIMIT = 0.20
RESIDUAL_FEATURES = OBSERVATION_NAMES + (
    "original_flybrain_steering",
    "left_firing_rate_over_rate_plus_50",
    "right_firing_rate_over_rate_plus_50",
)


@dataclass(frozen=True)
class NeuralDecision:
    observation: np.ndarray
    base: float


def observe_brain(brain, obs, info):
    """Make exactly one original, stateful BrainAdapter call."""
    a = np.asarray(obs, dtype=np.float32)
    if a.shape != (len(OBSERVATION_NAMES),) or not np.all(np.isfinite(a)):
        raise ValueError("invalid base observation")
    reply = brain.steer(info["heading_error_deg"])
    left, right = neural_rates(reply)
    value = float(reply["steering"])
    if not math.isfinite(value):
        raise ValueError("invalid original neural steering")
    base = float(np.clip(value, -1.0, 1.0))
    augmented = np.concatenate((a, np.array(
        [base, left/(left+50.0), right/(right+50.0)], dtype=np.float32)))
    return NeuralDecision(augmented, base)


def combine_action(decision, residual):
    """The actual correction is at most 0.20, including after clipping."""
    a = np.asarray(residual, dtype=np.float64)
    if a.shape != (1,) or not np.all(np.isfinite(a)):
        raise ValueError("residual must be a finite shape-(1,) action")
    if abs(a[0]) > 1.0:
        raise ValueError("residual must be in [-1,1]")
    requested = float(a[0])*RESIDUAL_LIMIT
    command = float(np.clip(decision.base + requested, -1.0, 1.0))
    return command, requested, command-decision.base


class ResidualEpisode:
    """Reusable stateful decision cache; works with either Gym or a test env."""
    def __init__(self, env, brain):
        self.env, self.brain = env, brain
        self.decision = None

    def reset(self, *, seed=None, options=None):
        self.brain.reset()
        obs, info = self.env.reset(seed=seed, options=options)
        self.decision = observe_brain(self.brain, obs, info)
        return self.decision.observation, info

    def step(self, action):
        if self.decision is None:
            raise RuntimeError("reset residual episode before step")
        command, requested, applied = combine_action(self.decision, action)
        base = self.decision.base
        self.decision = None
        obs, reward, terminated, truncated, info = self.env.step(
            np.array([command], dtype=np.float32))
        info = {**info, "flybrain_steering":base, "residual_requested":requested,
                "residual_applied":applied, "combined_steering":command}
        if terminated:
            # No further action/brain call needed on a truly terminal state.
            augmented = np.concatenate((obs, np.zeros(3, dtype=np.float32)))
        else:
            # Time-limit truncation retains valid terminal features for PPO
            # bootstrapping; the cached decision is never executed on timeout.
            next_decision = observe_brain(self.brain, obs, info)
            augmented = next_decision.observation
            if not truncated:
                self.decision = next_decision
        return augmented, reward, terminated, truncated, info


class ResidualSelector:
    """Evaluation path: input construction and action selection in one callback."""
    def __init__(self, brain, model):
        self.brain, self.model = brain, model
        self.applied = []

    def reset(self):
        self.brain.reset()
        self.applied = []

    def choose(self, obs, info):
        decision = observe_brain(self.brain, obs, info)
        action, _ = self.model.predict(decision.observation, deterministic=True)
        command, _, applied = combine_action(decision, action)
        self.applied.append(abs(applied))
        return [command]

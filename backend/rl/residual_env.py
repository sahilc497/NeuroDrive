"""Gymnasium wrapper; unchanged lane task rewards and guard."""
import gymnasium as gym
from gymnasium import spaces
import numpy as np
from backend.rl.residual_control import ResidualEpisode, RESIDUAL_FEATURES


class ResidualLaneEnv(gym.Wrapper):
    def __init__(self, env, brain):
        super().__init__(env)
        self.episode = ResidualEpisode(env, brain)
        self.observation_space = spaces.Box(-1.0, 1.0,
            shape=(len(RESIDUAL_FEATURES),), dtype=np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        return self.episode.reset(seed=seed, options=options)

    def step(self, action):
        return self.episode.step(action)

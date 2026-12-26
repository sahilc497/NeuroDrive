"""Gymnasium adapter for the NeuroDrive guarded steering task."""
import gymnasium as gym
from gymnasium import spaces
import numpy as np

from backend.rl.lane_task import LaneSteeringTask


class NeuroDriveLaneEnv(gym.Env):
    """Headless continuous-control environment. No FlyBrain dependency."""
    metadata = {"render_modes": []}

    def __init__(self, *, max_steps=180, **task_kwargs):
        super().__init__()
        self.task = LaneSteeringTask(max_steps=max_steps, **task_kwargs)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)
        self.observation_space = spaces.Box(
            -1.0, 1.0, shape=(self.task.observation_size,), dtype=np.float32)
        self.render_mode = None

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = {} if options is None else options
        return self.task.reset(self.np_random, options.get("case"))

    def step(self, action):
        return self.task.step(action)

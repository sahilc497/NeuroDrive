import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path.home() / "flybrain"))

from flyenv import FlyBrain


class BrainAdapter:

    def __init__(self):
        self.brain = FlyBrain()

        self.left = self.brain.group("^LAL018$", side="L")
        self.right = self.brain.group("^LAL018$", side="R")

        self.reset()

    def reset(self, seed=42):
        self.brain.reset(seed=seed)

    def steer(self, error):

        rate = min(150, max(60, abs(error) * 2.5))

        if abs(error) < 4:
            stimulus = {self.left: 0, self.right: 0}
            rate = 0
        elif error > 0:
            stimulus = {self.right: rate}
        else:
            stimulus = {self.left: rate}

        start = time.perf_counter()

        activity = self.brain.step(stimulus, ms=300)

        left = float(activity["turnL"])
        right = float(activity["turnR"])

        steering = max(-1, min(1, (right - left) / 50))

        return {
            "steering": steering,
            "left_hz": left,
            "right_hz": right,
            "stimulation_hz": rate,
            "active_neurons": int(self.brain.n_active),
            "latency_ms": (time.perf_counter() - start) * 1000
        }
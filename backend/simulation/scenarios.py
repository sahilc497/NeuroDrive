"""Static test environments for the NeuroDrive simulator."""
import math
import random

SCENARIOS = {
    "single": [(2.0, 2.0, 0.65)],
    "multiple": [(1.5, 1.5, 0.45), (2.8, 2.0, 0.50), (2.0, 3.1, 0.40)],
    "corridor": [(1.0, 2.0, 0.50), (2.0, 1.0, 0.50), (3.0, 3.0, 0.50)],
}


def random_obstacles(count=3, seed=42):
    """Generate reproducible, separated circles away from start and goal."""
    if not isinstance(count, int) or count < 0:
        raise ValueError("count must be a non-negative integer")
    if count == 0:
        return []
    rng = random.Random(seed)
    obstacles = []
    for _ in range(200):
        x = rng.uniform(0.8, 3.2)
        y = rng.uniform(0.8, 3.2)
        radius = rng.uniform(0.30, 0.60)
        if math.hypot(x, y) < radius + 0.55:
            continue
        if math.hypot(x - 4, y - 4) < radius + 0.55:
            continue
        if all(math.hypot(x - ox, y - oy) > radius + other_radius + 0.4
               for ox, oy, other_radius in obstacles):
            obstacles.append((x, y, radius))
            if len(obstacles) == count:
                return obstacles
    raise ValueError("Unable to generate requested environment")

# Moving circles: x1, y1, x2, y2, radius, period (steps), phase (steps).
SCENARIOS["dynamic"] = [(2.8, 2.7, 0.35)]
MOVING_SCENARIOS = {
    "dynamic": [(0.65, 1.8, 3.2, 1.8, 0.35, 48, 0)],
}

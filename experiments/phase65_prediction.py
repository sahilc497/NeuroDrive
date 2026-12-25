import csv
import math
import time
from pathlib import Path

from backend.brain.adapter import BrainAdapter
from backend.simulation.world import Simulation

HORIZONS = [3, 5, 8, 12, 16]

SCENARIOS = {
    "fast": [
        (0.65, 1.8, 3.2, 1.8, 0.35, 24, 0)
    ],
    "shifted": [
        (0.65, 1.8, 3.2, 1.8, 0.35, 48, 16)
    ]
}

brain = BrainAdapter()
sim = Simulation(brain)

results = []

for horizon in HORIZONS:

    print(f"\n===== HORIZON {horizon} =====", flush=True)

    for name, obstacles in SCENARIOS.items():

        sim.prediction_steps = horizon
        sim.obstacles = [(2.8, 2.7, 0.35)]
        sim.moving_obstacles = list(obstacles)
        sim.reset()

        start = time.perf_counter()

        while sim.status in ("ready", "running"):
            sim.step()

        path_length = sum(
            math.dist(a, b)
            for a, b in zip(
                sim.trajectory,
                sim.trajectory[1:]
            )
        )

        result = {
            "horizon": horizon,
            "prediction_seconds": round(horizon * sim.dt, 2),
            "scenario": name,
            "status": sim.status,
            "steps": sim.steps,
            "yield_steps": sim.yield_steps,
            "final_distance": round(sim.distance(), 3),
            "path_length": round(path_length, 3),
            "wall_time": round(
                time.perf_counter() - start, 2
            )
        }

        results.append(result)

        print(
            f"{name} | {sim.status} | "
            f"steps={sim.steps} | "
            f"distance={sim.distance():.3f} | "
            f"yield={sim.yield_steps}",
            flush=True
        )

output = Path.home() / "neurodrive/results/phase65_prediction.csv"
output.parent.mkdir(parents=True, exist_ok=True)

with output.open("w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=results[0].keys()
    )
    writer.writeheader()
    writer.writerows(results)

print("\n===== RESULTS =====")

for horizon in HORIZONS:
    runs = [r for r in results if r["horizon"] == horizon]
    success = sum(r["status"] == "reached" for r in runs)
    print(f"Horizon {horizon}: {success}/{len(runs)} reached")

print(f"\nSaved: {output}")

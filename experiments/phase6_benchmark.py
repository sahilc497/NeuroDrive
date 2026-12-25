import sys
import csv
import math
import time

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from backend.brain.adapter import BrainAdapter
from backend.simulation.world import Simulation
from backend.simulation.scenarios import (
    SCENARIOS,
    random_obstacles
)

brain = BrainAdapter()
sim = Simulation(brain)

scenarios = {
    **SCENARIOS,
    "random_42": random_obstacles(3, seed=42),
    "random_43": random_obstacles(3, seed=43)
}

results = []

fig, axes = plt.subplots(2, 3, figsize=(16, 10))

axes = axes.flatten()

for index, (name, obstacles) in enumerate(scenarios.items()):

    print(f"\nTesting scenario: {name}", flush=True)

    sim.obstacles = obstacles
    sim.reset()

    start = time.perf_counter()

    while sim.status in ("ready", "running"):
        sim.step()

    elapsed = time.perf_counter() - start

    path_length = sum(
        math.dist(a, b)
        for a, b in zip(
            sim.trajectory,
            sim.trajectory[1:]
        )
    )

    result = {
        "scenario": name,
        "status": sim.status,
        "obstacles": len(obstacles),
        "steps": sim.steps,
        "final_distance": round(sim.distance(), 3),
        "path_length": round(path_length, 3),
        "wall_time_seconds": round(elapsed, 3)
    }

    results.append(result)

    print(result, flush=True)

    ax = axes[index]

    xs, ys = zip(*sim.trajectory)

    ax.plot(xs, ys, color="blue")

    for x, y, r in obstacles:

        ax.add_patch(
            plt.Circle(
                (x, y),
                r,
                color="red",
                alpha=0.4
            )
        )

    ax.scatter(0, 0, color="green")
    ax.scatter(4, 4, color="red")
    ax.scatter(sim.x, sim.y, color="orange")

    ax.set_title(f"{name}: {sim.status}")
    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.grid()

axes[-1].axis("off")

output = ROOT / "results"
output.mkdir(exist_ok=True)

plt.tight_layout()

plt.savefig(
    output / "phase6_maps.png",
    dpi=150
)

with open(
    output / "phase6_benchmark.csv",
    "w",
    newline=""
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=list(results[0])
    )

    writer.writeheader()
    writer.writerows(results)

successes = sum(
    r["status"] == "reached"
    for r in results
)

print("\n--- BENCHMARK SUMMARY ---")
print(f"Successes: {successes}/{len(results)}")
print(f"Success rate: {successes / len(results) * 100:.1f}%")
print("Results saved in results/")
import csv
import math
import time
from pathlib import Path
from statistics import mean

from backend.brain.adapter import BrainAdapter
from backend.simulation.world import Simulation

SCENARIOS = {
    "standard": [
        (0.65, 1.8, 3.2, 1.8, 0.35, 48, 0)
    ],
    "slow": [
        (0.65, 1.8, 3.2, 1.8, 0.35, 72, 0)
    ],
    "fast": [
        (0.65, 1.8, 3.2, 1.8, 0.35, 24, 0)
    ],
    "shifted": [
        (0.65, 1.8, 3.2, 1.8, 0.35, 48, 16)
    ],
    "multiple_moving": [
        (0.65, 1.8, 3.2, 1.8, 0.35, 48, 0),
        (1.1, 3.35, 3.3, 3.35, 0.28, 64, 12)
    ],
}


def swept_clearance(start, end, before, after, radius):
    minimum = float("inf")

    for (ox, oy, r), (nx, ny, _) in zip(before, after):
        rx = start[0] - ox
        ry = start[1] - oy

        dx = end[0] - nx - rx
        dy = end[1] - ny - ry

        length = dx * dx + dy * dy

        t = 0 if length == 0 else (
            -(rx * dx + ry * dy) / length
        )

        t = max(0, min(1, t))

        clearance = math.hypot(
            rx + t * dx,
            ry + t * dy
        ) - r - radius

        minimum = min(minimum, clearance)

    return minimum


brain = BrainAdapter()
sim = Simulation(brain)

results = []

for name, moving in SCENARIOS.items():

    sim.obstacles = [(2.8, 2.7, 0.35)]
    sim.moving_obstacles = list(moving)
    sim.reset()

    latencies = []
    clearance = float("inf")
    start_time = time.perf_counter()

    print(f"\nTesting: {name}", flush=True)

    while sim.status in ("ready", "running"):

        before = sim.current_obstacles()
        previous = (sim.x, sim.y)
        previous_steps = sim.steps
        previous_neural = sim.neural

        sim.step()

        if sim.neural is not None:
            if sim.neural is not previous_neural:
                latencies.append(sim.neural["latency_ms"])

        if sim.steps > previous_steps:
            clearance = min(
                clearance,
                swept_clearance(
                    previous,
                    (sim.x, sim.y),
                    before,
                    sim.current_obstacles(),
                    sim.radius
                )
            )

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
        "steps": sim.steps,
        "yield_steps": sim.yield_steps,
        "final_distance": round(sim.distance(), 3),
        "path_length": round(path_length, 3),
        "min_clearance": (
            round(clearance, 3)
            if math.isfinite(clearance) else None
        ),
        "mean_latency_ms": (
            round(mean(latencies), 2)
            if latencies else 0
        ),
        "wall_time_seconds": round(
            time.perf_counter() - start_time, 3
        )
    }

    results.append(result)

    for key, value in result.items():
        print(f"{key}: {value}")

output = Path.home() / "neurodrive/results/phase63_dynamic_benchmark.csv"
output.parent.mkdir(parents=True, exist_ok=True)

with output.open("w", newline="") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=results[0].keys()
    )
    writer.writeheader()
    writer.writerows(results)

reached = sum(r["status"] == "reached" for r in results)
stopped = sum(r["status"] == "safety_stop" for r in results)

print("\n===== BENCHMARK SUMMARY =====")
print(f"Successful runs: {reached}/{len(results)}")
print(f"Success rate: {100 * reached / len(results):.1f}%")
print(f"Safety stops: {stopped}")
print(f"Results saved: {output}")

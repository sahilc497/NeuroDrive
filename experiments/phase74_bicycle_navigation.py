import csv
import math
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from backend.brain.adapter import BrainAdapter
from backend.simulation.bicycle_world import BicycleNavigation
from backend.simulation.scenarios import SCENARIOS


scenarios = {
    "empty": [],
    "single": SCENARIOS["single"],
    "multiple": SCENARIOS["multiple"],
    "corridor": SCENARIOS["corridor"]
}

brain = BrainAdapter()
results = []

fig, axes = plt.subplots(2, 2, figsize=(11, 10))

for ax, (name, obstacles) in zip(
    axes.flat,
    scenarios.items()
):

    print(f"\nTesting: {name}", flush=True)

    start = time.perf_counter()

    sim = BicycleNavigation(brain, obstacles)

    latencies = []

    while sim.status in ("ready", "running"):

        previous = sim.neural

        s = sim.step()

        if sim.neural is not None and sim.neural is not previous:
            latencies.append(sim.neural.get("latency_ms", 0))

        if s["steps"] % 10 == 0 or s["status"] != "running":

            print(
                f"Step {s['steps']} | "
                f"Distance {s['distance']:.3f} | "
                f"Speed {s['speed']:.3f} | "
                f"Status {s['status']}"
            )

    s = sim.state()

    clearance = s["clearance_lower_bound"]

    result = {
        "scenario": name,
        "status": s["status"],
        "steps": s["steps"],
        "final_distance": round(s["distance"], 3),
        "final_speed": round(s["speed"], 6),
        "sampled_path_length": round(
            sum(
                math.dist(a, b)
                for a, b in zip(
                    s["trajectory"],
                    s["trajectory"][1:]
                )
            ),
            3
        ),
        "clearance_lower_bound": (
            round(clearance, 3)
            if clearance is not None
            else ""
        ),
        "guard_brake_steps": s["brake_steps"],
        "mean_latency_ms": (
            round(sum(latencies) / len(latencies), 2)
            if latencies else ""
        ),
        "wall_time_seconds": round(
            time.perf_counter() - start,
            3
        )
    }

    results.append(result)

    for x, y, radius in obstacles:
        ax.add_patch(
            plt.Circle(
                (x, y), radius,
                color="red", alpha=0.35
            )
        )

    if s["planned_route"]:

        px, py = zip(*s["planned_route"])

        ax.plot(
            px, py,
            "--",
            color="gray",
            label="A* plan"
        )

    tx, ty = zip(*s["trajectory"])

    ax.plot(
        tx, ty,
        color="blue",
        label="Bicycle trajectory"
    )

    ax.scatter(0, 0, color="green", label="Start")

    ax.scatter(*s["goal"], color="red", label="Goal")

    ax.scatter(s["x"], s["y"], color="orange", label="Final")

    ax.set_title(f"{name}: {s['status']}")

    ax.set_aspect("equal", adjustable="datalim")

    ax.invert_yaxis()

    ax.grid(alpha=0.3)

    ax.legend(fontsize=8)

output = Path.home() / "neurodrive/results"

output.mkdir(parents=True, exist_ok=True)

fig.tight_layout()

fig.savefig(
    output / "phase74_bicycle_navigation.png",
    dpi=150
)

plt.close(fig)

with (output / "phase74_bicycle_navigation.csv").open(
    "w", newline=""
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=results[0].keys()
    )

    writer.writeheader()
    writer.writerows(results)

print("\n===== SUMMARY =====")

print(
    "Reached:",
    sum(r["status"] == "reached" for r in results),
    "/",
    len(results)
)

print("Results saved.")

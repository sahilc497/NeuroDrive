import csv
import math
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from backend.brain.adapter import BrainAdapter
from backend.simulation.bicycle_world import BicycleNavigation


SCENARIOS = {
    "standard": [(0.65, 1.8, 3.2, 1.8, 0.35, 48, 0)],
    "slow": [(0.65, 1.8, 3.2, 1.8, 0.35, 72, 0)],
    "fast": [(0.65, 1.8, 3.2, 1.8, 0.35, 24, 0)],
    "shifted": [(0.65, 1.8, 3.2, 1.8, 0.35, 48, 16)],

    "multiple_moving": [
        (0.65, 1.8, 3.2, 1.8, 0.35, 48, 0),
        (1.1, 3.35, 3.3, 3.35, 0.28, 64, 12)
    ],

    "new_phase": [(0.65, 1.8, 3.2, 1.8, 0.35, 48, 7)],
    "new_speed": [(0.65, 1.8, 3.2, 1.8, 0.35, 34, 9)],
    "diagonal": [(0.7, 0.9, 3.4, 1.8, 0.35, 50, 0)],
    "vertical": [(1.6, 0.7, 1.6, 3.3, 0.35, 56, 8)],
    "larger_obstacle": [(0.65, 1.7, 3.2, 1.7, 0.45, 60, 11)],

    "two_crossing": [
        (0.65, 1.55, 3.2, 1.55, 0.35, 36, 5),
        (1.1, 3.4, 3.3, 3.4, 0.28, 52, 22)
    ]
}

brain = BrainAdapter()

results = []

fig, axes = plt.subplots(3, 4, figsize=(18, 15))

for ax, (name, moving) in zip(
    axes.flat,
    SCENARIOS.items()
):

    print(f"\nTesting: {name}", flush=True)

    begin = time.perf_counter()

    sim = BicycleNavigation(
        brain,
        obstacles=[(2.8, 2.7, 0.35)],
        moving_obstacles=moving
    )

    latencies = []

    while sim.status in ("ready", "running"):

        previous = sim.neural

        s = sim.step()

        if sim.neural is not None and sim.neural is not previous:

            latency = sim.neural.get("latency_ms")

            if latency is not None:
                latencies.append(latency)

        if s["steps"] % 10 == 0 or s["status"] != "running":

            print(
                f"Step {s['steps']} | "
                f"Distance {s['distance']:.3f} | "
                f"Speed {s['speed']:.3f} | "
                f"Status {s['status']}",
                flush=True
            )

    s = sim.state()

    clearance = s["clearance_lower_bound"]

    result = {
        "scenario": name,
        "status": s["status"],
        "steps": s["steps"],
        "final_distance": round(s["distance"], 3),
        "final_speed": round(s["speed"], 6),

        "path_length": round(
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
            time.perf_counter() - begin, 3
        )
    }

    results.append(result)

    for x, y, radius in s["static_obstacles"]:

        ax.add_patch(
            plt.Circle(
                (x, y), radius,
                color="red", alpha=0.35
            )
        )

    for x1, y1, x2, y2, radius, period, phase in moving:

        ax.plot(
            [x1, x2],
            [y1, y2],
            "--",
            color="orange",
            alpha=0.7
        )

    for x, y, radius in s["moving_obstacles"]:

        ax.add_patch(
            plt.Circle(
                (x, y), radius,
                color="orange", alpha=0.5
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

    ax.plot(tx, ty, color="blue", label="Trajectory")

    ax.scatter(0, 0, color="green")
    ax.scatter(*s["goal"], color="red")

    ax.set_title(f"{name}: {s['status']}")
    ax.set_aspect("equal", adjustable="datalim")
    ax.invert_yaxis()
    ax.grid(alpha=0.3)

    print(result)

axes.flat[-1].axis("off")

fig.tight_layout()

output = Path.home() / "neurodrive/results"
output.mkdir(parents=True, exist_ok=True)

fig.savefig(
    output / "phase79_dynamic_bicycle.png",
    dpi=150
)

plt.close(fig)

with (output / "phase79_dynamic_bicycle.csv").open(
    "w", newline=""
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=results[0].keys()
    )

    writer.writeheader()
    writer.writerows(results)

reached = sum(
    result["status"] == "reached"
    for result in results
)

print("\n===== BENCHMARK SUMMARY =====")
print(f"Reached: {reached}/{len(results)}")
print(f"Success rate: {100 * reached / len(results):.1f}%")
print("Results saved.")

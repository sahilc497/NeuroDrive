"""Benchmark neural lane tracking with the actual configured FlyBrain adapter."""
import csv
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from backend.brain.adapter import BrainAdapter
from backend.simulation.vehicle import BicycleVehicle
from backend.simulation.road import make_road
from backend.simulation.lane_controller import NeuralLaneFollower


def main():
    scenarios = [
        ("straight_center", "straight", 0.0),
        ("curve_center", "curve", 0.0),
        ("s_curve_center", "s_curve", 0.0),
        ("straight_left_offset", "straight", -0.25),
        ("straight_right_offset", "straight", 0.25),
    ]
    output = Path(__file__).resolve().parents[1] / "results"
    output.mkdir(parents=True, exist_ok=True)
    brain = BrainAdapter()
    results, traces = [], []
    fig, axes = plt.subplots(len(scenarios), 2, figsize=(12, 15),
                             constrained_layout=True)

    for i, (name, road_name, offset) in enumerate(scenarios):
        road = make_road(road_name)
        sim = NeuralLaneFollower(road, brain, BicycleVehicle(), initial_offset=offset)
        print(f"\n===== {name} =====", flush=True)
        start = time.perf_counter()
        while sim.status in ("ready", "running"):
            state = sim.step()
            if sim.steps % 10 == 0 or sim.status != "running":
                sample = sim.history[-1]
                print(f"Step {sim.steps:03d} | station {sample['station']:.2f} "
                      f"| lateral {sample['lateral_offset']:+.3f} "
                      f"| speed {state.speed:.3f} | {sim.status}", flush=True)

        result = {"scenario": name, **sim.metrics(),
                  "wall_time_seconds": round(time.perf_counter() - start, 3)}
        results.append(result)
        traces.extend({"scenario": name, **row} for row in sim.history)

        ax, error_ax = axes[i]
        left, right = road.boundaries()
        ax.fill(*zip(*(left + right[::-1])), color="#dce3e9")
        ax.plot(*zip(*left), color="#344054", lw=1.3)
        ax.plot(*zip(*right), color="#344054", lw=1.3)
        ax.plot(*zip(*road.points), "--", color="#64748b", lw=1.2)
        ax.plot([p["x"] for p in sim.history], [p["y"] for p in sim.history],
                color="#007f99", lw=1.8)
        ax.scatter(sim.history[0]["x"], sim.history[0]["y"], color="green", s=32)
        ax.scatter(sim.goal.x, sim.goal.y, color="red", marker="x", s=45)
        ax.scatter(sim.history[-1]["x"], sim.history[-1]["y"], color="orange", s=30)
        ax.set_title(f"{name} | {sim.status.replace('_', ' ')}")
        ax.set_aspect("equal", adjustable="box")
        ax.invert_yaxis()
        ax.grid(alpha=0.2)
        ax.set_xlabel("x (units)")
        ax.set_ylabel("y (units)")

        error_ax.plot([p["time"] for p in sim.history],
                      [p["lateral_offset"] for p in sim.history], color="#007f99")
        half = road.lane_width / 2
        error_ax.axhline(half, color="#b45309", linestyle="--", lw=1)
        error_ax.axhline(-half, color="#b45309", linestyle="--", lw=1)
        error_ax.axhline(0, color="#64748b", lw=0.8)
        error_ax.set_ylim(min(-0.7, min(p["lateral_offset"] for p in sim.history) - 0.1),
                          max(0.7, max(p["lateral_offset"] for p in sim.history) + 0.1))
        error_ax.set_xlabel("Simulated time (s)")
        error_ax.set_ylabel("Signed lateral offset (units)")
        error_ax.set_title(f"RMS centerline error: {result['rmse_centerline_error']:.3f}")
        error_ax.grid(alpha=0.25)

    fig.suptitle("NeuroDrive — FlyBrain Lane Following (sampled rear-axle position)\n"
                 "Cyan: trajectory | dashed: centerline | green: start | red ×: goal | orange: final")
    fig.savefig(output / "phase711_lane_navigation.png", dpi=150)
    plt.close(fig)
    for filename, rows in [("phase711_lane_navigation.csv", results),
                           ("phase711_lane_trace.csv", traces)]:
        with (output / filename).open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

    reached = sum(r["status"] == "reached_and_stopped" for r in results)
    print(f"\nReached and stopped: {reached}/{len(results)}")
    print("Sampled lane departures:",
          sum(r["sampled_lane_departures"] for r in results))
    print("Results saved:", output / "phase711_lane_navigation.csv")


if __name__ == "__main__":
    main()

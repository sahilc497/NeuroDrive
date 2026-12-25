"""Benchmark full-body guarded lane tracking with the configured FlyBrain adapter."""
import csv
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from backend.brain.adapter import BrainAdapter
from backend.simulation.vehicle import BicycleVehicle
from backend.simulation.road import make_road
from backend.simulation.geometry import VehicleGeometry
from backend.simulation.lane_guard import GuardedLaneFollower
from types import SimpleNamespace


def main():
    scenarios = [
        ("straight_center", "straight", 0.0, 1.2),
        ("curve_center", "curve", 0.0, 1.2),
        ("s_curve_center", "s_curve", 0.0, 1.2),
        ("straight_left_offset", "straight", -0.25, 1.2),
        ("straight_right_offset", "straight", 0.25, 1.2),
        ("narrow_curve_offset", "curve", -0.20, 1.0),
        ("narrow_s_curve_offset", "s_curve", 0.15, 0.9),
    ]
    output = Path(__file__).resolve().parents[1] / "results"
    output.mkdir(parents=True, exist_ok=True)
    brain = BrainAdapter()
    results, traces = [], []
    fig, axes = plt.subplots(len(scenarios), 2, figsize=(12, 3 * len(scenarios)),
                             constrained_layout=True)

    for i, (name, road_name, offset, lane_width) in enumerate(scenarios):
        road = make_road(road_name, lane_width=lane_width)
        vehicle = BicycleVehicle()
        sim = GuardedLaneFollower(road, brain, vehicle, VehicleGeometry(),
                                  initial_offset=offset)
        print(f"\n===== {name} =====", flush=True)
        start = time.perf_counter()
        while sim.status in ("ready", "running"):
            state = sim.step()
            if sim.steps % 10 == 0 or sim.status != "running":
                sample = sim.history[-1]
                print(f"Step {sim.steps:03d} | station {sample['station']:.2f} "
                      f"| lateral {sample['lateral_offset']:+.3f} "
                      f"| clearance bound {sample['body_clearance_lower_bound']:.3f} "
                      f"| speed {state.speed:.3f} | {sim.status}", flush=True)

        result = {"scenario": name, "lane_width": lane_width, **sim.metrics(),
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
        for row, color in [(sim.history[0], "green"), (sim.history[-1], "orange")]:
            pose = SimpleNamespace(x=row["x"], y=row["y"], heading=row["heading"])
            corners = sim.vehicle.guard.corners(pose)
            ax.fill(*zip(*corners), facecolor=color, alpha=0.25,
                    edgecolor=color, linewidth=1.5)
        ax.set_title(f"{name} | {sim.status.replace('_', ' ')}")
        ax.set_aspect("equal", adjustable="box")
        ax.invert_yaxis()
        ax.grid(alpha=0.2)
        ax.set_xlabel("x (units)")
        ax.set_ylabel("y (units)")

        error_ax.plot([p["time"] for p in sim.history],
                      [p["body_clearance_lower_bound"] for p in sim.history],
                      color="#007f99", lw=1.4)
        error_ax.axhline(0, color="#b45309", linestyle="--", lw=1)
        error_ax.set_ylim(-0.03, 0.65)
        error_ax.set_xlabel("Accepted simulated time (s)")
        error_ax.set_ylabel("Body clearance lower bound (units)")
        error_ax.set_title(f"Min bound {result['body_clearance_lower_bound']:.3f} | "
                           f"brake steps {result['guard_brake_steps']}")
        error_ax.grid(alpha=0.25)

    fig.suptitle("NeuroDrive — Full-body Guarded Lane Following\n"
                 "Cyan: trajectory | dashed: centerline | green: start | red ×: goal | orange: final")
    fig.savefig(output / "phase712_guarded_lane_navigation.png", dpi=150)
    plt.close(fig)
    for filename, rows in [("phase712_guarded_lane_navigation.csv", results),
                           ("phase712_guarded_lane_trace.csv", traces)]:
        with (output / filename).open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

    reached = sum(r["status"] == "reached_and_stopped" for r in results)
    print(f"\nReached and stopped: {reached}/{len(results)}")
    print("Sampled lane departures:",
          sum(r["sampled_lane_departures"] for r in results))
    print("Guard stops:", sum(r["guard_stop"] for r in results))
    print("Guard braking steps:", sum(r["guard_brake_steps"] for r in results))
    print("Results saved:", output / "phase712_guarded_lane_navigation.csv")


if __name__ == "__main__":
    main()

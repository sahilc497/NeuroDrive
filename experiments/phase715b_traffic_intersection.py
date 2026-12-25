"""Cross-traffic benchmark with the configured FlyBrain steering adapter."""
import csv
import json
from pathlib import Path
from types import SimpleNamespace
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle, Patch

from backend.brain.adapter import BrainAdapter
from backend.simulation.geometry import VehicleGeometry
from backend.simulation.vehicle import BicycleVehicle
from backend.simulation.traffic_world import TrafficLaneFollower, traffic_cases


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    cases = traffic_cases()
    output = Path(__file__).resolve().parents[1] / "results"
    output.mkdir(parents=True, exist_ok=True)
    brain = BrainAdapter()
    results, traces = [], []
    fig, axes = plt.subplots(len(cases), 2, figsize=(14, 3.4 * len(cases)),
                             constrained_layout=True)
    phase_colors = {"red": "#ef4444", "amber": "#f59e0b", "green": "#16a34a"}

    for i, (name, signal, agents) in enumerate(cases):
        sim = TrafficLaneFollower(brain, BicycleVehicle(), VehicleGeometry(),
                                  signal, agents)
        print(f"\n===== {name} =====", flush=True)
        start = perf_counter()
        while sim.status in ("ready", "running"):
            sim.step()
            row = sim.history[-1]
            if sim.steps % 20 == 0 or sim.status != "running":
                print(f"Step {sim.steps:03d} | light {row['signal_phase']} "
                      f"| forecast block {row['traffic_forecast_blocked']} "
                      f"| clearance {row['traffic_clearance_lower_bound']:.3f} "
                      f"| speed {row['speed']:.3f} | {sim.status}", flush=True)
        result = {"scenario": name, **sim.metrics(),
                  "wall_time_seconds": round(perf_counter() - start, 3)}
        results.append(result)
        traces.extend({"scenario": name, **row} for row in sim.history)

        ax, timeline = axes[i]
        v = sim.vehicle
        ax.add_patch(Rectangle((v.stop_line, -3.3), v.exit_line-v.stop_line, 6.6,
                               facecolor="#cbd5e1", edgecolor="#94a3b8", alpha=.60))
        left, right = sim.road.boundaries()
        ax.fill(*zip(*(left + right[::-1])), color="#e2e8f0")
        ax.plot(*zip(*left), color="#64748b", lw=1.3)
        ax.plot(*zip(*right), color="#64748b", lw=1.3)
        ax.plot(*zip(*sim.road.points), "--", color="#94a3b8")
        ax.vlines(v.stop_line, -.60, .60, color="#dc2626", lw=2)
        ax.vlines(v.exit_line, -.60, .60, color="#64748b", lw=1.3, linestyles=":")
        ax.plot([p["x"] for p in sim.history], [p["y"] for p in sim.history],
                color="#007f99", lw=2)
        ax.scatter(sim.history[0]["x"], sim.history[0]["y"], color="green", s=24)
        ax.scatter(sim.goal.x, sim.goal.y, color="red", marker="x", s=40)
        for a in agents:
            ax.plot([a.x, a.x], [a.start_y, a.end_y], "--", color="#d97706", lw=1.3)

        # A synchronized snapshot at the tick with the lowest accepted
        # traffic clearance bound (the bound covers that entire tick).
        snap = min(sim.history, key=lambda p: p["traffic_clearance_lower_bound"])
        pose = SimpleNamespace(x=snap["x"], y=snap["y"], heading=snap["heading"])
        ax.fill(*zip(*v.guard.corners(pose)), color="#007f99", alpha=.8, zorder=4)
        for a in json.loads(snap["traffic_agents_json"]):
            ax.add_patch(Rectangle((a["x"]-a["width"]/2,
                                    a["y"]-a["length"]/2),
                                   a["width"], a["length"],
                                   facecolor="#d97706", edgecolor="#92400e", zorder=4))
            ax.add_patch(Circle((a["x"], a["y"]), a["collision_radius"],
                                fill=False, color="#d97706", ls=":", zorder=5))
        ax.set_title(f"{name.replace('_', ' ').title()} | {sim.status.replace('_', ' ')}\n"
                     f"Snapshot at {snap['time']:.1f}s (minimum bound tick)", fontsize=10)
        ax.set_aspect("equal", adjustable="box")
        ax.set_ylim(3.5, -3.5)
        ax.set_xlabel("x (units)")
        ax.set_ylabel("y (units)")
        ax.grid(alpha=.15)

        for before, after in zip(sim.history, sim.history[1:]):
            phase = after["executed_signal_phase"]
            timeline.axvspan(before["time"], after["time"],
                             color=phase_colors[phase], alpha=.12, lw=0)
            if before["traffic_forecast_blocked"]:
                timeline.axvspan(before["time"], after["time"], ymin=.92, ymax=1,
                                 color="#9333ea", alpha=.65, lw=0)
        timeline.plot([p["time"] for p in sim.history], [p["speed"] for p in sim.history],
                      color="#007f99", lw=1.8)
        if result["entry_time_seconds"] is not None:
            timeline.axvline(result["entry_time_seconds"], color="#14532d", ls="--",
                             label="Entry")
        if result["exit_time_seconds"] is not None:
            timeline.axvline(result["exit_time_seconds"], color="#475569", ls=":",
                             label="Exit")
        timeline.set_ylim(-.02, .43)
        timeline.set_xlabel("Accepted simulated time (s)")
        timeline.set_ylabel("Speed (units/s)")
        timeline.set_title(f"Total wait {result['total_intersection_wait_seconds']:.1f}s | "
                           f"Traffic-only {result['traffic_only_wait_seconds']:.1f}s\n"
                           f"Minimum traffic clearance bound: "
                           f"{result['min_traffic_clearance_lower_bound']:.3f}", fontsize=10)
        timeline.grid(alpha=.15)
        if result["entry_time_seconds"] is not None:
            timeline.legend(loc="upper right", fontsize=8)

    fig.suptitle("NeuroDrive — Cross-traffic Intersection Benchmark\n"
                 "Cyan: ego | orange: cross traffic | dotted disks: collision proxies | "
                 "purple strip: forecast blocks entry", fontsize=14)
    fig.savefig(output / "phase715b_traffic_intersection.png", dpi=150)
    plt.close(fig)
    write_csv(output / "phase715b_traffic_intersection.csv", results)
    write_csv(output / "phase715b_traffic_trace.csv", traces)
    reached = sum(r["status"] == "reached_and_stopped" for r in results)
    print(f"\nReached and stopped: {reached}/{len(results)}")
    print("Prohibited entries:", sum(r["prohibited_entries"] for r in results))
    print("Guard stops:", sum(r["guard_stop"] for r in results))
    print("Results saved:", output / "phase715b_traffic_intersection.csv")


if __name__ == "__main__":
    main()

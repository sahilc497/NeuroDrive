"""Test deterministic signal timing using the real FlyBrain adapter."""
import csv
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from backend.brain.adapter import BrainAdapter
from backend.simulation.geometry import VehicleGeometry
from backend.simulation.vehicle import BicycleVehicle
from backend.simulation.signal_world import SignalCycle, SignalLaneFollower


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    # Identical road/offset/speed and fixed seed/reset behavior; only
    # signal phase origin changes.
    scenarios = [
        ("red_wait", SignalCycle(offset=0)),
        ("green_pass", SignalCycle(offset=50)),
        ("late_green", SignalCycle(offset=105)),
    ]
    output = Path(__file__).resolve().parents[1] / "results"
    output.mkdir(parents=True, exist_ok=True)
    brain = BrainAdapter()
    results, traces = [], []
    fig, axes = plt.subplots(len(scenarios), 2, figsize=(14, 10),
                             constrained_layout=True)
    phase_colors = {"red": "#ef4444", "amber": "#f59e0b", "green": "#16a34a"}

    for i, (name, cycle) in enumerate(scenarios):
        sim = SignalLaneFollower(brain, BicycleVehicle(), VehicleGeometry(), cycle)
        print(f"\n===== {name} =====", flush=True)
        start = time.perf_counter()
        while sim.status in ("ready", "running"):
            sim.step()
            row = sim.history[-1]
            if sim.steps % 20 == 0 or sim.status != "running":
                print(f"Step {sim.steps:03d} | {row['signal_phase']} "
                      f"| speed {row['speed']:.3f} | wait {row['signal_wait_steps']} "
                      f"| {sim.status}", flush=True)

        result = {"scenario": name, "signal_offset_steps": cycle.offset,
                  **sim.metrics(), "wall_time_seconds": round(time.perf_counter() - start, 3)}
        results.append(result)
        traces.extend({"scenario": name, **row} for row in sim.history)
        v = sim.vehicle
        ax, timeline = axes[i]
        # The cross street is diagrammatic; no cross-traffic agents yet.
        ax.add_patch(Rectangle((v.stop_line, -1.65), v.exit_line-v.stop_line, 3.3,
                               facecolor="#cbd5e1", edgecolor="#64748b", alpha=.55))
        left, right = sim.road.boundaries()
        ax.fill(*zip(*(left + right[::-1])), color="#e2e8f0", alpha=.90)
        ax.plot(*zip(*left), color="#64748b", lw=1.4)
        ax.plot(*zip(*right), color="#64748b", lw=1.4)
        ax.plot(*zip(*sim.road.points), "--", color="#94a3b8", lw=1.2)
        ax.vlines(v.stop_line, -.60, .60, color="#dc2626", lw=2.0, label="Stop line")
        ax.vlines(v.exit_line, -.60, .60, color="#64748b", lw=1.5, linestyles=":")
        ax.plot([r["x"] for r in sim.history], [r["y"] for r in sim.history],
                color="#007f99", lw=2, label="Trajectory")
        ax.scatter(sim.history[0]["x"], sim.history[0]["y"], color="green", s=30)
        ax.scatter(sim.goal.x, sim.goal.y, color="red", marker="x", s=42)
        ax.scatter(sim.history[-1]["x"], sim.history[-1]["y"], color="orange", s=26)
        ax.set_title(f"{name.replace('_', ' ').title()} | {sim.status.replace('_', ' ')}")
        ax.set_aspect("equal", adjustable="box")
        ax.set_ylim(1.85, -1.85)
        ax.set_xlabel("x (units)")
        ax.set_ylabel("y (units)")
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(alpha=.2)

        # Shade the phase actually executed during each interval.
        start_t = sim.history[0]["time"]
        active = None
        end_t = start_t
        for before, after in zip(sim.history, sim.history[1:]):
            phase = after["executed_signal_phase"]
            if phase != active:
                if active is not None and end_t > start_t:
                    timeline.axvspan(start_t, end_t, color=phase_colors[active], alpha=.15)
                active = phase
                start_t = before["time"]
            end_t = after["time"]
        if active is not None and end_t > start_t:
            timeline.axvspan(start_t, end_t, color=phase_colors[active], alpha=.15)
        timeline.plot([r["time"] for r in sim.history],
                      [r["speed"] for r in sim.history], color="#007f99", lw=1.7)
        if result["entry_time_seconds"] is not None:
            timeline.axvline(result["entry_time_seconds"], color="#14532d", ls="--",
                             label="Entry")
        if result["exit_time_seconds"] is not None:
            timeline.axvline(result["exit_time_seconds"], color="#475569", ls=":",
                             label="Exit")
        timeline.set_ylim(-.02, .44)
        timeline.set_xlabel("Accepted simulated time (s)")
        timeline.set_ylabel("Speed (units/s)")
        timeline.set_title(f"Wait {result['signal_wait_seconds']:.1f} s | "
                           f"Entry: {result['entry_phase'] or 'none'}")
        if result["entry_time_seconds"] is not None:
            timeline.legend(loc="upper right", fontsize=8)
        timeline.grid(alpha=.2)

    fig.suptitle("NeuroDrive — Signalized Intersection Prototype\n"
                 "Shading shows executed signal phases; cross street has no traffic agents")
    fig.savefig(output / "phase715_signal_intersection.png", dpi=150)
    plt.close(fig)
    write_csv(output / "phase715_signal_intersection.csv", results)
    write_csv(output / "phase715_signal_trace.csv", traces)
    reached = sum(r["status"] == "reached_and_stopped" for r in results)
    print(f"\nReached and stopped: {reached}/{len(results)}")
    print("Prohibited entries:", sum(r["prohibited_entries"] for r in results))
    print("Guard stops:", sum(r["guard_stop"] for r in results))
    print("Results saved:", output / "phase715_signal_intersection.csv")


if __name__ == "__main__":
    main()

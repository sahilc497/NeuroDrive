"""Compare configured FlyBrain steering with a fixed proportional baseline."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from backend.brain.adapter import BrainAdapter
from backend.simulation.geometry import VehicleGeometry
from backend.simulation.vehicle import BicycleVehicle
from backend.simulation.lane_benchmark import (
    ProportionalSteering, benchmark_cases, run_case,
)


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    output = Path(__file__).resolve().parents[1] / "results"
    output.mkdir(parents=True, exist_ok=True)
    cases = benchmark_cases()
    controllers = {"flybrain": BrainAdapter(),
                   "proportional": ProportionalSteering()}
    colors = {"flybrain": "#007f99", "proportional": "#d97706"}
    labels = {"flybrain": "FlyBrain", "proportional": "Proportional"}
    results, traces = [], []
    lookup = defaultdict(dict)
    fig, axes = plt.subplots(2, 3, figsize=(15, 9),
                             constrained_layout=True)
    for ax, case in zip(axes.flat, cases):
        left, right = case.road.boundaries()
        ax.fill(*zip(*(left + right[::-1])), color="#e2e8f0")
        ax.plot(*zip(*left), color="#64748b", lw=1.2)
        ax.plot(*zip(*right), color="#64748b", lw=1.2)
        ax.plot(*zip(*case.road.points), ":", color="#64748b", lw=1.0)
        statuses = []
        for label, brain in controllers.items():
            print(f"\n===== {case.name} | {label} =====", flush=True)

            def report(sim):
                row = sim.history[-1]
                print(f"Step {sim.steps:03d} | lateral {row['lateral_offset']:+.3f} "
                      f"| clearance {row['body_clearance_lower_bound']:.3f} "
                      f"| {sim.status}", flush=True)

            sim, row = run_case(case, label, brain, BicycleVehicle(),
                                VehicleGeometry(), report)
            results.append(row)
            lookup[case.name][label] = row
            traces.extend({"scenario": case.name, "controller": label, **p}
                          for p in sim.history)
            ax.plot([p["x"] for p in sim.history], [p["y"] for p in sim.history],
                    color=colors[label], lw=1.8,
                    linestyle="-" if label == "flybrain" else "--",
                    label=labels[label], alpha=0.95)
            ax.scatter(sim.history[-1]["x"], sim.history[-1]["y"],
                       color=colors[label], s=18, zorder=4)
            statuses.append(f"{labels[label]}: "
                            f"{'reached' if sim.status == 'reached_and_stopped' else sim.status}")
        ax.scatter(sim.history[0]["x"], sim.history[0]["y"], color="green", s=30)
        ax.scatter(sim.goal.x, sim.goal.y, color="#b91c1c", marker="x", s=35)
        ax.set_title(case.name.replace("_", " ").title() + "\n" + " | ".join(statuses),
                     fontsize=10)
        ax.set_xlabel("x (units)")
        ax.set_ylabel("y (units)")
        ax.set_aspect("equal", adjustable="box")
        ax.invert_yaxis()
        ax.grid(alpha=0.2)
        ax.legend(loc="best", fontsize=8)
    fig.suptitle("NeuroDrive — Paired Steering Controller Benchmark")
    fig.savefig(output / "phase713_controller_comparison.png", dpi=150)
    plt.close(fig)

    write_csv(output / "phase713_controller_comparison.csv", results)
    write_csv(output / "phase713_controller_trace.csv", traces)

    # Per-case paired metrics; results of incomplete runs are flagged
    # rather than silently excluded from the visualization.
    short = ["Straight\nheading", "Left arc", "Tight\nright arc",
             "Reverse S", "Long S\nfaster", "Angled\nstraight"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    metrics = [
        ("rmse_centerline_error", "RMS centerline error", "units"),
        ("body_clearance_lower_bound", "Minimum accepted body clearance bound", "units"),
        ("final_goal_distance", "Final goal distance", "units"),
        ("wall_time_seconds", "Episode wall time", "seconds"),
    ]
    for ax, (key, title, unit) in zip(axes.flat, metrics):
        for j, label in enumerate(controllers):
            values = [lookup[c.name][label][key] for c in cases]
            positions = [i + (j - 0.5) * 0.36 for i in range(len(cases))]
            bars = ax.bar(positions, values, width=0.34, color=colors[label],
                          label=labels[label])
            for bar, case in zip(bars, cases):
                if lookup[case.name][label]["status"] != "reached_and_stopped":
                    bar.set_hatch("///")
        ax.set_xticks(range(len(cases)), short, fontsize=8)
        ax.set_title(title)
        ax.set_ylabel(unit)
        ax.grid(axis="y", alpha=0.2)
        ax.legend(fontsize=8)
    fig.suptitle("Paired results | Hatched bars: destination not reached")
    fig.savefig(output / "phase713_controller_metrics.png", dpi=150)
    plt.close(fig)

    summary = []
    for label in controllers:
        subset = [r for r in results if r["controller"] == label]
        reached = sum(r["status"] == "reached_and_stopped" for r in subset)
        completed = [r for r in subset if r["status"] == "reached_and_stopped"]
        summary.append({
            "controller": label,
            "successful": reached,
            "total": len(subset),
            "success_rate_pct": round(100 * reached / len(subset), 2),
            "mean_rmse_completed": round(mean(r["rmse_centerline_error"] for r in completed), 5)
                                   if completed else None,
            "min_accepted_body_clearance_bound": min(r["body_clearance_lower_bound"] for r in subset),
            "guard_stops": sum(r["guard_stop"] for r in subset),
            "guard_brake_steps": sum(r["guard_brake_steps"] for r in subset),
            "mean_steering_call_ms": round(mean(r["mean_steering_call_ms"] for r in subset), 6),
            "total_wall_time_seconds": round(sum(r["wall_time_seconds"] for r in subset), 3),
        })
    write_csv(output / "phase713_summary.csv", summary)
    print("\n===== PAIRED BENCHMARK SUMMARY =====")
    for row in summary:
        print(row)
    print("Results saved:", output / "phase713_controller_comparison.csv")


if __name__ == "__main__":
    main()

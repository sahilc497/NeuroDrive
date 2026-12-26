"""Evaluate the frozen Phase 8.5A decoder, original FlyBrain, PPO and baseline."""
import argparse
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from backend.rl.motor_benchmark import motor_cases, make_controllers, paired_case
from backend.rl.neural_decoder import MotorDecoder
from backend.rl.ppo_protocol import summarize

ROOT = Path(__file__).resolve().parents[1]
COLORS = {"proportional":"#d97706","ppo":"#7c3aed",
          "flybrain_original":"#007b8d","flybrain_calibrated":"#d1495b"}


def write_csv(path, rows):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def run_benchmark(env, controllers, out):
    out.mkdir(parents=True, exist_ok=True)
    prefix = out / "phase85b_motor"
    detail, summary_path, plot = [Path(str(prefix)+suffix) for suffix in
                                  ("_comparison.csv","_summary.csv","_comparison.png")]
    if any(p.exists() for p in (detail, summary_path, plot)):
        raise FileExistsError("Existing benchmark outputs; use a new --output-dir.")
    rows = []
    fig, axes = plt.subplots(2, 3, figsize=(15, 9), constrained_layout=True)

    def record(row):
        rows.append(row)
        write_csv(detail, rows)
        print(f"{row['case_id']} | {row['scenario']} | {row['controller']} | "
              f"{row['status']} | RMSE {row['rmse_centerline_error']:.4f} | "
              f"clearance {row['body_clearance_lower_bound']:.4f}", flush=True)

    try:
        for i, (ax, case) in enumerate(zip(axes.flat, motor_cases())):
            results = paired_case(env, case, controllers, reverse_neural=bool(i%2),
                                  on_episode=record)
            sim = env.task.sim
            left, right = sim.road.boundaries()
            ax.fill(*zip(*(list(left)+list(right)[::-1])), color="#e2e8f0")
            ax.plot(*zip(*left), color="#475569", lw=1)
            ax.plot(*zip(*right), color="#475569", lw=1)
            ax.plot(*zip(*sim.road.points), "--", color="#64748b", lw=.8)
            for row, trace in results:
                label = row["controller"]
                col = COLORS[label]
                good = row["status"] == "reached_and_stopped"
                ax.plot(*zip(*trace), color=col, lw=1.6,
                        linestyle="--" if label == "proportional" else "-",
                        label=label)
                ax.scatter(*trace[-1], color=col, s=22,
                           marker="o" if good else "x", zorder=5)
            ax.scatter(*results[0][1][0], color="green", s=18, zorder=6)
            ax.scatter(sim.goal.x, sim.goal.y, marker="*", color="black", s=55, zorder=6)
            success = sum(r["status"]=="reached_and_stopped" for r,t in results)
            ax.set_title(f"{results[0][0]['scenario']} | seed {case.seed}\n"
                         f"Reached and stopped: {success}/{len(results)}", fontsize=10)
            ax.set_aspect("equal", adjustable="datalim")
            ax.invert_yaxis()
            ax.grid(alpha=.2)
        axes.flat[0].legend(fontsize=8, loc="best")
        fig.suptitle("NeuroDrive — Paired motor decoder development benchmark\n"
                     "Endpoint ×: unsuccessful episode | Star: goal")
        fig.savefig(plot, dpi=150)
        summary = summarize(rows)
        write_csv(summary_path, summary)
    finally:
        plt.close(fig)
    for row in summary:
        print(row, flush=True)
    print("Results:", summary_path, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--decoder", type=Path,
                   default=ROOT/"results/phase85_motor/motor_decoder.json")
    p.add_argument("--ppo-model", type=Path,
                   default=ROOT/"results/phase83_ppo_seed7/ppo_final.zip")
    p.add_argument("--output-dir", type=Path,
                   default=ROOT/"results/phase85_motor")
    args = p.parse_args()
    if not args.decoder.is_file() or not args.ppo_model.is_file():
        p.error("Both saved decoder JSON and trained PPO ZIP must exist.")
    if any((args.output_dir/("phase85b_motor"+s)).exists() for s in
           ("_comparison.csv","_summary.csv","_comparison.png")):
        p.error("Benchmark outputs already exist; choose a new --output-dir.")

    # Imports are deferred so the comparison procedure can be unit-tested
    # without the heavy engine or RL packages.
    import torch
    from stable_baselines3 import PPO
    from backend.rl.lane_env import NeuroDriveLaneEnv
    from backend.brain.adapter import BrainAdapter

    torch.set_num_threads(1)
    decoder = MotorDecoder.load(args.decoder)
    # Load only the user's own trusted SB3 checkpoint.
    ppo = PPO.load(str(args.ppo_model), device="cpu")
    env = NeuroDriveLaneEnv()
    try:
        if (ppo.observation_space.shape != env.observation_space.shape or
                ppo.action_space.shape != env.action_space.shape):
            p.error("PPO checkpoint shape does not match the lane environment.")
        controllers = make_controllers(BrainAdapter(), decoder, ppo)
        run_benchmark(env, controllers, args.output_dir)
    finally:
        env.close()


if __name__ == "__main__":
    main()
